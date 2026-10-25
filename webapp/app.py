import os
import hashlib
import re
import sys
import threading
import time
import uuid

import soundfile as sf

# voice.py does `import app` — when this file runs as __main__ that would
# re-execute the whole module and load a SECOND XTTS into MPS (2x memory,
# 2x warm-up). Register ourselves under "app" so that import is a no-op.
sys.modules.setdefault("app", sys.modules[__name__])

os.environ["COQUI_TOS_AGREED"] = "1"
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
from flask import (
    Flask, Response, jsonify, render_template, request,
    send_from_directory, stream_with_context,
)
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = os.path.join(os.path.dirname(__file__), "uploads")
app.config["OUTPUT_FOLDER"] = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(app.config["OUTPUT_FOLDER"], exist_ok=True)

# ---- Load the model once at startup -----------------------------------------
t0 = time.time()
import torch
from TTS.api import TTS

# ---- Device selection: MPS GPU when available (macOS >= 14 / torch <= 2.8) --
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# ---- MPS conv fallback -------------------------------------------------------
# torch 2.8 MPS conv1d dies when the time (or channel) dimension exceeds 65536
# ("Output channels > 65536 not supported at the MPS device"). XTTS's HiFiGAN
# vocoder re-decodes the FULL accumulated waveform on every streamed chunk, so
# that dimension grows past 65536 after ~2.5s of audio. Route those oversized
# convs to the CPU and move the result back -- keeps GPT decode on the GPU.
_orig_conv1d = torch.nn.functional.conv1d
_orig_conv_transpose1d = torch.nn.functional.conv_transpose1d
_MPS_CONV_DIM_LIMIT = 65536
_cpu_fallbacks = {"count": 0}


def _mps_conv_fallback(fn):
    def to_cpu(t):
        if not torch.is_tensor(t):
            return t
        t = t.cpu()
        return t.float() if t.dtype in (torch.float16, torch.bfloat16) else t

    def run_cpu(x, weight, args, kwargs):
        out = fn(to_cpu(x), to_cpu(weight), *[to_cpu(a) for a in args],
                 **{k: to_cpu(v) for k, v in kwargs.items()})
        return out.to(device=x.device, dtype=x.dtype)

    def patched(x, weight, *args, **kwargs):
        if x.device.type != "mps":
            return fn(x, weight, *args, **kwargs)
        big = (
            x.shape[-1] > _MPS_CONV_DIM_LIMIT
            or weight.shape[0] > _MPS_CONV_DIM_LIMIT
            or weight.shape[1] > _MPS_CONV_DIM_LIMIT
        )
        if not big:
            try:
                return fn(x, weight, *args, **kwargs)
            except (RuntimeError, NotImplementedError):
                if _cpu_fallbacks["count"] < 3:
                    print(f"[mps-conv] falling back to CPU for x{tuple(x.shape)}", flush=True)
        _cpu_fallbacks["count"] += 1
        return run_cpu(x, weight, args, kwargs)

    return patched


torch.nn.functional.conv1d = _mps_conv_fallback(_orig_conv1d)
torch.nn.functional.conv_transpose1d = _mps_conv_fallback(_orig_conv_transpose1d)

# ---- isin safety net (portable copy of the site-packages fix) ---------------
# int64 torch.isin on MPS errors before macOS 14. transformers binds this name
# into several modules, so patch every binding site.
def _isin_mps_safe(elements, test_elements, *args, **kwargs):
    if torch.is_tensor(elements) and elements.device.type == "mps":
        te = test_elements.cpu() if torch.is_tensor(test_elements) and test_elements.device.type == "mps" else test_elements
        return torch.isin(elements.cpu(), te).to(elements.device)
    if torch.is_tensor(test_elements) and test_elements.device.type == "mps":
        return torch.isin(elements, test_elements.cpu()).to(test_elements.device)
    return torch.isin(elements, test_elements, *args, **kwargs)


try:
    import transformers.generation.utils as _tgu
    import transformers.pytorch_utils as _tpu
    import TTS.tts.layers.tortoise.autoregressive as _ar_mod

    _tpu.isin_mps_friendly = _isin_mps_safe
    _ar_mod.isin = _isin_mps_safe
    if hasattr(_tgu, "isin_mps_friendly"):
        _tgu.isin_mps_friendly = _isin_mps_safe
except Exception as e:  # pragma: no cover
    print(f"[isin-patch] {e}", flush=True)

# ---- multinomial hang guard -------------------------------------------------
# torch.multinomial silently HANGS on MPS with some probability distributions
# (observed with temperature .65 / repetition_penalty 1.1 during voice-agent
# streaming). Route MPS multinomial through CPU; it's one vector per step and
# cheaper than a minute of Metal shader stall. XTTS_MPS_MULTINOMIAL=0 disables.
if os.environ.get("XTTS_MPS_MULTINOMIAL", "1") != "0":
    _orig_multinomial = torch.multinomial
    _mode = os.environ.get("XTTS_MPS_MULTINOMIAL", "2")
    _orig_multinomial = torch.multinomial

    def _multinomial_gumbel(probs, num_samples=1, replacement=False, *, generator=None):
        # CPU-side categorical sampling: exact distribution (fp16 probs get
        # upcast), no Metal hang, and one small vector per token is cheap.
        # The previous on-device Gumbel-max used the fp16 logits' low-precision
        # log() — that distorted the tail of the distribution badly enough that
        # XTTS rambled into gibberish after the sentence ended (7-9s phrases,
        # "foreign" babble). CPU multinomial matches CPU/fp32 output.
        p = probs.detach().float().cpu()
        idx = _orig_multinomial(p, num_samples, replacement, generator=generator)
        return idx.to(probs.device)

    def _multinomial_safe(probs, num_samples=1, replacement=False, *, generator=None):
        if not torch.is_tensor(probs):
            return _orig_multinomial(probs, num_samples, replacement, generator=generator)
        if probs.device.type == "mps" and num_samples == 1 and not replacement:
            return _multinomial_gumbel(probs)
        return _orig_multinomial(probs, num_samples, replacement, generator=generator)
    torch.multinomial = _multinomial_safe

# ---- Windowed streaming replacement for Xtts.inference_stream ---------------
# Coqui's stock streamer re-runs the FULL HiFiGAN decode over all latents on
# every chunk: cost grows quadratically and (on MPS) the waveform dimension
# passes 65536 samples after ~2.5s, killing the conv. This replacement vocodes
# a sliding window (ctx latents of history + the new chunk) -- constant cost,
# always MPS-safe -- and yields only the new samples.
from TTS.tts.layers.xtts.tokenizer import split_sentence  # noqa: E402
from TTS.tts.models.xtts import Xtts  # noqa: E402
import torch.nn.functional as F  # noqa: E402

_CTX_LATENTS = int(os.environ.get("XTTS_CTX_LATENTS", "16"))


@torch.inference_mode()
def _windowed_inference_stream(
    self,
    text,
    language,
    gpt_cond_latent,
    speaker_embedding,
    stream_chunk_size=20,
    overlap_wav_len=1024,
    temperature=0.85,
    length_penalty=1.0,
    repetition_penalty=3.0,
    top_k=50,
    top_p=0.85,
    do_sample=True,
    speed=1.0,
    enable_text_splitting=False,
    ctx_latents=None,
    **hf_generate_kwargs,
):
    language = language.split("-")[0]
    length_scale = 1.0 / max(speed, 0.05)
    ctx = _CTX_LATENTS if ctx_latents is None else ctx_latents
    dev = self.device
    dtype = next(self.gpt.parameters()).dtype
    gpt_cond_latent = gpt_cond_latent.to(device=dev, dtype=dtype)
    speaker_embedding = speaker_embedding.to(device=dev, dtype=dtype)
    if enable_text_splitting:
        text = split_sentence(text, language, self.tokenizer.char_limits[language])
    else:
        text = [text]

    for sent in text:
        sent = sent.strip().lower()
        text_tokens = torch.IntTensor(self.tokenizer.encode(sent, lang=language)).unsqueeze(0).to(dev)
        assert text_tokens.shape[-1] < self.args.gpt_max_text_tokens, (
            " XTTS can only generate text with a maximum of 400 tokens."
        )
        fake_inputs = self.gpt.compute_embeddings(gpt_cond_latent, text_tokens)
        gpt_generator = self.gpt.get_generator(
            fake_inputs=fake_inputs,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            do_sample=do_sample,
            num_beams=1,
            num_return_sequences=1,
            length_penalty=float(length_penalty),
            repetition_penalty=float(repetition_penalty),
            output_attentions=False,
            output_hidden_states=True,
            return_dict_in_generate=True,
            **hf_generate_kwargs,
        )

        last_tokens = []
        all_latents = []
        is_end = False
        emitted = 0                       # samples yielded for this sentence
        anchors = [(0, 0)]                # piecewise-linear (latents -> samples)
        _dbg = os.environ.get("XTTS_DEBUG_STREAM") == "1"
        _tok_ms = []
        _win_t = time.perf_counter()

        def f_pos(lat):
            """Exact sample position of latent index via anchor interpolation."""
            if len(anchors) < 2:
                return anchors[-1][1] if lat >= anchors[-1][0] else 0
            (l0, s0), (l1, s1) = anchors[-2], anchors[-1]
            if l1 == l0:
                return s1 if lat >= l1 else s0
            r = (lat - l0) / (l1 - l0)
            return int(round(s0 + r * (s1 - s0)))

        while not is_end:
            try:
                _t = time.perf_counter() if _dbg else 0
                x, latent = next(gpt_generator)
                if _dbg: _tok_ms.append((time.perf_counter() - _t) * 1000)
                last_tokens += [x]
                all_latents += [latent]
            except StopIteration:
                is_end = True

            if is_end or (stream_chunk_size > 0 and len(last_tokens) >= stream_chunk_size):
                gpt_latents = torch.cat(all_latents, dim=0)[None, :]
                if length_scale != 1.0:
                    gpt_latents = F.interpolate(
                        gpt_latents.transpose(1, 2), scale_factor=length_scale, mode="linear"
                    ).transpose(1, 2)
                total = gpt_latents.shape[1]
                if total == anchors[-1][0]:
                    last_tokens = []  # ended exactly on a chunk boundary
                    continue
                # window = ctx latents of history + the not-yet-emitted chunk
                win_start = max(anchors[-1][0] - ctx, 0)
                win = total - win_start
                wav_win = self.hifigan_decoder(gpt_latents[:, total - win:, :], g=speaker_embedding)
                if _dbg:
                    t_end = time.perf_counter()
                    p50 = sorted(_tok_ms)[len(_tok_ms)//2] if _tok_ms else 0
                    mx = max(_tok_ms) if _tok_ms else 0
                    print(f"[dbg-stream] win_tokens={len(last_tokens)} "
                          f"tok_ms_p50={p50:.0f} tok_ms_max={mx:.0f} "
                          f"hifi_ms={(t_end-_win_t)*1000:.0f}", flush=True)
                    _tok_ms = []; _win_t = time.perf_counter()
                wav = wav_win.reshape(-1)
                start_abs = f_pos(win_start)
                lo = emitted - start_abs
                piece = wav[lo:] if lo > 0 else wav
                if piece.numel() > 0:
                    emitted += piece.shape[0]
                    yield piece
                    anchors.append((total, emitted))
                    if len(anchors) > 3:
                        anchors.pop(0)
                last_tokens = []


# keep the stock implementation around for A/B quality checks
Xtts._stock_inference_stream = Xtts.inference_stream
Xtts.inference_stream = _windowed_inference_stream

_orig_inference = Xtts.inference


def _inference_cast(self, text, language, gpt_cond_latent, speaker_embedding, **kw):
    """Cast conditioning to the model dtype (fp16 GPT/vocoder on MPS)."""
    dtype = next(self.gpt.parameters()).dtype
    dev = self.device
    return _orig_inference(
        self, text, language,
        gpt_cond_latent.to(device=dev, dtype=dtype),
        speaker_embedding.to(device=dev, dtype=dtype),
        **kw,
    )


Xtts.inference = _inference_cast

MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
print(f"Loading {MODEL_NAME} on {DEVICE} ...", flush=True)
tts = TTS(MODEL_NAME).to(DEVICE)

# ---- fp16: GPT decode is 1.8x faster in half precision on MPS (0.47x ->
# ~1.0x realtime). Only the GPT + vocoder go to fp16; the conditioning
# encoders stay fp32 (they consume plain float32 audio on the clone path).
# fp16 GPT breaks Hindi decoding on MPS (never emits the stop token -> phrases
# ramble into 7-9s of gibberish "foreign" tail). Default to fp32 there; set
# XTTS_FP16=1 to opt back into half precision (faster, corrupted Hindi).
USE_FP16 = DEVICE == "mps" and os.environ.get("XTTS_FP16", "0") == "1"
if USE_FP16:
    import functools

    _m0 = tts.synthesizer.tts_model
    # Half GPT/vocoder but NOT the conditioning encoder/perceiver: they run
    # only for clone-voice conditioning and NaN-overflow in fp16 on cloned
    # mels (verified: clone gcl came out inf/nan). Staying fp32 keeps them
    # exact AND MPS-safe (fp32 x fp32 matmuls only).
    _SKIP_HALF = {"conditioning_encoder", "conditioning_perceiver"}
    for _name, _mod in list(_m0.gpt.named_children()):
        if _name not in _SKIP_HALF:
            _mod.half()
    _m0.hifigan_decoder.half()

    def _null_pos_half(idx, dim):
        # coqui replaces GPT2's wpe with a function producing fp32 zeros;
        # .half() cannot see into that partial, so replace it with an fp16 one.
        return torch.zeros((idx.shape[0], idx.shape[1], dim),
                           dtype=torch.float16, device=idx.device)

    _gi = _m0.gpt.gpt_inference
    _gi.transformer.wpe = functools.partial(
        _null_pos_half, dim=_gi.transformer.config.n_embd)
    print(f"fp16 enabled: GPT + HiFiGAN on {DEVICE}", flush=True)

    # ---- clone-path dtype guards (avoid MPS mixed-dtype matmul abort) --------
    # The conditioning encoder stays fp32 (skip list above), so `get_style_emb`
    # receives fp32 mels from `get_gpt_cond_latents` natively — no patch needed.
    # But `gpt.compute_embeddings` (inference path) receives the fp32-encoded
    # latents, so the model's own `.to(device, dtype)` casts in the windowed
    # stream handle those. What DOES need a guard is the speaker encoder inside
    # the halved hifigan decoder: it takes fp32 audio, so cast to its dtype.
    import torchaudio

    _orig_get_speaker_embedding = Xtts.get_speaker_embedding

    def _get_speaker_embedding_cast(self, audio, sr):
        audio_16k = torchaudio.functional.resample(audio, sr, 16000)
        return (
            self.hifigan_decoder.speaker_encoder.forward(
                audio_16k.to(self.device, dtype=next(
                    self.hifigan_decoder.speaker_encoder.parameters()).dtype),
                l2_norm=True,
            )
            .unsqueeze(-1)
            .to(self.device)
        )

    Xtts.get_speaker_embedding = _get_speaker_embedding_cast

SPEAKERS = sorted(list(tts.synthesizer.tts_model.speaker_manager.speakers.keys()))
LANGUAGES = list(tts.synthesizer.tts_model.config.languages)
print(f"Model loaded in {time.time() - t0:.1f}s on {DEVICE}. Speakers: {len(SPEAKERS)}", flush=True)

# XTTS on CPU is not re-entrant -> serialize synthesis calls.
_lock = threading.Lock()

# Conditioning-latent cache (Auralis technique): compute gpt_cond_latent +
# speaker_embedding once per speaker/reference and reuse. Bit-identical audio.
_cond_cache: dict = {}
_cond_lock = threading.Lock()


def _get_latents(speaker=None, speaker_wav=None):
    """Return (gpt_cond_latent, speaker_embedding), memoized per voice."""
    m = tts.synthesizer.tts_model
    if speaker and speaker in m.speaker_manager.speakers:
        key = ("spk", speaker)
        with _cond_lock:
            if key not in _cond_cache:
                _cond_cache[key] = tuple(m.speaker_manager.speakers[speaker].values())
            return _cond_cache[key]
    # reference-audio clone -> key by file content hash
    h = hashlib.sha256()
    with open(speaker_wav, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    key = ("ref", h.hexdigest())
    with _cond_lock:
        if key not in _cond_cache:
            v = m.clone_voice(speaker_wav)
            _cond_cache[key] = (v["gpt_conditioning_latents"], v["speaker_embedding"])
        return _cond_cache[key]


# ---- Optional torch.compile (opt-in: XTTS_COMPILE=1) -------------------------
# MPS support is experimental; kept behind an env flag and validated by bench.
if DEVICE == "mps" and os.environ.get("XTTS_COMPILE") == "1":
    try:
        tts.synthesizer.tts_model.gpt = torch.compile(
            tts.synthesizer.tts_model.gpt, dynamic=False)
        print("torch.compile enabled on gpt (XTTS_COMPILE=1)", flush=True)
    except Exception as e:
        print(f"torch.compile failed (running eager): {e}", flush=True)

# ---- Boot warmup --------------------------------------------------------------
# The first stream on MPS pays a one-time kernel/shader-compile tax: measured
# 11.2s time-to-first-chunk cold vs 0.89s warmed. Run one short stream now so
# the first real request starts warm (also exercises the fp16 GPT + windowed
# vocoder path end to end).
_WARMED = False
try:
    _tw = time.time()
    _m_warm = tts.synthesizer.tts_model
    _gcl_w, _se_w = _get_latents(speaker=SPEAKERS[0])
    _w_first = None
    for _w_chunk in _m_warm.inference_stream(
        "Warm up for fast first response.", "en",
        _gcl_w, _se_w, stream_chunk_size=20, enable_text_splitting=False,
    ):
        if _w_first is None:
            _w_first = time.time() - _tw
    _WARMED = True
    print(f"[warmup] first chunk {_w_first*1000:.0f}ms, "
          f"total {time.time()-_tw:.1f}s (_WARMED={_WARMED})", flush=True)
except Exception as e:  # pragma: no cover - warmup must never kill the server
    print(f"[warmup] failed (non-fatal): {e}", flush=True)


# ---- Semantic / audio cache (Future AGI pattern) ---------------------------
# Cache rendered audio keyed on NORMALIZED phrase + voice + language so that
# greetings, holds, closings and any repeated phrase ("earlier scene response")
# return instantly instead of re-synthesizing. On CPU XTTS (~7s / sentence) a
# hit saves the ENTIRE generation, not just the 120-350ms a GPU TTS provider
# would save -- a much bigger win.

def normalize_phrase(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text


def _ref_hash(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _voice_id(mode, speaker, ref_path=None):
    if mode == "clone" and ref_path:
        return "clone:" + _ref_hash(ref_path)
    return f"builtin:{speaker}"


def audio_cache_key(text, voice_id, language) -> str:
    # phrase | voice | language | sample-rate | channels  (per blog: always
    # include voice + language so different voices/locales never collide)
    raw = f"{normalize_phrase(text)}|{voice_id}|{language}|24000|mono"
    return hashlib.sha256(raw.encode()).hexdigest()


def _cache_wav_path(key: str) -> str:
    return os.path.join(app.config["OUTPUT_FOLDER"], f"cache_{key[:24]}.wav")


# ---- TTSCache (pipecat-tts-cache-compatible backend) -------------------------
# Durable disk layer (cache_*.wav above) survives restarts; the memory backend
# below serves every repeat in RAM (~0.1ms) exactly like pipecat-tts-cache's
# MemoryCacheBackend. Env-tunable size/TTL.
from tts_cache import CachedTTSResponse, TTSCache

_CACHE_SIZE = int(os.environ.get("XTTS_CACHE_SIZE", "512"))
_CACHE_TTL = int(os.environ.get("XTTS_CACHE_TTL", "86400"))  # 24h default
_audio_cache = TTSCache(max_size=_CACHE_SIZE, default_ttl=_CACHE_TTL)


def _pcm_from_wav(path):
    """Load a cached wav as int16 mono PCM bytes (for the /stream fast path)."""
    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return (np.clip(wav, -1.0, 1.0) * 32767.0).astype(np.int16)


def _cached_response_bytes(key, voice_id, language):
    """Return (pcm_bytes, hit_type) or (None, None). Memory first, disk second

    (the pipecat-tts-cache memory backend wins when warm; disk keeps the cache
    valid across server restarts).
    """
    resp = _audio_cache.get(key)
    if resp is not None:
        return resp.pcm, "HIT"
    path = _cache_wav_path(key)
    if os.path.exists(path):
        wav, sr = sf.read(path, dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        pcm = (np.clip(wav, -1.0, 1.0) * 32767.0).astype(np.int16)
        resp = CachedTTSResponse(
            pcm.tobytes(), 24000, len(pcm) / 24000, voice_id, language)
        _audio_cache.set(key, resp)
        _audio_cache.count_disk_hit(resp)
        return resp.pcm, "HIT"
    return None, None


@app.route("/stream", methods=["POST"])
def stream():
    """Real-time streaming TTS (Baseten / inference_stream pattern).

    Streams raw 16-bit PCM (24 kHz mono) chunk-by-chunk as XTTS generates it,
    so the browser can start playback almost immediately and keep playing while
    the rest of the sentence is still being synthesized.
    """
    text = (request.form.get("text") or "").strip()
    language = request.form.get("language", "en")
    mode = request.form.get("mode", "builtin")
    speaker = request.form.get("speaker", SPEAKERS[0] if SPEAKERS else None)
    # 12 GPT tokens/chunk: measured MPS sweet spot (TTFB 517ms, RTF 1.02x vs
    # 4 -> 0.38x collapse, 30 -> 0.93x; stock streamer is 2.3x slower at 20).
    chunk_size = int(request.form.get("chunk_size", 12))

    if not text:
        return jsonify({"error": "Text is required."}), 400
    if language not in LANGUAGES:
        return jsonify({"error": f"Unsupported language '{language}'."}), 400

    # Resolve reference path (clone) so we can build the cache key early.
    ref_path = None
    if mode == "clone":
        f = request.files.get("reference")
        if f is None or f.filename == "":
            return jsonify({"error": "A reference audio file is required for cloning."}), 400
        safe = secure_filename(f.filename) or "ref.wav"
        ref_path = os.path.join(app.config["UPLOAD_FOLDER"], f"{uuid.uuid4().hex[:8]}_{safe}")
        f.save(ref_path)
    elif not speaker or speaker not in SPEAKERS:
        return jsonify({"error": "Choose a valid speaker."}), 400

    # ---- Cache lookup (skips conditioning + inference entirely on a hit) ----
    _voiceid = _voice_id(mode, speaker, ref_path)
    akey = audio_cache_key(text, _voiceid, language)
    cached, hit_type = _cached_response_bytes(akey, _voiceid, language)
    if cached:
        print(f"[stream] cache {hit_type} ({len(cached)/1024:.0f} KB, "
              f"{len(cached)/48000:.2f}s) -> {os.path.basename(_cache_wav_path(akey))}", flush=True)
        t0 = time.time()

        def serve_cached():
            b = 8192  # large chunks: we already have the audio, ship it fast
            for i in range(0, len(cached), b):
                yield cached[i:i + b]
            print(
                f"[stream] cache-{hit_type.lower()} served {(time.time()-t0)*1000:.0f} ms",
                flush=True,
            )

        return Response(
            stream_with_context(serve_cached()),
            mimetype="audio/pcm",
            direct_passthrough=True,
            headers={"X-Accel-Buffering": "no", "X-Cache": "HIT"},
        )

    # ---- Cache miss: resolve conditioning, then stream-generate ------------
    try:
        if mode == "clone":
            gcl, se = _get_latents(speaker_wav=ref_path)
        else:
            gcl, se = _get_latents(speaker=speaker)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    m = tts.synthesizer.tts_model
    t_start = time.time()
    first_sent = {"done": False}
    cachepath = _cache_wav_path(akey)
    chunks = []

    def generate():
        # Hold the lock for the duration of the stream (XTTS CPU is not re-entrant).
        with _lock:
            streamer = m.inference_stream(
                text,
                language,
                gcl,
                se,
                stream_chunk_size=chunk_size,
                enable_text_splitting=True,
            )
            for wav_chunk in streamer:
                arr = wav_chunk.detach().float().cpu().numpy()
                if not np.isfinite(arr).all():
                    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                chunks.append(arr)
                pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
                if not first_sent["done"]:
                    first_sent["done"] = True
                    print(
                        f"[stream] time-to-first-chunk: {(time.time()-t_start)*1000:.0f} ms",
                        flush=True,
                    )
                yield pcm.tobytes()
        # Persist the finished audio: durable disk wav + RAM backend.
        try:
            if chunks:
                full = np.concatenate(chunks)
                sf.write(cachepath, full, 24000)
                pcm_i16 = (np.clip(full, -1.0, 1.0) * 32767.0).astype(np.int16)
                _audio_cache.set(akey, CachedTTSResponse(
                    pcm_i16.tobytes(), 24000, len(pcm_i16) / 24000,
                    _voiceid, language))
        except Exception as e:  # pragma: no cover
            print(f"[stream] cache store failed: {e}", flush=True)

    headers = {"X-Accel-Buffering": "no", "X-Cache": "MISS"}  # disable proxy buffering
    return Response(
        stream_with_context(generate()),
        mimetype="audio/pcm",
        direct_passthrough=True,
        headers=headers,
    )

# Language labels for the UI
LANGUAGE_LABELS = {
    "en": "English", "es": "Spanish", "fr": "French", "de": "German",
    "it": "Italian", "pt": "Portuguese", "pl": "Polish", "tr": "Turkish",
    "ru": "Russian", "nl": "Dutch", "cs": "Czech", "ar": "Arabic",
    "zh-cn": "Chinese", "hu": "Hungarian", "ko": "Korean", "ja": "Japanese",
    "hi": "Hindi",
}


@app.route("/")
def index():
    return render_template("index.html", speakers=SPEAKERS, languages=LANGUAGES,
                           labels=LANGUAGE_LABELS)


@app.route("/health")
def health():
    cs = _audio_cache.stats()
    return jsonify({"status": "ok", "model": MODEL_NAME, "device": DEVICE,
                    "fp16": USE_FP16, "warmed": _WARMED, "chunk_default": 12,
                    "cache": {"type": cs["type"], "size": cs["size"],
                              "max_size": cs["max_size"], "ttl_seconds": cs["ttl_seconds"]},
                    "speakers": len(SPEAKERS), "languages": LANGUAGES})


@app.route("/cache/stats")
def cache_stats():
    # Mirrors pipecat-tts-cache management: get_cache_stats()
    return jsonify(_audio_cache.stats())


@app.route("/cache/clear", methods=["POST"])
def cache_clear():
    # Mirrors pipecat-tts-cache management: clear_cache(namespace=...) --
    # namespaced clear matches memory keys "{namespace}:..."; a full clear
    # also drops the durable disk wav layer.
    namespace = request.form.get("namespace") or request.args.get("namespace")
    cleared = _audio_cache.clear(namespace=namespace)
    disk = 0
    if namespace is None:
        for f in os.listdir(app.config["OUTPUT_FOLDER"]):
            if f.startswith("cache_") and f.endswith(".wav"):
                try:
                    os.remove(os.path.join(app.config["OUTPUT_FOLDER"], f))
                    disk += 1
                except OSError:
                    pass
    print(f"[cache] cleared {cleared} memory entries, {disk} disk files"
          f"{f' (namespace={namespace})' if namespace else ''}", flush=True)
    return jsonify({"cleared": cleared, "disk_files_removed": disk,
                    "namespace": namespace})


@app.route("/synthesize", methods=["POST"])
def synthesize():
    text = (request.form.get("text") or "").strip()
    language = request.form.get("language", "en")
    mode = request.form.get("mode", "builtin")  # 'builtin' or 'clone'
    speaker = request.form.get("speaker", SPEAKERS[0] if SPEAKERS else None)

    if not text:
        return jsonify({"error": "Text is required."}), 400
    if language not in LANGUAGES:
        return jsonify({"error": f"Unsupported language '{language}'."}), 400

    kwargs = {"text": text, "language": language}
    fname = f"out_{uuid.uuid4().hex[:12]}.wav"
    out_path = os.path.join(app.config["OUTPUT_FOLDER"], fname)

    if mode == "clone":
        f = request.files.get("reference")
        if f is None or f.filename == "":
            return jsonify({"error": "A reference audio file is required for cloning."}), 400
        safe = secure_filename(f.filename) or "ref.wav"
        ref_path = os.path.join(app.config["UPLOAD_FOLDER"],
                                f"{uuid.uuid4().hex[:8]}_{safe}")
        f.save(ref_path)
        kwargs["speaker_wav"] = ref_path
    else:
        if not speaker or speaker not in SPEAKERS:
            return jsonify({"error": "Choose a valid speaker."}), 400
        kwargs["speaker"] = speaker

    t0 = time.time()
    try:
        with _lock:
            tts.tts_to_file(file_path=out_path, **kwargs)
    except Exception as e:  # pragma: no cover - surface errors to the UI
        return jsonify({"error": str(e)}), 500
    elapsed = time.time() - t0

    return jsonify({
        "audio_url": f"/audio/{fname}",
        "seconds": round(elapsed, 2),
        "mode": mode,
        "language": language,
        "speaker": speaker if mode != "clone" else None,
    })


@app.route("/audio/<path:fname>")
def audio(fname):
    return send_from_directory(app.config["OUTPUT_FOLDER"], fname, mimetype="audio/wav")


# ---- voice-agent API ---------------------------------------------------------
# The agent modules import this module as "engine", so the blueprint must be
# attached at the very bottom, after every app.py definition (incl. SPEAKERS /
# LANGUAGES / model load) has executed.
from agent_api import agent_bp  # noqa: E402

app.register_blueprint(agent_bp)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5002, debug=False, threaded=True)
