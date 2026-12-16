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

def AudioCaching(text=None, language=None, voice_id=None, audio=None,
                 threshold=None):
    """Access TTSCache or look up/store audio in the semantic MongoDB cache.

    With no arguments, returns the existing in-memory TTSCache. Otherwise,
    searches MongoDB for semantically similar text with the same language and
    voice. If there is no match and `audio` is provided, stores those WAV bytes.
    """
    if text is None:
        return _audio_cache
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    if not language or not voice_id:
        raise ValueError("language and voice_id are required")
    if audio is not None and not isinstance(audio, bytes):
        raise TypeError("audio must be WAV bytes")
    if audio is not None and (
        len(audio) < 12 or not audio.startswith(b"RIFF") or audio[8:12] != b"WAVE"
    ):
        raise ValueError("audio must be a WAV file")

    from datetime import datetime, timezone
    from gridfs import GridFS
    from pymongo import MongoClient
    from sentence_transformers import SentenceTransformer

    if not hasattr(AudioCaching, "_mongo_client"):
        with _lock:
            if not hasattr(AudioCaching, "_mongo_client"):
                model = SentenceTransformer(
                    "paraphrase-multilingual-MiniLM-L12-v2")
                client = MongoClient(
                    os.environ.get("AUDIO_CACHE_MONGODB_URI",
                                   "mongodb://127.0.0.1:27017"))
                client.admin.command("ping")
                db = client["AudioDB"]
                AudioCaching._mongo_client = client
                AudioCaching._collection = db["ResponseToAudio"]
                AudioCaching._gridfs = GridFS(db)
                AudioCaching._model = model

    similarity_threshold = (
        float(os.environ.get("AUDIO_CACHE_SIMILARITY_THRESHOLD", "0.90"))
        if threshold is None else float(threshold)
    )
    if not 0.0 <= similarity_threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")

    collection = AudioCaching._collection
    gridfs = AudioCaching._gridfs
    model = AudioCaching._model
    embedding = np.asarray(
        model.encode(text.strip(), normalize_embeddings=True), dtype=np.float32)

    best_doc = None
    best_score = -1.0
    candidates = collection.find(
        {"language": language, "voice_id": voice_id},
        {"embedding": 1, "audio_id": 1},
    )
    for candidate in candidates:
        candidate_embedding = np.asarray(candidate.get("embedding", []),
                                         dtype=np.float32)
        if candidate_embedding.shape != embedding.shape:
            continue
        score = float(np.dot(embedding, candidate_embedding))
        if score > best_score:
            best_doc = candidate
            best_score = score

    if best_doc is not None and best_score >= similarity_threshold:
        audio_bytes = gridfs.get(best_doc["audio_id"]).read()
        return {
            "audio": audio_bytes,
            "cache_hit": True,
            "similarity": best_score,
            "audio_id": str(best_doc["audio_id"]),
        }

    if audio is None:
        return {
            "audio": None,
            "cache_hit": False,
            "similarity": best_score if best_doc is not None else None,
        }

    audio_id = gridfs.put(audio, filename=f"{uuid.uuid4().hex}.wav",
                          content_type="audio/wav")
    result = collection.insert_one({
        "text": text.strip(),
        "language": language,
        "voice_id": voice_id,
        "embedding": embedding.tolist(),
        "audio_id": audio_id,
        "audio_format": "wav",
        "created_at": datetime.now(timezone.utc),
    })
    return {
        "audio": audio,
        "cache_hit": False,
        "similarity": best_score if best_doc is not None else None,
        "audio_id": str(audio_id),
        "document_id": str(result.inserted_id),
    }

def RuleBasedApproachForResponseGeneration(
        user_utterance, conversation_history=None, conversation_state=None,
        hotel_context=None, language="auto"):
    """Classify a hotel call, collect simple booking slots, and draft a reply.

    This is a standalone rule-based response function. It never claims to
    confirm live availability, prices, reservations, or hotel policies; those
    actions are marked for a connected backend or a staff member.
    """
    class ResponseRule:
        """Structured view of one response-pool entry."""

        def __init__(self, values):
            self.intent = values["intent"]
            self.category = values["category"]
            self.triggers = tuple(values["triggers"])
            self.responses = values["responses"]
            self.required_slots = tuple(values["required_slots"])
            self.next_action = values["next_action"]
            self.requires_backend = values["requires_backend"]
            self.requires_human = values["requires_human"]
            self.should_hangup = values.get("should_hangup", False)

        def __getitem__(self, key):
            return getattr(self, key)

        def get(self, key, default=None):
            return getattr(self, key, default)

    class HotelReceptionistBrainEngine:
        """Phrase matcher and response metadata helper for this call."""

        FALLBACK_RESPONSE = (
            "I'm sorry, I didn't understand your request. Could you please "
            "tell me whether you're calling about a reservation, your stay, "
            "hotel services, or something else?"
        )

        def __init__(self, rules):
            self.rules = tuple(ResponseRule(rule) for rule in rules)

        @staticmethod
        def normalize(text):
            value = re.sub(
                r"[^\w\s\u0900-\u097f]", " ", (text or "").casefold())
            return " ".join(value.split())

        @classmethod
        def _contains_phrase(cls, normalized_query, phrase):
            normalized_phrase = cls.normalize(phrase)
            return bool(normalized_phrase) and (
                f" {normalized_phrase} " in f" {normalized_query} ")

        def _find_rule(self, query):
            normalized_query = self.normalize(query)
            if not normalized_query:
                return None, None
            for rule in self.rules:
                matched_triggers = [
                    trigger for trigger in rule["triggers"]
                    if self._contains_phrase(normalized_query, trigger)
                ]
                if matched_triggers:
                    matched_triggers.sort(
                        key=lambda trigger: len(self.normalize(trigger)),
                        reverse=True,
                    )
                    return rule, matched_triggers[0]
            return None, None

        @staticmethod
        def _merge_slots(previous_state=None, new_slots=None):
            merged = {}
            existing = (previous_state or {}).get("slots", {})
            if isinstance(existing, dict):
                merged.update(existing)
            if new_slots:
                merged.update({
                    key: value for key, value in new_slots.items()
                    if value is not None
                })
            return merged

        def respond(self, query, conversation_state=None, slots=None,
                    language="en"):
            rule, matched_trigger = self._find_rule(query)
            known_slots = self._merge_slots(conversation_state, slots)
            if rule is None:
                return {
                    "intent": "clarify_request",
                    "category": "fallback",
                    "matched_trigger": None,
                    "response_text": self.FALLBACK_RESPONSE,
                    "known_slots": known_slots,
                    "missing_slots": [],
                    "next_action": "clarify_request",
                    "requires_backend": False,
                    "requires_human": False,
                    "should_hangup": False,
                }

            required_slots = rule["required_slots"]
            responses = rule["responses"].get(
                language, rule["responses"]["en"])
            return {
                "intent": rule["intent"],
                "category": rule["category"],
                "matched_trigger": matched_trigger,
                "response_text": responses[0],
                "known_slots": known_slots,
                "missing_slots": [
                    slot for slot in required_slots
                    if not known_slots.get(slot)
                ],
                "next_action": rule["next_action"],
                "requires_backend": rule["requires_backend"],
                "requires_human": rule["requires_human"],
                "should_hangup": rule.get("should_hangup", False),
            }

        def respond_to_query(self, query):
            return self.respond(query)["response_text"]

        def list_intents(self):
            return [
                {
                    "intent": rule["intent"],
                    "category": rule["category"],
                    "triggers": list(rule["triggers"]),
                    "required_slots": list(rule["required_slots"]),
                    "next_action": rule["next_action"],
                }
                for rule in self.rules
            ]

    conversation_history = conversation_history or []
    previous_state = conversation_state or {}
    hotel_context = hotel_context or {}
    normalized = " " + HotelReceptionistBrainEngine.normalize(
        user_utterance) + " "

    if language not in {"auto", "en", "hi", "hinglish"}:
        language = "auto"
    if language == "auto":
        if re.search(r"[\u0900-\u097f]", user_utterance or ""):
            language = "hi"
        elif any(token in normalized for token in (
                " namaste ", " haan ", " nahi ", " chahiye ", " kitna ",
                " bataiye ", " bataye ", " karna ", " karwana ")):
            language = "hinglish"
        else:
            language = "en"

    answer_pool = [
        {
            "intent": "emergency",
            "category": "safety",
            "triggers": ("emergency", "fire", "medical emergency", "ambulance",
                         "someone is hurt", "security threat", "aag lag",
                         "madad chahiye", "आपातकाल", "आग लगी", "मदद चाहिए"),
            "responses": {
                "en": ["If anyone is in immediate danger, contact local emergency services now. I can alert hotel staff too. What is happening, and where are you?",
                       "Your safety comes first. Please contact local emergency services if this is urgent. I can notify the hotel team; what is the situation and your location?"],
                "hi": ["अगर किसी को तुरंत खतरा है, तो अभी स्थानीय आपातकालीन सेवा से संपर्क करें। मैं होटल की टीम को भी सूचित कर सकता हूँ। क्या हुआ है और आप कहाँ हैं?",
                       "आपकी सुरक्षा सबसे ज़रूरी है। आपात स्थिति में तुरंत स्थानीय आपातकालीन सेवा से संपर्क करें। कृपया बताइए क्या हुआ है और आप कहाँ हैं।"],
                "hinglish": ["Agar kisi ko turant khatra hai, local emergency services ko abhi contact kijiye. Main hotel team ko bhi alert kar sakta hoon. Kya hua hai aur aap kahan hain?",
                             "Aapki safety sabse zaroori hai. Urgent situation mein local emergency services ko contact kijiye. Kya hua hai aur aapki location kya hai?"],
            },
            "required_slots": [],
            "next_action": "alert_staff_and_emergency_services",
            "requires_backend": True,
            "requires_human": True,
        },
        {
            "intent": "cancel_reservation",
            "category": "cancellation",
            "triggers": ("cancel reservation", "cancel booking", "cancel my booking",
                         "cancel my reservation", "cancel my room", "cancel my stay",
                         "reservation cancel", "booking cancel",
                         "booking radd", "cancel karna", "बुकिंग रद्द",
                         "आरक्षण रद्द"),
            "responses": {
                "en": ["I can help with a cancellation request. The cancellation terms need to be checked against your reservation.",
                       "I can pass along your cancellation request and verify any applicable terms."],
                "hi": ["मैं रद्द करने के अनुरोध में मदद कर सकता हूँ। रद्द करने की शर्तें आपकी बुकिंग देखकर जाँचनी होंगी।",
                       "मैं आपका रद्द करने का अनुरोध आगे भेज सकता हूँ और लागू शर्तें जाँच सकता हूँ।"],
                "hinglish": ["Main cancellation request mein help kar sakta hoon. Cancellation terms aapki booking check karke confirm karni hongi.",
                             "Main aapki cancellation request aage bhejunga; lagu terms booking dekhkar verify hongi."],
            },
            "required_slots": ["reservation_reference"],
            "next_action": "verify_and_cancel_reservation",
            "requires_backend": True,
            "requires_human": False,
        },
        {
            "intent": "modify_reservation",
            "category": "booking_modification",
            "triggers": ("change reservation", "modify reservation", "change booking",
                         "modify booking", "change my dates", "extend my stay",
                         "shorten my stay",                          "booking change", "date badal", "तारीख बदल",
                         "बुकिंग बदल"),
            "responses": {
                "en": ["I can check whether that reservation change can be made. Changes depend on the booking and availability.",
                       "I can help request a change; the updated dates and any difference in price must be verified."],
                "hi": ["मैं जाँच सकता हूँ कि बुकिंग में यह बदलाव संभव है या नहीं। यह उपलब्धता और बुकिंग की शर्तों पर निर्भर करेगा।",
                       "मैं बदलाव का अनुरोध करने में मदद कर सकता हूँ; नई तारीखें और कीमत की पुष्टि करनी होगी।"],
                "hinglish": ["Main check kar sakta hoon ki booking mein yeh change possible hai ya nahi. Yeh availability aur booking terms par depend karega.",
                             "Main change request mein help karunga; new dates aur price verify karni hogi."],
            },
            "required_slots": ["reservation_reference", "requested_change"],
            "next_action": "verify_and_modify_reservation",
            "requires_backend": True,
            "requires_human": False,
        },
        {
            "intent": "reservation_status",
            "category": "existing_reservation",
            "triggers": ("reservation status", "booking status", "confirm my booking",
                         "is my reservation", "did my booking", "booking confirmation",
                         "reservation confirm", "meri booking", "बुकिंग की स्थिति",
                         "बुकिंग की पुष्टि"),
            "responses": {
                "en": ["I can look up the reservation once I have its confirmation reference.",
                       "Let me help check that. I’ll need the reservation confirmation reference."],
                "hi": ["मैं पुष्टि संदर्भ मिलने पर आपकी बुकिंग की स्थिति जाँच सकता हूँ।",
                       "मैं बुकिंग जाँचने में मदद करता हूँ। कृपया पुष्टि संदर्भ बताइए।"],
                "hinglish": ["Confirmation reference milne par main aapki booking status check kar sakta hoon.",
                             "Main booking check kar deta hoon; please confirmation reference batayein."],
            },
            "required_slots": ["reservation_reference"],
            "next_action": "look_up_reservation",
            "requires_backend": True,
            "requires_human": False,
        },
        {
            "intent": "billing_or_refund",
            "category": "pricing_and_payment",
            "triggers": ("bill", "invoice", "receipt", "charge", "charged",
                         "refund", "deposit", "payment status", "payment failed",
                         "गलत शुल्क", "रिफंड", "भुगतान वापस"),
            "responses": {
                "en": ["I can help review a billing or refund question. I’ll need to verify the reservation and the specific charge; please do not share full card details.",
                       "I can route this for a billing check. Please describe the charge or refund status you’re asking about, without sharing full payment-card details."],
                "hi": ["मैं बिल या रिफंड के सवाल में मदद कर सकता हूँ। शुल्क की पुष्टि करनी होगी; कृपया कार्ड का पूरा विवरण साझा न करें।",
                       "मैं बिलिंग जाँच का अनुरोध भेज सकता हूँ। कृपया बताइए किस शुल्क या रिफंड के बारे में पूछ रहे हैं; कार्ड का पूरा विवरण न दें।"],
                "hinglish": ["Main billing ya refund query check karne mein help kar sakta hoon. Please full card details share na karein.",
                             "Main billing check request bhej sakta hoon. Kis charge ya refund ke baare mein pooch rahe hain? Full card details na dein."],
            },
            "required_slots": ["reservation_reference", "issue"],
            "next_action": "verify_billing_or_refund",
            "requires_backend": True,
            "requires_human": False,
        },
        {
            "intent": "room_availability",
            "category": "room_booking",
            "triggers": ("available room", "room availability", "any rooms",
                         "vacancy", "room tonight", "room tomorrow",
                         "do you have a room", "kamra available", "room milega",
                         "कमरा उपलब्ध", "कमरा मिलेगा", "खाली कमरा"),
            "responses": {
                "en": ["I can check availability for you; it depends on the dates and number of guests.",
                       "Certainly. I’ll need the stay dates and guest count to check available rooms."],
                "hi": ["मैं उपलब्धता जाँच सकता हूँ। यह तारीखों और मेहमानों की संख्या पर निर्भर करेगी।",
                       "ज़रूर, उपलब्ध कमरे जाँचने के लिए ठहरने की तारीखें और मेहमानों की संख्या बताइए।"],
                "hinglish": ["Main availability check kar sakta hoon; yeh dates aur guests ki sankhya par depend karegi.",
                             "Zaroor, available rooms check karne ke liye stay dates aur guests ki sankhya batayein."],
            },
            "required_slots": ["check_in_date", "check_out_date", "guest_count"],
            "next_action": "check_room_availability",
            "requires_backend": True,
            "requires_human": False,
        },
        {
            "intent": "new_booking",
            "category": "room_booking",
            "triggers": ("book a room", "book a stay", "make a reservation",
                         "make a booking", "reserve a room", "want to book",
                         "like to book", "room book", "kamra book", "कमरा बुक",
                         "कमरा आरक्षित"),
            "responses": {
                "en": ["I can help start a reservation. I’ll check the details and availability before confirming anything.",
                       "Certainly, I can help with a booking. Let’s collect the stay details first."],
                "hi": ["मैं आरक्षण शुरू करने में मदद कर सकता हूँ। पुष्टि से पहले उपलब्धता और विवरण जाँचे जाएँगे।",
                       "ज़रूर, मैं बुकिंग में मदद करूँगा। पहले ठहरने का विवरण लेते हैं।"],
                "hinglish": ["Main reservation shuru karne mein help kar sakta hoon. Confirm karne se pehle availability aur details check hongi.",
                             "Zaroor, booking mein help karta hoon. Pehle stay ki details lete hain."],
            },
            "required_slots": ["check_in_date", "check_out_date", "guest_count", "room_type"],
            "next_action": "collect_booking_details",
            "requires_backend": True,
            "requires_human": False,
        },
        {
            "intent": "pricing",
            "category": "pricing_and_payment",
            "triggers": ("how much", "price", "prices", "room rate", "room rates",
                         "cost", "tariff", "discount", "offer", "kitna paisa",
                         "kya rate", "payment method", "pay by card", "upi",
                         "कितना किराया", "कीमत", "भुगतान"),
            "responses": {
                "en": ["Rates, taxes, and offers depend on the dates and room type. I’ll verify the current quote rather than guess.",
                       "I can check the current price for your stay. The final amount depends on dates, room choice, and applicable charges."],
                "hi": ["दर, कर और ऑफ़र तारीखों और कमरे के प्रकार पर निर्भर करते हैं। मैं अनुमान लगाने के बजाय मौजूदा कीमत जाँचूँगा।",
                       "मैं आपके ठहरने की मौजूदा कीमत जाँच सकता हूँ। अंतिम राशि तारीख, कमरे और लागू शुल्क पर निर्भर करेगी।"],
                "hinglish": ["Rates, taxes aur offers dates aur room type par depend karte hain. Main guess karne ke bajay current quote verify karunga.",
                             "Main aapke stay ka current price check kar sakta hoon. Final amount dates, room choice aur charges par depend karega."],
            },
            "required_slots": ["check_in_date", "check_out_date"],
            "next_action": "retrieve_current_rate",
            "requires_backend": True,
            "requires_human": False,
        },
        {
            "intent": "check_in",
            "category": "arrival_and_departure",
            "triggers": ("check in", "checkin", "arrived", "early arrival",
                         "early check", "checking in", "pahuncha", "checkin karna",
                         "चेक इन", "चेक-इन", "पहुँच गया"),
            "responses": {
                "en": ["Welcome. I can help with check-in; please have your identification and reservation details ready.",
                       "Welcome to the hotel. I’ll help get your arrival checked; may I have the reservation reference?"],
                "hi": ["स्वागत है। मैं चेक-इन में मदद कर सकता हूँ; कृपया पहचान पत्र और बुकिंग का विवरण तैयार रखें।",
                       "होटल में आपका स्वागत है। चेक-इन के लिए कृपया बुकिंग संदर्भ बताइए।"],
                "hinglish": ["Welcome. Check-in mein help karta hoon; please apna ID aur reservation details ready rakhein.",
                             "Hotel mein aapka swagat hai. Check-in ke liye reservation reference batayein."],
            },
            "required_slots": ["reservation_reference"],
            "next_action": "process_guest_check_in",
            "requires_backend": True,
            "requires_human": False,
        },
        {
            "intent": "check_out",
            "category": "arrival_and_departure",
            "triggers": ("check out", "checkout", "checking out", "leave today",
                         "late checkout", "late check out", "check out time",
                         "checkout time", "check out karna", "चेक आउट",
                         "चेक-आउट"),
            "responses": {
                "en": ["I can help with check-out and confirm any outstanding details with the front desk.",
                       "I hope you enjoyed your stay. May I have your room number so I can assist with check-out?"],
                "hi": ["मैं चेक-आउट में मदद कर सकता हूँ और बाकी विवरण फ्रंट डेस्क से पुष्टि करूँगा।",
                       "आशा है आपका ठहरना अच्छा रहा। चेक-आउट में मदद के लिए कृपया कमरा नंबर बताइए।"],
                "hinglish": ["Main check-out mein help kar sakta hoon aur baaki details front desk se confirm karunga.",
                             "Umeed hai aapka stay achha raha. Check-out help ke liye room number batayein."],
            },
            "required_slots": [],
            "next_action": "assist_with_check_out",
            "requires_backend": True,
            "requires_human": False,
        },
        {
            "intent": "room_information",
            "category": "room_information",
            "triggers": ("room type", "room size", "deluxe", "suite", "standard room",
                         "bed type", "room capacity", "extra bed", "room mein kya",
                         "कमरे का प्रकार", "कमरे में क्या", "अतिरिक्त बिस्तर"),
            "responses": {
                "en": ["I can provide details about a room type. Which room are you asking about?",
                       "Room features vary by type. Tell me the room name or feature you’d like me to check."],
                "hi": ["मैं कमरे के प्रकार की जानकारी दे सकता हूँ। आप किस कमरे के बारे में पूछ रहे हैं?",
                       "कमरे की सुविधाएँ प्रकार के अनुसार अलग हो सकती हैं। कृपया कमरा या सुविधा बताइए।"],
                "hinglish": ["Main room type ki details de sakta hoon. Aap kis room ke baare mein pooch rahe hain?",
                             "Room features type ke hisaab se alag ho sakte hain. Room ya feature batayein."],
            },
            "required_slots": [],
            "next_action": "provide_verified_room_information",
            "requires_backend": True,
            "requires_human": False,
        },
        {
            "intent": "amenities",
            "category": "hotel_facilities",
            "triggers": ("amenity", "amenities", "facilities", "gym", "fitness",
                         "pool", "swimming", "spa", "laundry", "wifi", "wi fi",
                         "internet", "parking", "restaurant", "breakfast", "room service",
                         "सुविधा", "वाईफाई", "वाई-फाई", "पार्किंग", "नाश्ता",
                         "कमरे में खाना"),
            "responses": {
                "en": ["I can check the hotel’s facilities and their current hours. Which service are you interested in?",
                       "Tell me which facility you’re asking about, and I’ll confirm the available details."],
                "hi": ["मैं होटल की सुविधाओं और उनके समय की जानकारी जाँच सकता हूँ। आप किस सेवा के बारे में पूछ रहे हैं?",
                       "कृपया सुविधा बताइए; मैं उपलब्ध जानकारी की पुष्टि करूँगा।"],
                "hinglish": ["Main hotel facilities aur unke current hours check kar sakta hoon. Aap kis service ke baare mein pooch rahe hain?",
                             "Facility batayein; main available details confirm karunga."],
            },
            "required_slots": [],
            "next_action": "provide_verified_facility_information",
            "requires_backend": True,
            "requires_human": False,
        },
        {
            "intent": "location_and_transport",
            "category": "location",
            "triggers": ("address", "directions", "where are you", "location",
                         "airport transfer", "airport shuttle", "shuttle", "taxi",
                         "transport", "train station", "nearest", "पता",
                         "रास्ता", "हवाई अड्डा", "टैक्सी"),
            "responses": {
                "en": ["I can help with directions or transport options. Where are you travelling from, or what address do you need?",
                       "I’ll check the hotel’s verified location and transport information. What would be most helpful?"],
                "hi": ["मैं रास्ते या परिवहन के विकल्पों में मदद कर सकता हूँ। आप कहाँ से आ रहे हैं या किस पते की ज़रूरत है?",
                       "मैं होटल के पते और परिवहन की सत्यापित जानकारी जाँचूँगा। आपको किस जानकारी की ज़रूरत है?"],
                "hinglish": ["Main directions ya transport options mein help kar sakta hoon. Aap kahan se aa rahe hain ya kaunsa address chahiye?",
                             "Main hotel location aur transport details verify karunga. Aapko kya jaanna hai?"],
            },
            "required_slots": [],
            "next_action": "provide_verified_location_or_transport",
            "requires_backend": True,
            "requires_human": False,
        },
        {
            "intent": "housekeeping_or_maintenance",
            "category": "in_stay_support",
            "triggers": ("housekeeping", "clean my room", "cleaning", "towels",
                         "toiletries", "maintenance", "not working", "broken",
                         "leaking", "no hot water", "air conditioning", "ac not working",
                         "तौलिया", "सफाई", "मरम्मत", "गर्म पानी नहीं"),
            "responses": {
                "en": ["I’m sorry about that. I can send the request to the hotel team. What is your room number, and what needs attention?",
                       "I’ll help report this to the right team. Please tell me your room number and briefly describe the issue."],
                "hi": ["इसके लिए खेद है। मैं होटल की टीम को अनुरोध भेज सकता हूँ। कृपया कमरा नंबर और समस्या बताइए।",
                       "मैं इसे सही टीम तक पहुँचाने में मदद करूँगा। आपका कमरा नंबर और समस्या क्या है?"],
                "hinglish": ["Iske liye sorry. Main hotel team ko request bhej sakta hoon. Room number aur issue batayein.",
                             "Main ise sahi team tak pahunchata hoon. Please room number aur problem batayein."],
            },
            "required_slots": ["room_number", "issue"],
            "next_action": "create_guest_service_request",
            "requires_backend": True,
            "requires_human": False,
        },
        {
            "intent": "complaint",
            "category": "complaint",
            "triggers": ("complaint", "unhappy", "not satisfied", "bad experience",
                         "noise complaint", "too loud", "dirty room", "rude",
                         "शिकायत", "शोर", "कमरा गंदा"),
            "responses": {
                "en": ["I’m sorry this has happened. I’ll make sure your concern reaches a staff member who can help. What happened?",
                       "Thank you for telling me. I’m sorry for the trouble; please describe the issue so I can route it appropriately."],
                "hi": ["ऐसा होने के लिए खेद है। मैं आपकी बात मदद कर सकने वाले कर्मचारी तक पहुँचाऊँगा। क्या हुआ था?",
                       "बताने के लिए धन्यवाद। परेशानी के लिए खेद है; कृपया समस्या बताएँ ताकि मैं सही टीम तक पहुँचा सकूँ।"],
                "hinglish": ["Aisa hone ke liye sorry. Main aapki concern staff tak pahunchata hoon. Kya hua tha?",
                             "Batane ke liye thanks. Problem briefly batayein, main sahi team tak route karunga."],
            },
            "required_slots": ["issue"],
            "next_action": "route_guest_complaint",
            "requires_backend": True,
            "requires_human": True,
        },
        {
            "intent": "accessibility_or_special_request",
            "category": "special_requests",
            "triggers": ("wheelchair", "accessible", "accessibility", "mobility",
                         "crib", "baby cot", "quiet room", "high floor",
                         "connecting room", "special request", "pet", "dog", "cat",
                         "व्हीलचेयर", "सुलभ कमरा", "पालतू जानवर"),
            "responses": {
                "en": ["I can record that preference and check what can be arranged. Requests are subject to availability and hotel policy.",
                       "I’ll check the suitable options. What accommodation or arrangement do you need, and for which dates?"],
                "hi": ["मैं आपकी पसंद दर्ज करके उपलब्ध व्यवस्था जाँच सकता हूँ। अनुरोध उपलब्धता और होटल की नीति पर निर्भर होंगे।",
                       "मैं उपयुक्त विकल्प जाँचूँगा। आपको किस सुविधा की ज़रूरत है और किन तारीखों के लिए?"],
                "hinglish": ["Main aapki preference note karke available arrangement check kar sakta hoon. Request availability aur hotel policy par depend karegi.",
                             "Main suitable options check karunga. Kya arrangement chahiye aur kin dates ke liye?"],
            },
            "required_slots": [],
            "next_action": "check_special_request",
            "requires_backend": True,
            "requires_human": False,
        },
        {
            "intent": "group_or_event_booking",
            "category": "group_and_events",
            "triggers": ("group booking", "group reservation", "multiple rooms",
                         "conference", "wedding", "event booking", "corporate booking",
                         "long stay", "function", "समूह बुकिंग", "शादी",
                         "कार्यक्रम"),
            "responses": {
                "en": ["I can route a group or event enquiry to the team that handles it. What dates, guest count, and event type should I include?",
                       "We can look into group arrangements. Please share the dates, approximate number of guests or rooms, and the event type."],
                "hi": ["मैं समूह या कार्यक्रम की पूछताछ संबंधित टीम तक पहुँचा सकता हूँ। तारीखें, मेहमानों की संख्या और कार्यक्रम का प्रकार बताइए।",
                       "समूह की व्यवस्था जाँची जा सकती है। कृपया तारीखें, मेहमानों या कमरों की संख्या और कार्यक्रम का प्रकार बताइए।"],
                "hinglish": ["Main group ya event enquiry sahi team tak bhej sakta hoon. Dates, guest count aur event type batayein.",
                             "Group arrangement check karne ke liye dates, guests ya rooms ki sankhya aur event type share karein."],
            },
            "required_slots": ["check_in_date", "guest_count"],
            "next_action": "route_group_booking_enquiry",
            "requires_backend": True,
            "requires_human": True,
        },
        {
            "intent": "human_handoff",
            "category": "call_management",
            "triggers": ("speak to a person", "real person", "human agent",
                         "front desk", "receptionist", "speak to manager",
                         "talk to someone", "operator", "किसी व्यक्ति से बात",
                         "मैनेजर से बात"),
            "responses": {
                "en": ["I can ask a member of the reception team to speak with you. Please hold while I arrange assistance.",
                       "Certainly. I’ll route your call to a staff member for personal assistance."],
                "hi": ["मैं रिसेप्शन टीम के सदस्य से आपकी बात करवाने का अनुरोध करूँगा। कृपया सहायता की व्यवस्था होने तक प्रतीक्षा करें।",
                       "ज़रूर, मैं आपकी कॉल व्यक्तिगत सहायता के लिए कर्मचारी तक पहुँचाता हूँ।"],
                "hinglish": ["Main reception team ke member se aapki baat karwane ki request karta hoon. Please hold kijiye.",
                             "Zaroor, main aapki call personal assistance ke liye staff tak route karta hoon."],
            },
            "required_slots": [],
            "next_action": "transfer_to_staff",
            "requires_backend": True,
            "requires_human": True,
        },
        {
            "intent": "callback_request",
            "category": "call_management",
            "triggers": ("call me back", "callback", "call back later",
                         "phone me later", "call me tomorrow", "बाद में फोन",
                         "वापस कॉल"),
            "responses": {
                "en": ["I can pass on a callback request. What time would be convenient for the hotel team to call you?",
                       "Certainly. I’ll ask the team to call you back; what time would suit you?"],
                "hi": ["मैं वापस कॉल का अनुरोध भेज सकता हूँ। होटल की टीम किस समय कॉल करे?",
                       "ज़रूर, मैं टीम से वापस कॉल करने को कहूँगा। आपके लिए कौन-सा समय सुविधाजनक है?"],
                "hinglish": ["Main callback request bhej sakta hoon. Hotel team kis time call kare?",
                             "Zaroor, main team se callback ke liye kahunga. Aapke liye kaunsa time convenient hai?"],
            },
            "required_slots": ["callback_time"],
            "next_action": "schedule_callback",
            "requires_backend": True,
            "requires_human": True,
        },
        {
            "intent": "greeting",
            "category": "opening",
            "triggers": ("hello", "hi", "good morning", "good afternoon",
                         "good evening", "namaste", "namaskar", "salaam",
                         "नमस्ते", "नमस्कार"),
            "responses": {
                "en": ["Hello, thank you for calling {hotel_name}. How may I help you today?",
                       "Good day, you’ve reached {hotel_name}. What can I help you with?"],
                "hi": ["नमस्ते, {hotel_name} में आपका स्वागत है। मैं आपकी क्या मदद कर सकता हूँ?",
                       "नमस्कार, आपने {hotel_name} में कॉल किया है। बताइए, मैं कैसे मदद करूँ?"],
                "hinglish": ["Hello, {hotel_name} mein aapka swagat hai. Main aapki kya help kar sakta hoon?",
                             "Namaste, aapne {hotel_name} mein call kiya hai. Batayein, main kaise help karun?"],
            },
            "required_slots": [],
            "next_action": "listen_for_request",
            "requires_backend": False,
            "requires_human": False,
        },
        {
            "intent": "thanks",
            "category": "conversation_management",
            "triggers": ("thank you", "thanks", "that helps", "shukriya",
                         "dhanyavaad", "धन्यवाद", "शुक्रिया"),
            "responses": {
                "en": ["You’re welcome. Is there anything else I can help with?",
                       "You’re very welcome. What else can I assist you with?"],
                "hi": ["आपका स्वागत है। क्या मैं किसी और चीज़ में मदद कर सकता हूँ?",
                       "खुशी हुई मदद करके। क्या आपको किसी और सहायता की ज़रूरत है?"],
                "hinglish": ["Aapka swagat hai. Kya main kisi aur cheez mein help kar sakta hoon?",
                             "Khushi hui help karke. Kya aur kisi assistance ki zaroorat hai?"],
            },
            "required_slots": [],
            "next_action": "continue_or_close_call",
            "requires_backend": False,
            "requires_human": False,
        },
        {
            "intent": "closing",
            "category": "closing",
            "triggers": ("goodbye", "bye", "that is all", "nothing else",
                         "no more help", "alvida", "bas itna hi", "अलविदा",
                         "बस इतना ही"),
            "responses": {
                "en": ["Thank you for calling {hotel_name}. We look forward to welcoming you. Goodbye!",
                       "Thank you for your time. Please call us again if you need anything. Goodbye!"],
                "hi": ["{hotel_name} में कॉल करने के लिए धन्यवाद। फिर मिलेंगे, नमस्ते!",
                       "आपके समय के लिए धन्यवाद। ज़रूरत पड़ने पर फिर कॉल कीजिए। नमस्ते!"],
                "hinglish": ["{hotel_name} mein call karne ke liye thanks. Aapka din achha rahe. Goodbye!",
                             "Thanks for calling. Zaroorat ho toh phir call kijiye. Namaste!"],
            },
            "required_slots": [],
            "next_action": "end_call",
            "requires_backend": False,
            "requires_human": False,
            "should_hangup": True,
        },
    ]

    brain_engine = HotelReceptionistBrainEngine(answer_pool)
    matched, _matched_trigger = brain_engine._find_rule(user_utterance)
    extracted_slots = {}
    utterance = user_utterance or ""

    room_match = re.search(
        r"\b(standard|deluxe|premium|suite|family|single|double|twin)\b",
        utterance, re.IGNORECASE)
    if room_match:
        extracted_slots["room_type"] = room_match.group(1).title()
    guest_match = re.search(
        r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
        r"(?:guests?|people|persons?|adults?|pax)\b",
        utterance, re.IGNORECASE)
    if guest_match:
        guest_count = guest_match.group(1).lower()
        number_words = {
            "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
            "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
        }
        extracted_slots["guest_count"] = int(
            guest_count if guest_count.isdigit() else number_words[guest_count])
    room_count_match = re.search(
        r"\b(\d+)\s+rooms?\b", utterance, re.IGNORECASE)
    if room_count_match:
        extracted_slots["room_count"] = int(room_count_match.group(1))
    room_number_match = re.search(
        r"\broom\s+(?:number|no\.?|#)\s*([A-Z0-9-]+)\b|"
        r"\broom\s+#?(\d{1,5}[A-Z]?)\b",
        utterance, re.IGNORECASE)
    if room_number_match:
        extracted_slots["room_number"] = next(
            group for group in room_number_match.groups() if group)
    date_matches = re.findall(
        r"\b(?:\d{4}-\d{1,2}-\d{1,2}|\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?|"
        r"today|tonight|tomorrow|this weekend|next week|"
        r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
        utterance, re.IGNORECASE)
    if date_matches:
        pending_slots = previous_state.get("pending_slots", [])
        previous_slots = previous_state.get("slots", {})
        next_date_slots = [
            slot for slot in pending_slots
            if slot in ("check_in_date", "check_out_date")
            and not previous_slots.get(slot)
        ]
        if len(date_matches) > 1:
            extracted_slots["check_in_date"] = date_matches[0]
            extracted_slots["check_out_date"] = date_matches[1]
        elif next_date_slots:
            extracted_slots[next_date_slots[0]] = date_matches[0]
        elif not previous_state.get("slots", {}).get("check_in_date"):
            extracted_slots["check_in_date"] = date_matches[0]
        else:
            extracted_slots["check_out_date"] = date_matches[0]
    reference_match = re.search(
        r"\b(?:confirmation|reservation|booking)\s*(?:number|no|code|reference|ref)?"
        r"\s*(?:is|:|#)?\s*([A-Z0-9-]{5,})\b",
        utterance, re.IGNORECASE)
    if reference_match:
        extracted_slots["reservation_reference"] = reference_match.group(1)
    time_match = re.search(
        r"\b(?:at\s+)?(\d{1,2}(?::\d{2})?\s?(?:am|pm)|"
        r"morning|afternoon|evening)\b",
        utterance, re.IGNORECASE)
    if time_match:
        extracted_slots["callback_time"] = time_match.group(1).strip()

    slots = brain_engine._merge_slots(previous_state, extracted_slots)
    if matched is None and previous_state.get("pending_intent"):
        matched = next(
            (entry for entry in brain_engine.rules
             if entry["intent"] == previous_state["pending_intent"]),
            None,
        )
    if matched is None:
        matched = {
            "intent": "clarify_request",
            "category": "fallback",
            "responses": {
                "en": ["I’m sorry, I didn’t catch that. Are you calling about a booking, your stay, hotel services, or something else?",
                       "Could you please repeat that or tell me a little more about what you need?"],
                "hi": ["क्षमा कीजिए, मैं समझ नहीं पाया। क्या आप बुकिंग, अपने ठहरने, होटल की सेवा या किसी और चीज़ के बारे में पूछ रहे हैं?",
                       "कृपया दोबारा बताइए या अपनी ज़रूरत के बारे में थोड़ा और समझाइए।"],
                "hinglish": ["Sorry, main samajh nahi paya. Kya aap booking, stay, hotel service ya kisi aur cheez ke baare mein pooch rahe hain?",
                             "Please dobara batayein ya apni request thodi detail mein samjhaiye."],
            },
            "required_slots": [],
            "next_action": "clarify_request",
            "requires_backend": False,
            "requires_human": False,
        }

    pending_slots = previous_state.get("pending_slots", [])
    if len(pending_slots) == 1 and pending_slots[0] in (
            "issue", "requested_change"):
        extracted_slots.setdefault(pending_slots[0], utterance.strip())
        slots[pending_slots[0]] = extracted_slots[pending_slots[0]]
    if matched["intent"] in (
            "housekeeping_or_maintenance", "complaint", "billing_or_refund"):
        extracted_slots.setdefault("issue", utterance.strip())
        slots.setdefault("issue", utterance.strip())

    missing_slots = [
        slot for slot in matched["required_slots"] if not slots.get(slot)
    ]
    response_options = matched["responses"].get(language, matched["responses"]["en"])
    turn_number = int(previous_state.get("turn_number", len(conversation_history)))
    response_text = response_options[turn_number % len(response_options)]

    hotel_name = str(hotel_context.get("hotel_name", "the hotel"))
    response_text = response_text.format(hotel_name=hotel_name)
    slot_labels = {
        "en": {
            "check_in_date": "check-in date",
            "check_out_date": "check-out date",
            "guest_count": "number of guests",
            "room_type": "preferred room type",
            "reservation_reference": "reservation confirmation reference",
            "requested_change": "the change you would like",
            "room_number": "room number",
            "issue": "a brief description of the issue",
            "room_count": "number of rooms",
            "callback_time": "a convenient callback time",
        },
        "hi": {
            "check_in_date": "चेक-इन की तारीख",
            "check_out_date": "चेक-आउट की तारीख",
            "guest_count": "मेहमानों की संख्या",
            "room_type": "पसंदीदा कमरे का प्रकार",
            "reservation_reference": "बुकिंग पुष्टि संदर्भ",
            "requested_change": "आप कौन-सा बदलाव चाहते हैं",
            "room_number": "कमरा नंबर",
            "issue": "समस्या का संक्षिप्त विवरण",
            "room_count": "कमरों की संख्या",
            "callback_time": "वापस कॉल करने का सुविधाजनक समय",
        },
        "hinglish": {
            "check_in_date": "check-in date",
            "check_out_date": "check-out date",
            "guest_count": "guests ki sankhya",
            "room_type": "pasandida room type",
            "reservation_reference": "booking confirmation reference",
            "requested_change": "aapko kaunsa change chahiye",
            "room_number": "room number",
            "issue": "issue ki chhoti si detail",
            "room_count": "rooms ki sankhya",
            "callback_time": "callback ka convenient time",
        },
    }
    if missing_slots:
        labels = slot_labels[language]
        missing_text = ", ".join(labels.get(slot, slot) for slot in missing_slots)
        if language == "hi":
            response_text += f" कृपया यह जानकारी बताइए: {missing_text}।"
        elif language == "hinglish":
            response_text += f" Please yeh details batayein: {missing_text}."
        else:
            response_text += f" Please share: {missing_text}."

    updated_state = dict(previous_state)
    updated_state.update({
        "slots": slots,
        "current_intent": matched["intent"],
        "pending_intent": matched["intent"] if missing_slots else None,
        "pending_slots": missing_slots,
        "language": language,
        "turn_number": turn_number + 1,
        "history_turns": len(conversation_history),
    })
    return {
        "intent": matched["intent"],
        "sub_intent": matched["category"],
        "language": language,
        "response_text": response_text,
        "extracted_slots": extracted_slots,
        "missing_slots": missing_slots,
        "next_action": matched["next_action"],
        "updated_state": updated_state,
        "requires_backend": matched["requires_backend"],
        "requires_human": matched["requires_human"],
        "should_hangup": matched.get("should_hangup", False),
    }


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
