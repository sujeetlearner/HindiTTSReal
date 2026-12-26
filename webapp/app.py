import os
import hashlib
import json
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

from hotel_response_pool import (
    HOTEL_ANSWER_POOL,
    HOTEL_COMPLETION_RESPONSES,
    HOTEL_FALLBACK_RESPONSE,
    HOTEL_FALLBACK_RESPONSES,
    HOTEL_SLOT_LABELS,
)
import prerendered_speech as ps
import rule_debug as rd

from hotel_dates import extract_hotel_dates
from hotel_extractor import (
    BOOKING_MODIFICATION_CUE_PATTERN as _BOOKING_MODIFICATION_CUE_RE,
    BOOKING_SLOT_NAMES,
    booking_correction_detected as _booking_correction_detected,
    booking_signature as _booking_signature,
)
from hotel_hybrid_extractor import extract_hotel_slots_hybrid
from hotel_normalization import (
    add_nights_to_iso,
    extract_stay_nights,
    format_day_month_iso,
    resolve_relative_later_date,
)
from hotel_booking_responses import (
    DEFAULT_BOOKING_ROOM_NUMBER,
    booking_confirmation_segments,
    compose_booking_incomplete_response_segments,
    duplicate_booking_response,
    format_missing_slots,
    room_options_response,
)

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
    return ps.normalize_speech_text(text)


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
    # phrase | voice | language | sample-rate | channels. `hinglish` maps to
    # the `en` XTTS language in the shared speech-cache module.
    return ps.speech_cache_key(text, voice_id, language)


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


def _configured_speech_voice_id():
    fallback = SPEAKERS[0] if SPEAKERS else None
    return ps.default_voice_id(fallback)


def _preload_prerendered_speech():
    cache = ps.get_runtime_cache()
    voice_id = _configured_speech_voice_id()
    cache.configure(
        voice_id=voice_id,
        languages=ps.configured_languages(),
        corpus_version=ps.configured_corpus_version(),
    )
    if os.environ.get("SPEECH_CACHE_ENABLED", "1") == "0":
        print("[speech-cache] disabled by SPEECH_CACHE_ENABLED=0", flush=True)
        return 0
    if os.environ.get("SPEECH_CACHE_PRELOAD", "1") == "0":
        print("[speech-cache] preload disabled by SPEECH_CACHE_PRELOAD=0",
              flush=True)
        return 0
    count = cache.preload(voice_id)
    print(
        f"[speech-cache] preload voice={voice_id} clips={count} "
        f"languages={','.join(cache.languages)} "
        f"version={cache.corpus_version}",
        flush=True,
    )
    return count


def _cached_response_bytes(key, voice_id, language):
    """Return (pcm_bytes, hit_type) or (None, None).

    Order: pre-rendered Mongo cache (single active voice) -> in-process
    TTSCache -> durable disk wav. On a preload/voice-switch failure the
    function silently falls through to live synthesis.
    """
    if os.environ.get("SPEECH_CACHE_ENABLED", "1") != "0":
        try:
            speech_cache = ps.get_runtime_cache()
            if speech_cache.ensure_voice(voice_id):
                resp = speech_cache.lookup(key)
                if resp is not None:
                    return resp.pcm, "PRELOADED"
        except Exception as exc:
            print(f"[speech-cache] lookup failed: {exc}", flush=True)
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


_preload_prerendered_speech()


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

class _SemanticIntentIndex:
    """Lazy multilingual embedding index used as a fallback intent matcher.

    Exact trigger phrases stay the primary matcher; the embedding index only
    scores the utterance when no phrase matched, so paraphrases in English,
    Hindi or Hinglish still route to the right rule. The model and trigger
    embeddings are cached at module level because the engine class below is
    rebuilt on every RuleBasedApproachForResponseGeneration call.
    """

    MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
    MIN_SCORE = float(os.environ.get("SEMANTIC_INTENT_MIN_SCORE", "0.60"))
    MIN_MARGIN = float(os.environ.get("SEMANTIC_INTENT_MIN_MARGIN", "0.04"))
    ENABLED = os.environ.get("SEMANTIC_INTENT_ENABLED", "1") != "0"

    _model = None
    _load_attempted = False
    _lock = threading.Lock()
    _indexes = {}
    _examples = None
    _examples_lock = threading.Lock()

    @classmethod
    def _get_model(cls):
        if cls._load_attempted:
            return cls._model
        with cls._lock:
            if not cls._load_attempted:
                cls._load_attempted = True
                try:
                    from sentence_transformers import SentenceTransformer
                    cls._model = SentenceTransformer(cls.MODEL_NAME)
                except Exception as exc:
                    print(f"[intent] semantic matcher unavailable: {exc}")
                    cls._model = None
        return cls._model

    @classmethod
    def _get_examples(cls):
        if cls._examples is not None:
            return cls._examples
        with cls._examples_lock:
            if cls._examples is None:
                examples = []
                path = os.environ.get(
                    "INTENT_DATASET_PATH",
                    os.path.join(
                        os.path.dirname(os.path.dirname(
                            os.path.abspath(__file__))),
                        "intent", "hotel_intents.csv"))
                try:
                    import csv
                    with open(path, newline="", encoding="utf-8") as handle:
                        for row in csv.DictReader(handle):
                            text = (row.get("text") or "").strip()
                            intent = (row.get("intent") or "").strip()
                            if text and intent:
                                examples.append((intent, text))
                except Exception as exc:
                    print(f"[intent] semantic examples unavailable: {exc}")
                cls._examples = tuple(examples)
        return cls._examples

    @classmethod
    def _get_index(cls, rules):
        signature = tuple(
            (rule["intent"], tuple(rule["triggers"])) for rule in rules)
        index = cls._indexes.get(signature)
        if index is not None:
            return index
        model = cls._get_model()
        if model is None:
            return None
        phrases = []
        owners = []
        rule_index_by_intent = {}
        for rule_index, rule in enumerate(rules):
            rule_index_by_intent[rule["intent"]] = rule_index
            for trigger in rule["triggers"]:
                phrases.append(trigger)
                owners.append(rule_index)
        for intent_name, example_text in cls._get_examples():
            if intent_name == "out_of_scope":
                rule_index = -1
            else:
                rule_index = rule_index_by_intent.get(intent_name)
            if rule_index is not None:
                phrases.append(example_text)
                owners.append(rule_index)
        embeddings = model.encode(
            phrases, normalize_embeddings=True, convert_to_numpy=True)
        index = (embeddings, np.asarray(owners), tuple(phrases))
        cls._indexes[signature] = index
        return index

    @classmethod
    def match(cls, rules, query, classifier_prediction=None):
        if not cls.ENABLED:
            rd.trace_event(
                "intent.semantic.match",
                fn="_SemanticIntentIndex.match",
                enabled=False,
                query=query,
            )
            return None
        index = cls._get_index(rules)
        if index is None:
            rd.trace_event(
                "intent.semantic.match",
                fn="_SemanticIntentIndex.match",
                index_available=False,
                query=query,
            )
            return None
        embeddings, owners, phrases = index
        query_embedding = cls._model.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True)[0]
        scores = embeddings @ query_embedding
        best_owner = None
        best_score = -1.0
        best_phrase = None
        scored_owners = []
        for owner in np.unique(owners):
            mask = owners == owner
            owner_scores = scores[mask]
            top_scores = np.sort(
                owner_scores)[-min(3, owner_scores.size):]
            owner_score = (
                0.8 * float(owner_scores.max())
                + 0.2 * float(top_scores.mean())
            )
            owner_int = int(owner)
            scored_owners.append({
                "owner": owner_int,
                "intent": (
                    "out_of_scope" if owner_int < 0
                    else rules[owner_int]["intent"]
                ),
                "score": round(float(owner_score), 4),
            })
            if owner_score > best_score:
                best_score = owner_score
                best_owner = owner_int
                masked_indices = np.flatnonzero(mask)
                best_index = masked_indices[int(np.argmax(owner_scores))]
                best_phrase = phrases[best_index]
        sorted_owners = sorted(
            scored_owners, key=lambda item: item["score"], reverse=True)
        second_score = (
            float(sorted_owners[1]["score"])
            if len(sorted_owners) > 1 else 0.0
        )
        margin = round(float(best_score) - second_score, 4)
        best_intent = (
            "out_of_scope" if best_owner is not None and best_owner < 0
            else (rules[best_owner]["intent"]
                  if best_owner is not None else None)
        )
        classifier_top_intent = None
        classifier_top_score = None
        if isinstance(classifier_prediction, dict):
            alternatives = classifier_prediction.get("alternatives") or []
            if alternatives:
                classifier_top_intent = alternatives[0].get("intent")
                classifier_top_score = alternatives[0].get("score")
        classifier_agrees = (
            classifier_top_intent is None
            or classifier_top_intent == best_intent
        )
        base_matched = bool(
            best_owner is not None and best_owner >= 0
            and best_score >= cls.MIN_SCORE
        )
        margin_ok = margin >= cls.MIN_MARGIN
        consistency_ok = classifier_agrees or margin >= 0.15
        matched = bool(base_matched and margin_ok and consistency_ok)
        rejection_reason = None
        if best_owner is None:
            rejection_reason = "no_owner"
        elif best_owner < 0:
            rejection_reason = "out_of_scope_owner"
        elif not base_matched:
            rejection_reason = "below_min_score"
        elif not margin_ok:
            rejection_reason = "margin_too_small"
        elif not consistency_ok:
            rejection_reason = "classifier_disagrees"
        rd.trace_event(
            "intent.semantic.match",
            fn="_SemanticIntentIndex.match",
            enabled=True,
            query=query,
            index_size=len(phrases),
            best_owner=best_owner,
            best_intent=best_intent,
            best_score=round(float(best_score), 4),
            min_score=cls.MIN_SCORE,
            semantic_margin=margin,
            min_margin=cls.MIN_MARGIN,
            classifier_top_intent=classifier_top_intent,
            classifier_top_score=(
                round(float(classifier_top_score), 4)
                if classifier_top_score is not None else None),
            classifier_agrees=classifier_agrees,
            base_matched=base_matched,
            margin_ok=margin_ok,
            consistency_ok=consistency_ok,
            matched=matched,
            rejection_reason=rejection_reason,
            best_phrase=best_phrase,
            top_owners=sorted_owners[:5],
        )
        if not matched:
            return None
        return rules[best_owner], best_phrase, best_score


_INTENT_CLASSIFIER = None
_INTENT_CLASSIFIER_LOAD_ATTEMPTED = False
_INTENT_CLASSIFIER_LOCK = threading.Lock()


def _get_hotel_intent_classifier():
    """Load the trained intent classifier once; return None if unavailable."""
    global _INTENT_CLASSIFIER, _INTENT_CLASSIFIER_LOAD_ATTEMPTED
    if _INTENT_CLASSIFIER_LOAD_ATTEMPTED:
        return _INTENT_CLASSIFIER
    with _INTENT_CLASSIFIER_LOCK:
        if not _INTENT_CLASSIFIER_LOAD_ATTEMPTED:
            _INTENT_CLASSIFIER_LOAD_ATTEMPTED = True
            if os.environ.get("INTENT_CLASSIFIER_ENABLED", "1") == "0":
                return None
            try:
                intent_dir = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "intent")
                if intent_dir not in sys.path:
                    sys.path.append(intent_dir)
                from intent_classifier import HotelIntentClassifier
                model_path = os.environ.get(
                    "INTENT_CLASSIFIER_PATH",
                    os.path.join(intent_dir, "hotel_intent_classifier.joblib"))
                if not os.path.exists(model_path):
                    print(f"[intent] classifier model missing: {model_path}")
                    _INTENT_CLASSIFIER = None
                else:
                    _INTENT_CLASSIFIER = HotelIntentClassifier(
                        model_path=model_path)
            except Exception as exc:
                print(f"[intent] classifier unavailable: {exc}")
                _INTENT_CLASSIFIER = None
    return _INTENT_CLASSIFIER


_MULTI_INTENT_MODULE = None
_MULTI_INTENT_LOAD_ATTEMPTED = False
_MULTI_INTENT_LOCK = threading.Lock()


def _get_multi_intent_module():
    global _MULTI_INTENT_MODULE, _MULTI_INTENT_LOAD_ATTEMPTED
    if _MULTI_INTENT_LOAD_ATTEMPTED:
        return _MULTI_INTENT_MODULE
    with _MULTI_INTENT_LOCK:
        if not _MULTI_INTENT_LOAD_ATTEMPTED:
            _MULTI_INTENT_LOAD_ATTEMPTED = True
            if os.environ.get("MULTI_INTENT_ENABLED", "1") == "0":
                return None
            try:
                intent_dir = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "intent")
                if intent_dir not in sys.path:
                    sys.path.append(intent_dir)
                import hotel_multi_intent
                _MULTI_INTENT_MODULE = hotel_multi_intent
            except Exception as exc:
                print(f"[intent] multi-intent module unavailable: {exc}")
                _MULTI_INTENT_MODULE = None
    return _MULTI_INTENT_MODULE


def _debug_tasks(tasks):
    return [
        {
            "task_id": task.get("task_id"),
            "intent": task.get("intent"),
            "status": task.get("status"),
            "polarity": task.get("polarity"),
            "evidence": task.get("evidence"),
            "slots": task.get("slots") or {},
            "missing_slots": list(task.get("missing_slots") or []),
            "errors": list(task.get("errors") or []),
            "match_type": task.get("match_type"),
            "score": task.get("score"),
            "source": task.get("source"),
        }
        for task in (tasks or [])
        if isinstance(task, dict)
    ]


def _debug_state_summary(state):
    state = state or {}
    return {
        "turn_number": state.get("turn_number", 0),
        "current_intent": state.get("current_intent"),
        "pending_intent": state.get("pending_intent"),
        "pending_slots": list(state.get("pending_slots") or []),
        "active_task_id": state.get("active_task_id"),
        "language": state.get("language"),
        "slots": state.get("slots") or {},
        "normalized_slots": state.get("normalized_slots") or {},
        "tasks": _debug_tasks(state.get("tasks")),
    }


def _debug_speech_summary(speech):
    if not isinstance(speech, dict):
        return speech
    return {
        "prebuilt": speech.get("prebuilt"),
        "cache_key": speech.get("cache_key"),
        "pcm_url": speech.get("pcm_url"),
        "language": speech.get("language"),
        "source_language": speech.get("source_language"),
        "voice_id": speech.get("voice_id"),
        "segment_count": (
            len(speech.get("segments") or [])
            if speech.get("segments") is not None else None
        ),
        "segments_prebuilt": speech.get("segments_prebuilt"),
        "compose_url": speech.get("compose_url"),
    }


def _speech_metadata(text, language="en", speaker=None, segments=None):
    """Map a generated reply to its pre-rendered speech cache entry/entries."""
    rd.trace_event(
        "speech.metadata.start",
        fn="_speech_metadata",
        text=text,
        language=language,
        speaker=speaker,
        segment_count=len(segments) if segments is not None else None,
    )
    try:
        ps_mod = globals().get("ps")
        if ps_mod is None:
            webapp_dir = os.path.dirname(os.path.abspath(__file__))
            if webapp_dir not in sys.path:
                sys.path.insert(0, webapp_dir)
            import prerendered_speech as ps_mod
        cache = ps_mod.get_runtime_cache()
        speakers = globals().get("SPEAKERS") or []
        fallback_speaker = speakers[0] if speakers else None
        if speaker:
            voice_id = ps_mod.voice_id_for_speaker(speaker)
        else:
            voice_id = (
                cache.requested_voice_id
                or ps_mod.default_voice_id(fallback_speaker)
            )
        cache_enabled = os.environ.get("SPEECH_CACHE_ENABLED", "1") != "0"
        if cache_enabled:
            try:
                cache.ensure_voice(voice_id)
            except Exception:
                pass
        tts_language = ps_mod.resolve_tts_language(language)
        key = ps_mod.speech_cache_key(text, voice_id, tts_language)
        prebuilt = cache_enabled and bool(cache.contains(key))
        payload = {
            "text": text,
            "language": tts_language,
            "source_language": language,
            "voice_id": voice_id,
            "cache_key": key,
            "prebuilt": prebuilt,
            "pcm_url": f"/speech/{key}.pcm" if prebuilt else None,
            "stream_url": "/stream",
        }
        if segments is not None:
            segment_payload = []
            all_prebuilt = True
            for segment in segments:
                segment = str(segment).strip()
                if not segment:
                    continue
                segment_key = ps_mod.speech_cache_key(
                    segment, voice_id, tts_language)
                segment_prebuilt = cache_enabled and bool(
                    cache.contains(segment_key))
                all_prebuilt = all_prebuilt and segment_prebuilt
                segment_payload.append({
                    "text": segment,
                    "cache_key": segment_key,
                    "prebuilt": segment_prebuilt,
                    "pcm_url": (
                        f"/speech/{segment_key}.pcm"
                        if segment_prebuilt else None
                    ),
                })
            payload["segments"] = segment_payload
            payload["segments_prebuilt"] = all_prebuilt
            payload["compose_url"] = "/speech/compose"
        rd.trace_event(
            "speech.metadata.result",
            fn="_speech_metadata",
            voice_id=voice_id,
            tts_language=tts_language,
            cache_key=key,
            prebuilt=prebuilt,
            pcm_url=payload["pcm_url"],
            segment_count=(
                len(payload.get("segments") or [])
                if "segments" in payload else None
            ),
            segments_prebuilt=payload.get("segments_prebuilt"),
            compose_url=payload.get("compose_url"),
            cache_enabled=cache_enabled,
        )
        return payload
    except Exception as exc:
        rd.trace_event(
            "speech.metadata.error",
            fn="_speech_metadata",
            error_type=type(exc).__name__,
            error=str(exc),
        )
        print(f"[speech-cache] metadata unavailable: {exc}", flush=True)
        return None


def RuleBasedApproachForResponseGeneration(
        user_utterance, conversation_history=None, conversation_state=None,
        hotel_context=None, language="auto", speaker=None):
    """Classify a hotel call, collect simple booking slots, and draft a reply.

    This is a standalone rule-based response function. It never claims to
    confirm live availability, prices, reservations, or hotel policies; those
    actions are marked for a connected backend or a staff member.
    """
    started_trace = None
    if not rd.has_trace():
        started_trace = rd.begin_trace(
            "RuleBasedApproachForResponseGeneration",
            fn="RuleBasedApproachForResponseGeneration",
            utterance=user_utterance,
            language=language,
            speaker=speaker,
        )
    try:
        result = _rule_based_response_generation_impl(
            user_utterance,
            conversation_history=conversation_history,
            conversation_state=conversation_state,
            hotel_context=hotel_context,
            language=language,
            speaker=speaker,
        )
        rd.trace_event(
            "rule_engine.return",
            fn="RuleBasedApproachForResponseGeneration",
            intent=result.get("intent"),
            sub_intent=result.get("sub_intent"),
            language=result.get("language"),
            response_text=result.get("response_text"),
            extracted_slots=result.get("extracted_slots"),
            missing_slots=result.get("missing_slots"),
            multi_intent=result.get("multi_intent", False),
            plan_status=result.get("plan_status"),
            next_action=result.get("next_action"),
            updated_state=_debug_state_summary(result.get("updated_state")),
            speech_summary=_debug_speech_summary(result.get("speech")),
        )
        return result
    except Exception as exc:
        rd.trace_event(
            "rule_engine.exception",
            fn="RuleBasedApproachForResponseGeneration",
            error_type=type(exc).__name__,
            error=str(exc),
        )
        raise
    finally:
        if started_trace is not None:
            rd.end_trace(
                started_trace,
                fn="RuleBasedApproachForResponseGeneration",
            )


def _rule_based_response_generation_impl(
        user_utterance, conversation_history=None, conversation_state=None,
        hotel_context=None, language="auto", speaker=None):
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

        FALLBACK_RESPONSE = HOTEL_FALLBACK_RESPONSE

        def __init__(self, rules, semantic_enabled=True):
            self.rules = tuple(ResponseRule(rule) for rule in rules)
            self.rules_by_intent = {
                rule["intent"]: rule for rule in self.rules}
            self.semantic_enabled = semantic_enabled

        NEGATION_CUES = frozenset({
            "not", "no", "never", "without", "dont", "doesnt", "didnt",
            "isnt", "wont", "cant", "cannot", "nahi", "nahin", "mat", "na",
            "नहीं", "मत", "ना",
        })

        @staticmethod
        def normalize(text):
            cleaned = (
                (text or "").casefold().replace("'", "").replace("’", ""))
            value = re.sub(r"[^\w\s\u0900-\u097f]", " ", cleaned)
            return " ".join(value.split())

        @classmethod
        def _contains_phrase(cls, normalized_query, phrase):
            normalized_phrase = cls.normalize(phrase)
            return bool(normalized_phrase) and (
                f" {normalized_phrase} " in f" {normalized_query} ")

        @classmethod
        def _is_negated_match(cls, normalized_query, trigger):
            query_tokens = normalized_query.split()
            phrase_tokens = cls.normalize(trigger).split()
            if not phrase_tokens:
                return False
            size = len(phrase_tokens)
            for index in range(len(query_tokens) - size + 1):
                if query_tokens[index:index + size] == phrase_tokens:
                    before = query_tokens[max(0, index - 4):index]
                    after = query_tokens[index + size:index + size + 3]
                    return any(
                        token in cls.NEGATION_CUES
                        for token in before + after)
            return False

        def _find_rule_detailed(self, query, allow_negated=False):
            """Phrase -> trained classifier -> semantic fallback."""
            normalized_query = self.normalize(query)
            rd.trace_event(
                "intent.find_rule.start",
                fn="HotelReceptionistBrainEngine._find_rule_detailed",
                query=query,
                normalized_query=normalized_query,
                semantic_enabled=self.semantic_enabled,
                allow_negated=allow_negated,
            )
            if not normalized_query:
                rd.trace_event(
                    "intent.find_rule.empty",
                    fn="HotelReceptionistBrainEngine._find_rule_detailed",
                    query=query,
                )
                return None
            best_rule = None
            best_trigger = None
            best_length = 0
            best_negated_rule = None
            best_negated_trigger = None
            best_negated_length = 0
            phrase_matches = []
            negated_matches = []
            for rule in self.rules:
                for trigger in rule["triggers"]:
                    if self._contains_phrase(normalized_query, trigger):
                        length = len(self.normalize(trigger))
                        if self._is_negated_match(normalized_query, trigger):
                            negated_matches.append({
                                "intent": rule["intent"],
                                "trigger": trigger,
                                "length": length,
                            })
                            if length > best_negated_length:
                                best_negated_rule = rule
                                best_negated_trigger = trigger
                                best_negated_length = length
                            continue
                        phrase_matches.append({
                            "intent": rule["intent"],
                            "trigger": trigger,
                            "length": length,
                        })
                        if length > best_length:
                            best_rule = rule
                            best_trigger = trigger
                            best_length = length
            rd.trace_event(
                "intent.phrase_scan.result",
                fn="HotelReceptionistBrainEngine._find_rule_detailed",
                phrase_match_count=len(phrase_matches),
                phrase_matches=phrase_matches[:20],
                negated_match_count=len(negated_matches),
                negated_matches=negated_matches[:20],
                best_intent=(
                    best_rule["intent"] if best_rule is not None else None),
                best_trigger=best_trigger,
                best_length=best_length,
                best_negated_intent=(
                    best_negated_rule["intent"]
                    if best_negated_rule is not None else None),
                best_negated_trigger=best_negated_trigger,
                best_negated_length=best_negated_length,
            )
            if best_rule is not None:
                rd.trace_event(
                    "intent.selected",
                    fn="HotelReceptionistBrainEngine._find_rule_detailed",
                    intent=best_rule["intent"],
                    match_type="phrase",
                    matched_trigger=best_trigger,
                    classification_score=None,
                    semantic_similarity=None,
                )
                return {
                    "rule": best_rule,
                    "match_type": "phrase",
                    "matched_trigger": best_trigger,
                    "classification_score": None,
                    "candidates": [],
                    "semantic_similarity": None,
                }
            if allow_negated and best_negated_rule is not None:
                rd.trace_event(
                    "intent.selected",
                    fn="HotelReceptionistBrainEngine._find_rule_detailed",
                    intent=best_negated_rule["intent"],
                    match_type="phrase_negated",
                    matched_trigger=best_negated_trigger,
                    classification_score=None,
                    semantic_similarity=None,
                    negated=True,
                )
                return {
                    "rule": best_negated_rule,
                    "match_type": "phrase_negated",
                    "matched_trigger": best_negated_trigger,
                    "classification_score": None,
                    "candidates": [],
                    "semantic_similarity": None,
                    "negated": True,
                }
            classifier = _get_hotel_intent_classifier()
            rd.trace_event(
                "intent.classifier.lookup",
                fn="_get_hotel_intent_classifier",
                available=classifier is not None,
            )
            if classifier is not None:
                try:
                    prediction = classifier.predict(normalized_query)
                except Exception as exc:
                    print(f"[intent] classifier prediction failed: {exc}")
                    rd.trace_event(
                        "intent.classifier.result",
                        fn="HotelIntentClassifier.predict",
                        error_type=type(exc).__name__,
                        error=str(exc),
                    )
                    prediction = None
                rd.trace_event(
                    "intent.classifier.result",
                    fn="HotelIntentClassifier.predict",
                    status=(
                        prediction.get("status") if prediction else None),
                    intent=(
                        prediction.get("intent") if prediction else None),
                    score=(
                        prediction.get("score") if prediction else None),
                    margin=(
                        prediction.get("margin") if prediction else None),
                    alternatives=(
                        prediction.get("alternatives") if prediction else []),
                )
                if prediction and prediction.get("status") == "matched":
                    rule = self.rules_by_intent.get(prediction["intent"])
                    if rule is not None:
                        rd.trace_event(
                            "intent.selected",
                            fn="HotelReceptionistBrainEngine._find_rule_detailed",
                            intent=rule["intent"],
                            match_type="trained_classifier",
                            matched_trigger=None,
                            classification_score=prediction["score"],
                            margin=prediction.get("margin"),
                            candidates=prediction["alternatives"],
                            semantic_similarity=None,
                        )
                        return {
                            "rule": rule,
                            "match_type": "trained_classifier",
                            "matched_trigger": None,
                            "classification_score": prediction["score"],
                            "candidates": prediction["alternatives"],
                            "semantic_similarity": None,
                        }
                    rd.trace_event(
                        "intent.classifier.no_rule",
                        fn="HotelReceptionistBrainEngine._find_rule_detailed",
                        predicted_intent=prediction["intent"],
                    )
                elif prediction and prediction.get("status") == "out_of_scope":
                    rd.trace_event(
                        "intent.classifier.out_of_scope",
                        fn="HotelReceptionistBrainEngine._find_rule_detailed",
                        intent=prediction.get("intent"),
                        score=prediction.get("score"),
                        next_step="semantic_fallback",
                    )
            if self.semantic_enabled:
                rd.trace_event(
                    "intent.semantic.call",
                    fn="_SemanticIntentIndex.match",
                    enabled=_SemanticIntentIndex.ENABLED,
                    min_score=_SemanticIntentIndex.MIN_SCORE,
                    min_margin=_SemanticIntentIndex.MIN_MARGIN,
                )
                result = _SemanticIntentIndex.match(
                    self.rules, normalized_query,
                    classifier_prediction=prediction)
                if result is not None:
                    rule, matched_phrase, score = result
                    rd.trace_event(
                        "intent.selected",
                        fn="HotelReceptionistBrainEngine._find_rule_detailed",
                        intent=rule["intent"],
                        match_type="semantic_similarity",
                        matched_trigger=matched_phrase,
                        classification_score=None,
                        semantic_similarity=round(float(score), 4),
                    )
                    return {
                        "rule": rule,
                        "match_type": "semantic_similarity",
                        "matched_trigger": matched_phrase,
                        "classification_score": None,
                        "candidates": [],
                        "semantic_similarity": score,
                    }
            else:
                rd.trace_event(
                    "intent.semantic.skipped",
                    fn="HotelReceptionistBrainEngine._find_rule_detailed",
                    reason="semantic_enabled=False",
                )
            rd.trace_event(
                "intent.find_rule.unmatched",
                fn="HotelReceptionistBrainEngine._find_rule_detailed",
                query=query,
            )
            return None

        def _find_rule(self, query):
            detailed = self._find_rule_detailed(query)
            if detailed is None:
                return None, None
            return detailed["rule"], detailed["matched_trigger"]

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
    rd.trace_event(
        "rule_engine.enter",
        fn="_rule_based_response_generation_impl",
        utterance=user_utterance,
        requested_language=language,
        speaker=speaker,
        normalized_query=normalized.strip(),
        conversation_history_count=len(conversation_history),
        conversation_history_tail=conversation_history[-6:],
        previous_state=_debug_state_summary(previous_state),
        hotel_context=hotel_context,
    )

    requested_language = language
    language_reason = "explicit"
    if language not in {"auto", "en", "hi", "hinglish"}:
        language = "auto"
        language_reason = "invalid_fell_back_to_auto"
    if language == "auto":
        if re.search(r"[\u0900-\u097f]", user_utterance or ""):
            language = "hi"
            language_reason = "auto_devanagari_script"
        elif any(token in normalized for token in (
                " namaste ", " haan ", " nahi ", " chahiye ", " kitna ",
                " bataiye ", " bataye ", " karna ", " karwana ")):
            language = "hinglish"
            language_reason = "auto_hinglish_cue"
        else:
            language = "en"
            language_reason = "auto_default_english"
    rd.trace_event(
        "language.resolved",
        fn="_rule_based_response_generation_impl",
        requested_language=requested_language,
        resolved_language=language,
        reason=language_reason,
    )

    preliminary_extraction = extract_hotel_slots_hybrid(
        user_utterance or "", previous_state=previous_state,
        language=language)
    preliminary_slots = preliminary_extraction["slots"]
    preliminary_meta = preliminary_extraction["metadata"]
    rd.trace_event(
        "slots.preliminary_extraction",
        fn="extract_hotel_slots_hybrid",
        extracted_slots=preliminary_slots,
        normalized_slots=preliminary_meta.get("normalized_slots") or {},
        pending_fills=preliminary_meta["pending_fills"],
        room_type_question=preliminary_meta["room_type_question"],
        room_type_unknown=preliminary_meta["room_type_unknown"],
        room_options_requested=preliminary_meta["room_options_requested"],
        date_assignment=preliminary_meta["date_assignment"],
        extraction_mode=preliminary_meta.get("extraction_mode"),
        extraction_sources=preliminary_meta.get("extraction_sources") or {},
        validation_errors=preliminary_meta.get("validation_errors") or [],
        llm_attempted=preliminary_meta.get("llm_attempted"),
        llm_used=preliminary_meta.get("llm_used"),
        llm_applied=preliminary_meta.get("llm_applied"),
        llm_skipped_reason=preliminary_meta.get("llm_skipped_reason"),
        llm_error_type=preliminary_meta.get("llm_error_type"),
        extraction_latency_ms=preliminary_meta.get("extraction_latency_ms"),
    )
    if preliminary_meta.get("llm_attempted"):
        rd.trace_event(
            "slots.llm_extraction",
            fn="extract_hotel_slots_hybrid",
            model=preliminary_meta.get("llm_model"),
            llm_used=preliminary_meta.get("llm_used"),
            llm_applied=preliminary_meta.get("llm_applied"),
            skipped_reason=preliminary_meta.get("llm_skipped_reason"),
            error_type=preliminary_meta.get("llm_error_type"),
            error=preliminary_meta.get("llm_error"),
            confidence=preliminary_meta.get("llm_confidence"),
            latency_ms=preliminary_meta.get("llm_latency_ms"),
            added_slots=preliminary_meta.get("llm_added_slots") or [],
            rejected_slots=preliminary_meta.get("llm_rejected_slots") or [],
            conflicts=preliminary_meta.get("llm_conflicts") or [],
            uncertain_fields=preliminary_meta.get("llm_uncertain_fields") or [],
            intent_hint=preliminary_meta.get("llm_intent_hint"),
            is_correction=preliminary_meta.get("llm_is_correction"),
        )

    stay_nights = extract_stay_nights(user_utterance or "")
    booking_correction_detected = _booking_correction_detected(
        user_utterance, previous_state, preliminary_slots, stay_nights)
    booking_modification_detected = bool(
        (previous_state.get("slots") or {}).get("booking_status")
        == "confirmed"
        and not booking_correction_detected
        and _BOOKING_MODIFICATION_CUE_RE.search(user_utterance or ""))
    rd.trace_event(
        "booking.correction_check",
        fn="_booking_correction_detected",
        stay_nights=stay_nights,
        booking_correction_detected=booking_correction_detected,
        booking_modification_detected=booking_modification_detected,
        previous_booking_status=(
            (previous_state.get("slots") or {}).get("booking_status")),
        extracted_slots=preliminary_slots,
    )
    answer_pool = HOTEL_ANSWER_POOL

    brain_engine = HotelReceptionistBrainEngine(answer_pool)
    rd.trace_event(
        "intent.engine_initialized",
        fn="HotelReceptionistBrainEngine",
        rule_count=len(brain_engine.rules),
        intents=[rule["intent"] for rule in brain_engine.rules],
    )
    multi_module = _get_multi_intent_module()
    rd.trace_event(
        "multi.module_lookup",
        fn="_get_multi_intent_module",
        available=multi_module is not None,
    )
    multi_plan = None
    courtesy_collapse_intent = None
    if (multi_module is not None
            and not booking_correction_detected
            and not booking_modification_detected):
        has_multi_markers = multi_module.has_multi_intent_markers(
            user_utterance)
        previous_tasks = list(previous_state.get("tasks") or [])
        clauses = multi_module.split_clauses(user_utterance)
        rd.trace_event(
            "multi.markers",
            fn="has_multi_intent_markers",
            utterance=user_utterance,
            has_multi_markers=has_multi_markers,
            marker_source=(
                "multi_marker_or_previous_tasks"
                if has_multi_markers or previous_tasks
                else "none"
            ),
            clauses=clauses,
            split_fn="split_clauses",
            previous_task_count=len(previous_tasks),
            previous_tasks=_debug_tasks(previous_tasks),
        )
        if has_multi_markers or previous_state.get("tasks"):
            def _match_multi_clause(clause):
                rd.trace_event(
                    "multi.clause_match.start",
                    fn="_match_multi_clause",
                    clause=clause,
                )
                detailed = brain_engine._find_rule_detailed(
                    clause, allow_negated=True)
                if detailed is None:
                    rd.trace_event(
                        "multi.clause_match.result",
                        fn="_match_multi_clause",
                        clause=clause,
                        matched=False,
                        intent=None,
                    )
                    return None
                rule = detailed["rule"]
                match_payload = {
                    "rule": rule,
                    "intent": rule["intent"],
                    "match_type": detailed.get("match_type"),
                    "matched_trigger": detailed.get("matched_trigger"),
                    "score": (
                        detailed.get("classification_score")
                        or detailed.get("semantic_similarity")),
                }
                rd.trace_event(
                    "multi.clause_match.result",
                    fn="_match_multi_clause",
                    clause=clause,
                    matched=True,
                    intent=rule["intent"],
                    match_type=detailed.get("match_type"),
                    matched_trigger=detailed.get("matched_trigger"),
                    classification_score=detailed.get(
                        "classification_score"),
                    semantic_similarity=detailed.get(
                        "semantic_similarity"),
                    negated=bool(detailed.get("negated")),
                )
                return match_payload

            multi_pipeline = multi_module.MultiIntentPipeline(
                rules=brain_engine.rules,
                match_clause=_match_multi_clause,
                intent_classifier=_get_hotel_intent_classifier(),
            )
            multi_hotel_name = str(
                hotel_context.get("hotel_name", "the hotel"))
            multi_turn = int(previous_state.get(
                "turn_number", len(conversation_history)))
            if (previous_state.get("tasks")
                    and multi_module.is_confirmation_reply(user_utterance)):
                confirmation_plan = multi_pipeline.confirm_ready_tasks(
                    user_utterance,
                    conversation_state=previous_state,
                    language=language,
                    hotel_name=multi_hotel_name,
                    turn_number=multi_turn,
                )
                if confirmation_plan is not None:
                    multi_plan = confirmation_plan
                    rd.trace_event(
                        "multi.confirmation.applied",
                        fn="MultiIntentPipeline.confirm_ready_tasks",
                        task_count=confirmation_plan.get("task_count"),
                        tasks=_debug_tasks(confirmation_plan.get("tasks")),
                        response_text=confirmation_plan.get("response_text"),
                    )
            if multi_plan is None and has_multi_markers:
                rd.trace_event(
                    "multi.pipeline.plan.call",
                    fn="MultiIntentPipeline.plan",
                    utterance=user_utterance,
                    clauses=clauses,
                    turn_number=multi_turn,
                    active_task_id=previous_state.get("active_task_id"),
                )
                candidate = multi_pipeline.plan(
                    user_utterance,
                    conversation_state=previous_state,
                    language=language,
                    hotel_name=multi_hotel_name,
                    turn_number=multi_turn,
                )
                rd.trace_event(
                    "multi.pipeline.plan.result",
                    fn="MultiIntentPipeline.plan",
                    found=candidate is not None,
                    should_use=(
                        candidate.get("should_use")
                        if candidate else False),
                    status=candidate.get("status") if candidate else None,
                    source=candidate.get("source") if candidate else None,
                    task_count=(
                        candidate.get("task_count") if candidate else None),
                    primary_task_id=(
                        candidate.get("primary_task_id")
                        if candidate else None),
                    missing_slots=(
                        candidate.get("missing_slots")
                        if candidate else None),
                    response_text=(
                        candidate.get("response_text")
                        if candidate else None),
                    tasks=_debug_tasks(
                        candidate.get("tasks") if candidate else None),
                )
                if candidate and candidate.get("should_use"):
                    multi_plan = candidate
            if multi_plan is None and previous_state.get("tasks"):
                rd.trace_event(
                    "multi.pipeline.continue_tasks.call",
                    fn="MultiIntentPipeline.continue_tasks",
                    utterance=user_utterance,
                    active_task_id=previous_state.get("active_task_id"),
                    previous_tasks=_debug_tasks(
                        previous_state.get("tasks")),
                )
                multi_plan = multi_pipeline.continue_tasks(
                    user_utterance,
                    conversation_state=previous_state,
                    language=language,
                    hotel_name=multi_hotel_name,
                    turn_number=multi_turn,
                )
                rd.trace_event(
                    "multi.pipeline.continue_tasks.result",
                    fn="MultiIntentPipeline.continue_tasks",
                    found=multi_plan is not None,
                    status=(
                        multi_plan.get("status")
                        if multi_plan else None),
                    active_task_id=(
                        multi_plan.get("active_task_id")
                        if multi_plan else None),
                    missing_slots=(
                        multi_plan.get("missing_slots")
                        if multi_plan else None),
                    response_text=(
                        multi_plan.get("response_text")
                        if multi_plan else None),
                    tasks=_debug_tasks(
                        (multi_plan or {}).get("tasks")),
                )
            if multi_plan is None:
                rd.trace_event(
                    "multi.path.not_taken",
                    fn="_rule_based_response_generation_impl",
                    reason="no_plan_should_use_or_continuation",
                    has_multi_markers=has_multi_markers,
                    previous_task_count=len(previous_tasks),
                )
    elif multi_module is None:
        rd.trace_event(
            "multi.path.not_taken",
            fn="_rule_based_response_generation_impl",
            reason="multi_intent_module_unavailable",
        )
    if (multi_plan is not None
            and multi_plan.get("source") != "confirmation"
            and not previous_state.get("tasks")):
        active_plan_tasks = [
            task for task in multi_plan.get("tasks") or []
            if task.get("status") not in {"skipped", "rejected", "deferred"}
        ]
        substantive_tasks = [
            task for task in active_plan_tasks
            if task.get("intent") not in {"greeting", "thanks"}
        ]
        courtesy_tasks = [
            task for task in active_plan_tasks
            if task.get("intent") in {"greeting", "thanks"}
        ]
        if (len(substantive_tasks) == 1 and courtesy_tasks
                and all(task.get("polarity") == "positive"
                        for task in active_plan_tasks)):
            courtesy_collapse_intent = substantive_tasks[0].get("intent")
            rd.trace_event(
                "multi.path.not_taken",
                fn="_rule_based_response_generation_impl",
                reason="courtesy_intents_collapsed",
                substantive_intent=courtesy_collapse_intent,
                courtesy_intents=[
                    task.get("intent") for task in courtesy_tasks],
            )
            multi_plan = None
    if multi_plan is not None:
        previous_pending_intent = previous_state.get("pending_intent")
        previous_pending_slots = list(
            previous_state.get("pending_slots") or [])
        multi_positive_intents = {
            task["intent"] for task in multi_plan["tasks"]
            if task.get("intent")
            and task.get("status") not in {"skipped", "rejected"}
            and task.get("polarity", "positive") == "positive"
        }
        booking_followup_intents = {
            "check_in", "check_out", "room_information",
            "room_availability", "new_booking",
        }
        booking_slots_extracted = sorted(
            set(BOOKING_SLOT_NAMES) & set(preliminary_slots))
        reject_reason = None
        if previous_pending_intent and previous_pending_slots:
            if previous_pending_intent == "new_booking":
                reject_reason = "pending_booking_state_preserved"
            elif not multi_positive_intents:
                reject_reason = "pending_no_active_positive_tasks"
            elif multi_positive_intents <= booking_followup_intents:
                reject_reason = "pending_booking_followup_fill"
        elif (booking_slots_extracted
              and multi_positive_intents
              and multi_positive_intents <= booking_followup_intents
              and (len(booking_slots_extracted) >= 2
                   or preliminary_meta["room_options_requested"])):
            reject_reason = "booking_details_with_room_question"
        if reject_reason:
            rd.trace_event(
                "multi.path.not_taken",
                fn="_rule_based_response_generation_impl",
                reason=reject_reason,
                pending_intent=previous_pending_intent,
                positive_intents=sorted(multi_positive_intents),
                booking_slots_extracted=booking_slots_extracted,
                room_options_requested=(
                    preliminary_meta["room_options_requested"]),
                extracted_dates=extract_hotel_dates(user_utterance),
            )
            multi_plan = None
    if multi_plan is not None:
        active_tasks = [
            task for task in multi_plan["tasks"]
            if task["status"] not in {"skipped", "rejected"}
        ]
        primary_task = next(
            (task for task in active_tasks
             if task["task_id"] == multi_plan.get("primary_task_id")),
            active_tasks[0] if active_tasks else None,
        )
        primary_intent = (
            primary_task["intent"] if primary_task else "clarify_request")
        missing_flat = list(multi_plan.get("missing_slots") or [])
        multi_state = dict(previous_state)
        multi_normalized = dict(
            previous_state.get("normalized_slots") or {})
        for slot, value in (
                preliminary_meta.get("normalized_slots") or {}).items():
            if slot in preliminary_slots:
                multi_normalized[slot] = value
        multi_state.update({
            "tasks": multi_plan["tasks"],
            "normalized_slots": multi_normalized,
            "active_task_id": (
                multi_plan.get("active_task_id")
                or multi_plan.get("primary_task_id")),
            "pending_intents": [
                task["intent"] for task in active_tasks
                if task.get("status") == "needs_slots"
            ],
            "pending_slots": missing_flat,
            "current_intent": primary_intent,
            "pending_intent": primary_intent if missing_flat else None,
            "language": language,
            "turn_number": (
                int(previous_state.get(
                    "turn_number", len(conversation_history))) + 1),
            "history_turns": len(conversation_history),
        })
        rd.trace_event(
            "multi.plan.summary",
            fn="_rule_based_response_generation_impl",
            plan_status=multi_plan.get("status"),
            source=multi_plan.get("source"),
            primary_task_id=multi_plan.get("primary_task_id"),
            primary_intent=primary_intent,
            active_task_id=multi_plan.get("active_task_id"),
            active_task_count=len(active_tasks),
            missing_slots=missing_flat,
            tasks=_debug_tasks(multi_plan.get("tasks")),
            response_text=multi_plan.get("response_text", ""),
            updated_state=_debug_state_summary(multi_state),
        )
        multi_text = multi_plan.get("response_text", "")
        multi_segments = None
        if multi_plan.get("confirmation_acknowledged"):
            multi_segments = [multi_text]
        else:
            try:
                multi_segments = multi_pipeline.planner.response_segments(
                    multi_plan,
                    language=language,
                    hotel_name=multi_hotel_name,
                    turn_number=multi_turn,
                )
            except Exception as exc:
                rd.trace_event(
                    "multi.response_segments.error",
                    fn="MultiIntentPlanner.response_segments",
                    error_type=type(exc).__name__,
                    error=str(exc),
                )
                multi_segments = None
        rd.trace_event(
            "multi.response_segments",
            fn="MultiIntentPlanner.response_segments",
            segment_count=(
                len(multi_segments) if multi_segments is not None else None),
            segments=multi_segments,
        )
        rd.trace_event(
            "rule_engine.exit",
            fn="_rule_based_response_generation_impl",
            branch="multi_intent",
            intent=primary_intent,
            sub_intent="multi_intent",
            language=language,
            response_text=multi_text,
            missing_slots=missing_flat,
            updated_state=_debug_state_summary(multi_state),
        )
        return {
            "intent": primary_intent,
            "sub_intent": "multi_intent",
            "language": language,
            "response_text": multi_text,
            "speech": _speech_metadata(
                multi_text, language, speaker=speaker,
                segments=multi_segments),
            "extracted_slots": {
                task["task_id"]: task.get("slots", {})
                for task in multi_plan["tasks"]
            },
            "missing_slots": missing_flat,
            "tasks": multi_plan["tasks"],
            "multi_intent": True,
            "plan_status": multi_plan.get("status"),
            "next_action": (
                multi_plan.get("next_action") or "clarify_request"),
            "requires_backend": bool(multi_plan.get("requires_backend")),
            "requires_human": bool(multi_plan.get("requires_human")),
            "should_hangup": False,
            "updated_state": multi_state,
        }
    detailed_match = brain_engine._find_rule_detailed(
        user_utterance, allow_negated=True)
    matched = detailed_match["rule"] if detailed_match else None
    _matched_trigger = (
        detailed_match.get("matched_trigger") if detailed_match else None)
    negated_request = bool(
        detailed_match and detailed_match.get("negated"))
    rd.trace_event(
        "intent.direct_match",
        fn="HotelReceptionistBrainEngine._find_rule_detailed",
        matched=matched is not None,
        intent=matched["intent"] if matched is not None else None,
        match_type=(
            detailed_match.get("match_type") if detailed_match else None),
        matched_trigger=_matched_trigger,
        classification_score=(
            detailed_match.get("classification_score")
            if detailed_match else None),
        semantic_similarity=(
            detailed_match.get("semantic_similarity")
            if detailed_match else None),
        negated=negated_request,
    )
    if booking_correction_detected:
        matched = brain_engine.rules_by_intent.get("new_booking")
        negated_request = False
        rd.trace_event(
            "intent.booking_correction_override",
            fn="_booking_correction_detected",
            intent="new_booking",
            extracted_slots=preliminary_slots,
            stay_nights=stay_nights,
        )
    elif booking_modification_detected:
        matched = brain_engine.rules_by_intent.get("modify_reservation")
        negated_request = False
        rd.trace_event(
            "intent.booking_modification_override",
            fn="_booking_modification_cue",
            intent="modify_reservation",
            extracted_slots=preliminary_slots,
        )
    elif courtesy_collapse_intent:
        collapsed_rule = brain_engine.rules_by_intent.get(
            courtesy_collapse_intent)
        if collapsed_rule is not None:
            matched = collapsed_rule
            negated_request = False
            rd.trace_event(
                "intent.courtesy_collapse_override",
                fn="_rule_based_response_generation_impl",
                intent=courtesy_collapse_intent,
                extracted_slots=preliminary_slots,
            )
    utterance = user_utterance or ""
    extracted_slots = dict(preliminary_slots)
    previous_pending_slots = list(
        preliminary_meta["previous_pending_slots"])
    pending_missing_slots = list(
        preliminary_meta["pending_missing_slots"])
    pending_fills = dict(preliminary_meta["pending_fills"])
    room_type_question = bool(preliminary_meta["room_type_question"])
    room_type_unknown = bool(preliminary_meta["room_type_unknown"])
    room_options_requested = bool(
        preliminary_meta["room_options_requested"])
    date_assignment = preliminary_meta["date_assignment"]
    rd.trace_event(
        "slots.extraction",
        fn="_rule_based_response_generation_impl.regex_slots",
        extracted_slots=extracted_slots,
        matches=preliminary_meta["matches"],
        date_assignment=date_assignment,
        room_type_question=room_type_question,
        room_type_unknown=room_type_unknown,
        room_options_requested=room_options_requested,
    )
    if pending_fills:
        rd.trace_event(
            "slots.pending_fill",
            fn="_rule_based_response_generation_impl.pending_slots",
            applied=pending_fills,
            previous_pending_slots=previous_pending_slots,
            pending_missing_slots=pending_missing_slots,
        )

    pending_required = set(previous_pending_slots)
    pending_intent = previous_state.get("pending_intent")
    matched_before_override = (
        matched["intent"] if matched is not None else None)
    filled_pending_slots = sorted(
        pending_required.intersection(extracted_slots))
    pending_slot_answer = bool(pending_intent and filled_pending_slots)
    raw_negated_request = negated_request
    negation_ignored_for_pending_fill = bool(
        pending_slot_answer and negated_request)
    negation_ignored_for_room_question = bool(
        negated_request and room_options_requested
        and (pending_intent == "new_booking" or not pending_intent))
    if negation_ignored_for_pending_fill:
        rd.trace_event(
            "negation.ignored_for_pending_fill",
            fn="_rule_based_response_generation_impl",
            negated_intent=(
                matched["intent"] if matched is not None else None),
            negated_trigger=_matched_trigger,
            filled_pending_slots=filled_pending_slots,
        )
        negated_request = False
    elif negation_ignored_for_room_question:
        rd.trace_event(
            "negation.ignored_for_room_question",
            fn="_rule_based_response_generation_impl",
            negated_intent=(
                matched["intent"] if matched is not None else None),
            negated_trigger=_matched_trigger,
            room_type_unknown=room_type_unknown,
            room_type_question=room_type_question,
        )
        negated_request = False
    elif negated_request:
        rd.trace_event(
            "negation.detected",
            fn="_rule_based_response_generation_impl",
            negated_intent=matched["intent"] if matched is not None else None,
            negated_trigger=_matched_trigger,
            action="skip_negated_request_and_use_clarify_fallback",
        )
        matched = None

    override_applied = False
    pending_question_override = False
    if (not negated_request and pending_intent and pending_slot_answer):
        pending_rule = brain_engine.rules_by_intent.get(pending_intent)
        if pending_rule is not None:
            matched = pending_rule
            override_applied = True
    if (not negated_request and pending_intent == "new_booking"
            and pending_required and room_options_requested):
        pending_rule = brain_engine.rules_by_intent.get(pending_intent)
        if pending_rule is not None and matched is not pending_rule:
            matched = pending_rule
            override_applied = True
            pending_question_override = True
    rd.trace_event(
        "intent.pending_override",
        fn="RuleBasedApproachForResponseGeneration.pending_slot_override",
        previous_pending_intent=pending_intent,
        previous_pending_slots=sorted(pending_required),
        extracted_slots=extracted_slots,
        filled_pending_slots=filled_pending_slots,
        pending_slot_answer=pending_slot_answer,
        pending_question_override=pending_question_override,
        matched_before_override=matched_before_override,
        matched_after_override=(
            matched["intent"] if matched is not None else None),
        override_applied=override_applied,
        skipped_due_to_negation=negated_request,
        raw_negated_request=raw_negated_request,
        negation_ignored_for_pending_fill=(
            negation_ignored_for_pending_fill),
        negation_ignored_for_room_question=(
            negation_ignored_for_room_question),
    )

    slots = brain_engine._merge_slots(previous_state, extracted_slots)
    normalized_slots = dict(previous_state.get("normalized_slots") or {})
    for slot, value in (preliminary_meta.get("normalized_slots") or {}).items():
        if slot in extracted_slots:
            normalized_slots[slot] = value
    if ("check_in_date" in extracted_slots
            and "check_out_date" not in extracted_slots):
        resolved_checkout = resolve_relative_later_date(
            slots.get("check_out_date"),
            normalized_slots.get("check_in_date"))
        if resolved_checkout:
            normalized_slots["check_out_date"] = resolved_checkout
            rd.trace_event(
                "booking.relative_checkout_recomputed",
                fn="_rule_based_response_generation_impl",
                check_in_date=normalized_slots.get("check_in_date"),
                check_out_date=resolved_checkout,
                check_out_raw=slots.get("check_out_date"),
            )
    if stay_nights and "check_out_date" not in extracted_slots:
        stay_check_in_iso = normalized_slots.get("check_in_date")
        inferred_check_out_iso = add_nights_to_iso(
            stay_check_in_iso, stay_nights)
        if inferred_check_out_iso:
            inferred_check_out_display = format_day_month_iso(
                inferred_check_out_iso)
            extracted_slots["check_out_date"] = inferred_check_out_display
            slots["check_out_date"] = inferred_check_out_display
            normalized_slots["check_out_date"] = inferred_check_out_iso
            rd.trace_event(
                "booking.stay_nights_inferred",
                fn="_rule_based_response_generation_impl",
                stay_nights=stay_nights,
                check_in_date=stay_check_in_iso,
                check_out_date=inferred_check_out_iso,
                check_out_display=inferred_check_out_display,
            )
    pending_fallback_applied = False
    if (matched is None and previous_state.get("pending_intent")
            and not negated_request):
        matched = next(
            (entry for entry in brain_engine.rules
             if entry["intent"] == previous_state["pending_intent"]),
            None,
        )
        pending_fallback_applied = matched is not None
    if (matched is None and not negated_request
            and room_options_requested and not pending_intent):
        matched = brain_engine.rules_by_intent.get("room_information")
    llm_intent_hint_applied = False
    llm_intent_hint = preliminary_meta.get("llm_intent_hint")
    if (matched is None and not negated_request
            and not pending_fallback_applied and llm_intent_hint):
        hint_rule = brain_engine.rules_by_intent.get(llm_intent_hint)
        if hint_rule is not None:
            matched = hint_rule
            llm_intent_hint_applied = True
            rd.trace_event(
                "intent.llm_hint_fallback",
                fn="_rule_based_response_generation_impl",
                intent_hint=llm_intent_hint,
                extracted_slots=extracted_slots,
                confidence=preliminary_meta.get("llm_confidence"),
            )
    booking_context_restored = False
    booking_context_inferred = False
    booking_slot_names = set(BOOKING_SLOT_NAMES)
    current_booking_slots = booking_slot_names.intersection(extracted_slots)
    previous_booking_slots = booking_slot_names.intersection(
        previous_state.get("slots") or {})
    pending_booking_state = bool(
        pending_intent == "new_booking"
        or (pending_fallback_applied
            and previous_state.get("pending_intent") == "new_booking"))
    if (matched is None and not negated_request
            and not pending_fallback_applied
            and previous_booking_slots
            and current_booking_slots):
        matched = brain_engine.rules_by_intent.get("new_booking")
        if matched is not None:
            booking_context_restored = True
            rd.trace_event(
                "intent.booking_context_restored",
                fn="_rule_based_response_generation_impl",
                extracted_slots=extracted_slots,
                previous_slots=previous_state.get("slots") or {},
            )
    if (not negated_request and matched is not None
            and matched["intent"] in {
                "check_in", "check_out", "room_information",
                "room_availability",
            }
            and current_booking_slots
            and (pending_booking_state
                 or len(current_booking_slots) >= 2
                 or room_options_requested)):
        inferred_rule = brain_engine.rules_by_intent.get("new_booking")
        if inferred_rule is not None:
            matched_before_inference = matched["intent"]
            matched = inferred_rule
            booking_context_inferred = True
            rd.trace_event(
                "intent.booking_context_inferred",
                fn="_rule_based_response_generation_impl",
                matched_before_inference=matched_before_inference,
                extracted_slots=extracted_slots,
                previous_slots=previous_state.get("slots") or {},
                room_options_requested=room_options_requested,
            )
    if (matched is None and not negated_request
            and not pending_fallback_applied
            and (pending_booking_state
                 or (len(current_booking_slots) >= 2)
                 or (previous_booking_slots and current_booking_slots))):
        inferred_rule = brain_engine.rules_by_intent.get("new_booking")
        if inferred_rule is not None:
            matched = inferred_rule
            booking_context_inferred = True
            rd.trace_event(
                "intent.booking_context_inferred",
                fn="_rule_based_response_generation_impl",
                matched_before_inference=None,
                extracted_slots=extracted_slots,
                previous_slots=previous_state.get("slots") or {},
                room_options_requested=room_options_requested,
            )
    pending_followup_preserved = False
    preserved_pending_slots = []
    informational_followup_intents = {
        "room_information", "amenities", "pricing",
        "location_and_transport", "hotel_directions",
        "wifi_information", "parking_information",
        "check_in", "check_out", "check_in_information",
        "check_out_information", "accessibility_or_special_request",
        "thanks", "airport_transfer",
    }
    if (not negated_request and not override_applied
            and not pending_fallback_applied
            and not booking_context_inferred
            and previous_state.get("pending_intent")
            and pending_missing_slots
            and matched is not None
            and matched["intent"] != previous_state.get("pending_intent")
            and matched["intent"] in informational_followup_intents):
        pending_rule = brain_engine.rules_by_intent.get(
            previous_state.get("pending_intent"))
        if pending_rule is not None:
            preserved_pending_slots = [
                slot for slot in pending_rule["required_slots"]
                if not slots.get(slot)
            ]
            if preserved_pending_slots:
                pending_followup_preserved = True
                rd.trace_event(
                    "intent.pending_followup_preserved",
                    fn="_rule_based_response_generation_impl",
                    pending_intent=previous_state.get("pending_intent"),
                    followup_intent=matched["intent"],
                    preserved_pending_slots=preserved_pending_slots,
                )
    used_clarify_fallback = False
    if matched is None:
        used_clarify_fallback = True
        matched = {
            "intent": "clarify_request",
            "category": "fallback",
            "responses": HOTEL_FALLBACK_RESPONSES,
            "required_slots": [],
            "next_action": "clarify_request",
            "requires_backend": False,
            "requires_human": False,
        }
    if used_clarify_fallback:
        extracted_slots = {}
        slots = brain_engine._merge_slots(previous_state, {})
        normalized_slots = dict(previous_state.get("normalized_slots") or {})
        pending_fills = {}
        rd.trace_event(
            "slots.fallback_discarded",
            fn="_rule_based_response_generation_impl",
            reason="clarify_fallback_does_not_fill_booking_slots",
        )
    if (matched["intent"] == "modify_reservation"
            and not used_clarify_fallback):
        modification_slots = [
            slot for slot in tuple(BOOKING_SLOT_NAMES) + ("room_count",)
            if slot in extracted_slots
        ]
        requested_change = utterance.strip(" .,;:!?")
        if (modification_slots and requested_change
                and not extracted_slots.get("requested_change")):
            extracted_slots["requested_change"] = requested_change
        for slot in modification_slots:
            extracted_slots.pop(slot, None)
        slots = brain_engine._merge_slots(previous_state, extracted_slots)
        normalized_slots = dict(previous_state.get("normalized_slots") or {})
        for slot, value in (
                preliminary_meta.get("normalized_slots") or {}).items():
            if slot in extracted_slots:
                normalized_slots[slot] = value
        rd.trace_event(
            "booking.modification_detached",
            fn="_rule_based_response_generation_impl",
            detached_slots=modification_slots,
            requested_change=extracted_slots.get("requested_change"),
            preserved_slots=previous_state.get("slots") or {},
        )
    rd.trace_event(
        "intent.resolution",
        fn="_rule_based_response_generation_impl",
        matched_intent=matched["intent"],
        matched_category=matched["category"],
        pending_fallback_applied=pending_fallback_applied,
        booking_context_restored=booking_context_restored,
        booking_context_inferred=booking_context_inferred,
        llm_intent_hint_applied=llm_intent_hint_applied,
        llm_intent_hint=llm_intent_hint,
        pending_followup_preserved=pending_followup_preserved,
        preserved_pending_slots=preserved_pending_slots,
        used_clarify_fallback=used_clarify_fallback,
        pending_slot_answer=pending_slot_answer,
        pending_fills=pending_fills,
        room_options_requested=room_options_requested,
        negated_request=negated_request,
        previous_slots=previous_state.get("slots") or {},
        merged_slots=slots,
    )

    if matched["intent"] in (
            "housekeeping_or_maintenance", "housekeeping_request",
            "maintenance_request", "complaint", "billing_or_refund",
            "lost_and_found"):
        if not slots.get("issue"):
            extracted_slots.setdefault("issue", utterance.strip())
            slots.setdefault("issue", utterance.strip())

    matched_missing_slots = [
        slot for slot in matched["required_slots"] if not slots.get(slot)
    ]
    missing_slots = (
        list(preserved_pending_slots)
        if pending_followup_preserved else list(matched_missing_slots))
    response_options = matched["responses"].get(
        language, matched["responses"]["en"])
    response_language = (
        language if language in matched["responses"] else "en")
    turn_number = int(
        previous_state.get("turn_number", len(conversation_history)))
    option_index = turn_number % len(response_options)
    response_text = response_options[option_index]

    hotel_name = str(hotel_context.get("hotel_name", "the hotel"))
    response_text = response_text.format(hotel_name=hotel_name)
    base_response_text = response_text
    completion_ack_applied = False
    booking_confirmation_applied = False
    booking_duplicate_applied = False
    booking_incomplete_applied = False
    room_options_applied = False
    followup_reminder_applied = False
    should_hangup = bool(matched.get("should_hangup", False))
    next_action = matched["next_action"]
    response_segments = None
    if (not missing_slots and matched["intent"] == "new_booking"
            and matched["required_slots"]
            and not used_clarify_fallback
            and not pending_followup_preserved):
        duplicate_booking = bool(
            (previous_state.get("slots") or {}).get("booking_status")
            == "confirmed"
            and not booking_correction_detected
            and _booking_signature(previous_state.get("slots"))
            == _booking_signature(slots))
        if duplicate_booking:
            booking_duplicate_applied = True
            response_language = (
                language if language in HOTEL_COMPLETION_RESPONSES else "en")
            response_text = duplicate_booking_response(response_language)
            response_segments = [response_text]
            should_hangup = False
            next_action = "review_existing_booking"
            rd.trace_event(
                "booking.duplicate_detected",
                fn="_rule_based_response_generation_impl",
                booking_signature=_booking_signature(slots),
                response_text=response_text,
            )
        else:
            room_number = str(
                slots.get("room_number") or DEFAULT_BOOKING_ROOM_NUMBER)
            slots["room_number"] = room_number
            slots["booking_status"] = "confirmed"
            booking_confirmation_applied = True
            response_language = (
                language if language in HOTEL_COMPLETION_RESPONSES else "en")
            response_segments = booking_confirmation_segments(
                slots, language=response_language,
                hotel_name=hotel_name, room_number=room_number)
            response_text = " ".join(response_segments)
            should_hangup = True
            next_action = "confirm_booking_and_close"
    elif (matched["intent"] == "new_booking" and missing_slots
          and not used_clarify_fallback
          and not pending_followup_preserved):
        booking_incomplete_applied = True
        room_options_applied = bool(
            room_type_question or room_type_unknown
            or "room_type" in missing_slots)
        response_segments = compose_booking_incomplete_response_segments(
            slots, missing_slots, language=language,
            base_text=response_text,
            room_options_requested=bool(
                room_type_question or room_type_unknown),
            room_unknown=room_type_unknown)
        response_text = " ".join(response_segments)
        response_language = (
            language if language in {"en", "hi", "hinglish"} else "en")
    elif pending_followup_preserved:
        if (matched["intent"] == "room_information"
                and room_options_requested):
            response_text = room_options_response(language)
            room_options_applied = True
        response_segments = [response_text]
        reminder_segments = []
        if previous_state.get("pending_intent") == "new_booking":
            reminder_segments = compose_booking_incomplete_response_segments(
                slots, preserved_pending_slots, language=language,
                base_text="",
                room_options_requested=bool(
                    room_type_question or room_type_unknown),
                room_unknown=room_type_unknown)
            reminder = " ".join(reminder_segments)
            if ("room_type" in preserved_pending_slots
                    or room_options_requested):
                room_options_applied = True
        else:
            reminder = format_missing_slots(
                preserved_pending_slots, language=language).strip()
            if reminder and language == "en":
                reminder = (
                    "When you're ready, " + reminder[0].lower()
                    + reminder[1:])
            if reminder:
                reminder_segments = [reminder]
        if reminder:
            response_text = (response_text + " " + reminder).strip()
            response_segments.extend(reminder_segments)
            followup_reminder_applied = True
    elif (matched["intent"] == "room_information"
          and room_options_requested and not used_clarify_fallback):
        response_text = room_options_response(language)
        response_language = (
            language if language in {"en", "hi", "hinglish"} else "en")
        room_options_applied = True
    elif (not missing_slots and matched["required_slots"]
            and matched["requires_backend"]
            and not used_clarify_fallback):
        completion_ack_applied = True
        response_language = (
            language if language in HOTEL_COMPLETION_RESPONSES else "en")
        response_options = HOTEL_COMPLETION_RESPONSES[response_language]
        option_index = 0
        response_text = response_options[0]
    slot_labels = HOTEL_SLOT_LABELS
    missing_slots_suffix = ""
    if (missing_slots and not booking_incomplete_applied
            and not pending_followup_preserved):
        base_text_before_suffix = response_text
        labels = slot_labels[language]
        missing_text = ", ".join(
            labels.get(slot, slot) for slot in missing_slots)
        if language == "hi":
            missing_slots_suffix = (
                f" कृपया यह जानकारी बताइए: {missing_text}।")
        elif language == "hinglish":
            missing_slots_suffix = (
                f" Please yeh details batayein: {missing_text}.")
        else:
            missing_slots_suffix = f" Please share: {missing_text}."
        response_text += missing_slots_suffix
        suffix_segment = missing_slots_suffix.strip()
        if response_segments is None:
            response_segments = (
                [base_text_before_suffix, suffix_segment]
                if suffix_segment else [base_text_before_suffix])
        elif suffix_segment:
            response_segments.append(suffix_segment)
    if response_segments is None:
        response_segments = [response_text] if response_text else []
    rd.trace_event(
        "response.selection",
        fn="_rule_based_response_generation_impl",
        intent=matched["intent"],
        turn_number=turn_number,
        requested_language=language,
        response_language=response_language,
        response_option_count=len(response_options),
        response_option_index=option_index,
        base_response_text=base_response_text,
        completion_ack_applied=completion_ack_applied,
        booking_confirmation_applied=booking_confirmation_applied,
        booking_duplicate_applied=booking_duplicate_applied,
        booking_incomplete_applied=booking_incomplete_applied,
        pending_followup_preserved=pending_followup_preserved,
        followup_reminder_applied=followup_reminder_applied,
        room_options_applied=room_options_applied,
        missing_slots=missing_slots,
        missing_slots_suffix=missing_slots_suffix,
        final_response_text=response_text,
        required_slots=list(matched["required_slots"]),
        known_slots=slots,
    )

    state_current_intent = (
        previous_state.get("pending_intent")
        if pending_followup_preserved else matched["intent"])
    state_pending_intent = (
        previous_state.get("pending_intent")
        if pending_followup_preserved
        else (matched["intent"] if missing_slots else None))
    room_options_offered = bool(
        room_options_applied
        or (previous_state.get("room_options_offered")
            and state_pending_intent == "new_booking"
            and "room_type" in missing_slots))
    if booking_confirmation_applied:
        room_options_offered = False
    updated_state = dict(previous_state)
    updated_state.update({
        "slots": slots,
        "normalized_slots": normalized_slots,
        "current_intent": state_current_intent,
        "pending_intent": state_pending_intent,
        "pending_slots": list(missing_slots),
        "room_options_offered": room_options_offered,
        "language": language,
        "turn_number": turn_number + 1,
        "history_turns": len(conversation_history),
    })
    rd.trace_event(
        "rule_engine.exit",
        fn="_rule_based_response_generation_impl",
        branch="single_intent",
        intent=matched["intent"],
        sub_intent=matched["category"],
        language=language,
        response_text=response_text,
        extracted_slots=extracted_slots,
        missing_slots=missing_slots,
        booking_confirmation_applied=booking_confirmation_applied,
        should_hangup=should_hangup,
        updated_state=_debug_state_summary(updated_state),
    )
    return {
        "intent": matched["intent"],
        "sub_intent": matched["category"],
        "language": language,
        "response_text": response_text,
        "speech": _speech_metadata(
            response_text, language, speaker=speaker,
            segments=response_segments),
        "extracted_slots": extracted_slots,
        "normalized_slots": normalized_slots,
        "missing_slots": missing_slots,
        "next_action": next_action,
        "updated_state": updated_state,
        "requires_backend": matched["requires_backend"],
        "requires_human": matched["requires_human"],
        "should_hangup": should_hangup,
    }


def _synthesize_pcm(text, language, speaker=None):
    """Synthesize a single phrase to raw int16 PCM (24 kHz mono)."""
    if not speaker or speaker not in SPEAKERS:
        raise ValueError("Choose a valid speaker.")
    gcl, se = _get_latents(speaker=speaker)
    model = tts.synthesizer.tts_model
    chunks = []
    with _lock:
        for wav_chunk in model.inference_stream(
            text,
            language,
            gcl,
            se,
            stream_chunk_size=12,
            enable_text_splitting=True,
        ):
            arr = wav_chunk.detach().float().cpu().numpy()
            if not np.isfinite(arr).all():
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            chunks.append(
                (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16))
    if not chunks:
        return b""
    return np.concatenate(chunks).astype(np.int16).tobytes()


@app.route("/speech/compose", methods=["POST"])
def speech_compose():
    """Return one PCM stream assembled from pre-rendered reply segments.

    Body (JSON or form): {"segments": [text, ...], "language": "en",
    "speaker": "..."}. Cached segments replay from RAM; only a missing
    segment is synthesized live.
    """
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        payload = {}
        for key in ("language", "speaker"):
            if request.form.get(key):
                payload[key] = request.form.get(key)
        raw_segments = request.form.get("segments")
        if raw_segments:
            try:
                payload["segments"] = json.loads(raw_segments)
            except Exception:
                return jsonify({"error": "segments must be valid JSON."}), 400
    segments = payload.get("segments")
    if isinstance(segments, str):
        try:
            segments = json.loads(segments)
        except Exception:
            return jsonify({"error": "segments must be a JSON list."}), 400
    if not isinstance(segments, list) or not segments:
        return jsonify({"error": "segments is required."}), 400
    if len(segments) > 24:
        return jsonify({"error": "too many segments."}), 400
    clean_segments = [str(item).strip() for item in segments]
    clean_segments = [item for item in clean_segments if item]
    if not clean_segments or sum(len(item) for item in clean_segments) > 6000:
        return jsonify({"error": "segments are empty or too long."}), 400

    language = ps.resolve_tts_language(
        payload.get("language") or request.form.get("language") or "en")
    if language not in LANGUAGES:
        return jsonify({"error": f"Unsupported language '{language}'."}), 400
    speaker = (
        payload.get("speaker")
        or request.form.get("speaker")
        or (SPEAKERS[0] if SPEAKERS else None)
    )
    if not speaker or speaker not in SPEAKERS:
        return jsonify({"error": "Choose a valid speaker."}), 400

    voice_id = ps.voice_id_for_speaker(speaker)
    cache = ps.get_runtime_cache()
    cache_enabled = os.environ.get("SPEECH_CACHE_ENABLED", "1") != "0"
    if cache_enabled:
        try:
            cache.ensure_voice(voice_id)
        except Exception as exc:
            print(f"[speech-cache] compose voice load failed: {exc}", flush=True)

    pieces = []
    all_prebuilt = True
    silence = b"\x00\x00" * int(24000 * 0.12)
    for index, segment in enumerate(clean_segments):
        key = ps.speech_cache_key(segment, voice_id, language)
        hit = cache.lookup(key, count_miss=False) if cache_enabled else None
        if hit is not None:
            pcm = hit.pcm
        else:
            all_prebuilt = False
            try:
                pcm = _synthesize_pcm(segment, language, speaker)
            except Exception as exc:
                return jsonify({"error": str(exc)}), 500
        if index:
            pieces.append(silence)
        pieces.append(pcm)
    body = b"".join(pieces)
    return Response(
        body,
        mimetype="audio/pcm",
        headers={
            "X-Accel-Buffering": "no",
            "X-Cache": "PRELOADED" if all_prebuilt else "MIXED",
            "Content-Length": str(len(body)),
        },
    )


@app.route("/speech/<key>.pcm", methods=["GET"])
def speech_cached(key):
    if not re.fullmatch(r"[0-9a-f]{64}", key or ""):
        return jsonify({"error": "invalid speech key."}), 404
    if os.environ.get("SPEECH_CACHE_ENABLED", "1") == "0":
        return jsonify({"error": "pre-rendered speech cache is disabled."}), 404
    resp = ps.get_runtime_cache().lookup(key, count_miss=False)
    if resp is None:
        return jsonify({"error": "speech clip is not loaded for the active voice."}), 404
    return Response(
        resp.pcm,
        mimetype="audio/pcm",
        headers={
            "X-Accel-Buffering": "no",
            "X-Cache": "PRELOADED",
            "Content-Length": str(len(resp.pcm)),
        },
    )


@app.route("/cache/prerendered/stats", methods=["GET"])
def cache_prerendered_stats():
    return jsonify(ps.get_runtime_cache().stats())


@app.route("/stream", methods=["POST"])
def stream():
    """Real-time streaming TTS (Baseten / inference_stream pattern).

    Streams raw 16-bit PCM (24 kHz mono) chunk-by-chunk as XTTS generates it,
    so the browser can start playback almost immediately and keep playing while
    the rest of the sentence is still being synthesized.
    """
    text = (request.form.get("text") or "").strip()
    language = ps.resolve_tts_language(request.form.get("language", "en"))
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
              f"{len(cached)/48000:.2f}s) voice={_voiceid}", flush=True)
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
            headers={"X-Accel-Buffering": "no",
                     "X-Cache": hit_type or "HIT"},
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
    language = ps.resolve_tts_language(request.form.get("language", "en"))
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
from rule_agent_api import rule_agent_bp  # noqa: E402

app.register_blueprint(agent_bp)
app.register_blueprint(rule_agent_bp)


def _warm_rule_intent_models():
    started = time.time()
    try:
        classifier = _get_hotel_intent_classifier()
        semantic_ready = False
        if _SemanticIntentIndex.ENABLED:
            model = _SemanticIntentIndex._get_model()
            if model is not None:
                _SemanticIntentIndex._get_index(HOTEL_ANSWER_POOL)
                semantic_ready = True
        print(
            f"[intent-warmup] classifier={classifier is not None} "
            f"semantic={semantic_ready} elapsed={time.time() - started:.1f}s",
            flush=True,
        )
    except Exception as exc:  # pragma: no cover - warmup must not crash boot
        print(f"[intent-warmup] failed (non-fatal): {exc}", flush=True)


if os.environ.get("RULE_INTENT_PRELOAD", "1") != "0":
    _warm_rule_intent_models()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5002, debug=False, threaded=True)
