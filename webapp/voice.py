# Voice — the TTS module of the voice agent.
# Interface over the webapp engine (MPS/fp16/windowed streamer/TTSCache) that
# already powers webapp/app.py, exposed as a reusable Python API for the
# Orchestrator:
#
#   Voice(language, voice)                  # wraps the loaded XTTS engine
#   .prewarm(phrases)                       # generate+cache greetings/closings up front
#   .lookup(text, language)                 # instant replay from cache (bytes|None)
#   .stream(text, language, chunk_size)     # PCM chunk generator (live synthesis)
#   .speak(text, language, replay_max=True) # convenience: cache-first, else stream
#
# NOTE: this loads webapp/app.py (all patches) — ~35s model load on first
# import, then ~5s warmup. The Flask app stays usable as before; importing it
# without __main__ does not start a server.

import sys, os, re, time, queue, threading
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import app as engine  # loads XTTS on MPS with all patches + warmup

_SAMPLE_RATE = 24000


def normalize(text: str) -> str:
    return engine.normalize_phrase(text)


def cache_key(text: str, voice_id: str, language: str) -> str:
    return engine.audio_cache_key(text, voice_id, language)


def builtin_voice_id(speaker: str) -> str:
    return f"builtin:{speaker}"


class Voice:
    def __init__(self, speaker: str | None = None, speaker_wav: str | None = None):
        self.model = engine.tts.synthesizer.tts_model
        self.speaker = speaker or engine.SPEAKERS[0]
        self.speaker_wav = speaker_wav
        self._voice_id = None  # resolved lazily (clone hash needs file)
        self._latents = None

    # -- conditioning ---------------------------------------------------------
    @property
    def voice_id(self) -> str:
        if self._voice_id is None:
            if self.speaker_wav:
                from app import _voice_id as _vid
                self._voice_id = _vid("clone", None, self.speaker_wav)
            else:
                self._voice_id = builtin_voice_id(self.speaker)
        return self._voice_id

    @property
    def latents(self):
        if self._latents is None:
            if self.speaker_wav:
                self._latents = engine._get_latents(speaker_wav=self.speaker_wav)
            else:
                self._latents = engine._get_latents(speaker=self.speaker)
        return self._latents

    # -- language guard -------------------------------------------------------
    LANGS = set(engine.LANGUAGES)

    def _lang(self, language: str) -> str:
        if language and language in self.LANGS:
            return language
        return "en"

    # -- cache ----------------------------------------------------------------
    def lookup(self, text: str, language: str):
        """Instant replay (int16 np.array) if this exact phrase is cached."""
        pcm, _hit = engine._cached_response_bytes(
            cache_key(text, self.voice_id, self._lang(language)),
            self.voice_id, self._lang(language))
        if pcm is None:
            return None
        return np.frombuffer(pcm, dtype=np.int16)

    def store(self, text: str, language: str, wav: np.ndarray):
        """Push a waveform into both cache layers. Accepts float (-1..1) or int16."""
        if wav is None:
            return
        lang = self._lang(language)
        key = cache_key(text, self.voice_id, lang)
        path = engine._cache_wav_path(key)
        import soundfile as sf
        x = np.asarray(wav).astype(np.float32)
        if x.size and np.max(np.abs(x)) > 2.0:  # int16-scale -> normalized
            x = x / 32767.0
        try:
            sf.write(path, x, _SAMPLE_RATE)
        except Exception:
            pass
        pcm = np.asarray(wav, dtype=np.int16)
        engine._audio_cache.set(key, engine.CachedTTSResponse(
            pcm.tobytes(), _SAMPLE_RATE, len(pcm) / _SAMPLE_RATE,
            self.voice_id, lang))

    # -- live synthesis -------------------------------------------------------
    def stream(self, text: str, language: str, chunk_size: int = 12,
               enable_split: bool = False, **gen_kwargs):
        """Generate PCM chunks (np.int16 arrays, 24kHz) for `text`.

        Acquires the engine lock for the duration (engine is not re-entrant).
        `enable_split=False` expects a single clause/sentence (Orchestrator
        splits into clauses itself so first-audio latency is minimal).
        Extra gen_kwargs (temperature, repetition_penalty, top_p, top_k, speed)
        are forwarded to the engine's streaming sampler.
        """
        gcl, se = self.latents
        lang = self._lang(language)
        with engine._lock:
            for wav_chunk in self.model.inference_stream(
                text, lang, gcl, se,
                stream_chunk_size=chunk_size,
                enable_text_splitting=enable_split,
                **gen_kwargs,
            ):
                arr = wav_chunk.detach().float().cpu().numpy()
                if not np.isfinite(arr).all():
                    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                yield (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)

    def speak(self, text: str, language: str, chunk_first: int = 4,
              chunk_rest: int = 12, split_re: str = r"[.!?।]"):
        """Cache-first playback-ready stream over a full reply.

        Splits into clauses for fast first audio (chunk_first small), rest in
        larger chunks. Yields int16 chunks. Stores the full reply in cache.
        """
        t0 = time.perf_counter()
        cached = self.lookup(text, language)
        if cached is not None:
            for i in range(0, len(cached), 8192):
                yield cached[i:i + 8192]
            return

        parts = [p.strip() for p in re.split(split_re, text) if p.strip()]
        if not parts:
            return
        first_ttfb = None
        collected = []
        for i, clause in enumerate(parts):
            cs = chunk_first if i == 0 else chunk_rest
            for pcm in self.stream(clause, language, chunk_size=cs):
                if first_ttfb is None:
                    first_ttfb = time.perf_counter() - t0
                    print(f"[voice] live TTFB {first_ttfb*1000:.0f}ms "
                          f"(chunk={cs})", flush=True)
                collected.append(pcm)
                yield pcm
        if collected:
            self.store(text, language, np.concatenate(collected))

    # -- warmup ----------------------------------------------------------------
    def prewarm(self, pairs):
        """[(phrase, language), ...] -> generate + cache (blocking, at boot)."""
        t0 = time.perf_counter()
        done = 0
        for phrase, lang in pairs:
            if self.lookup(phrase, lang) is not None:
                continue
            # XTTS occasionally takes a bad sample and rambles into extra
            # gibberish seconds (the "foreign sentence" right before the
            # Hindi reply). Expected duration from character count; keep
            # re-sampling while the output is wildly too long.
            expect = 0.9 + 0.09 * len(phrase)
            lo, hi = 0.5 * expect, 1.35 * expect
            best = None
            for _ in range(3):
                wav = []
                for pcm in self.stream(phrase, lang, chunk_size=12):
                    wav.append(pcm)
                cand = np.concatenate(wav) if wav else None
                if cand is None:
                    continue
                dur = len(cand) / _SAMPLE_RATE
                if lo <= dur <= hi:
                    best = cand
                    break
                if best is None or abs(dur - expect) < abs(len(best) / _SAMPLE_RATE - expect):
                    best = cand
            if best is not None:
                self.store(phrase, lang, best)
                done += 1
        print(f"[voice] prewarmed {done} phrases in {time.perf_counter()-t0:.1f}s",
              flush=True)
