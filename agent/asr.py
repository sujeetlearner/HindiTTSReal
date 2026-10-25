# ASR module — VAD (Silero) + faster-whisper + microphone capture.
#
#   Mic(16000)                      # sounddevice input -> queue of int16 blocks
#   VAD(threshold)                  # speech on/off state machine over 512-frame
#   ASR().transcribe(pcm, language) # text for a captured utterance (given lang)
#   ASR().transcribe_auto(pcm, fb)  # text + DETECTED language (whisper pass)
#
# Notes:
#  * Model defaults to "small" (env AGENT_ASR_MODEL) — "base" mis-detects
#    language and hallucinates on Hindi; voices doom both.
#  * Language detection: a dedicated whisper pass returns the language it heard
#    (Hindi speech is often initially guessed 'ur' — alias-mapped to 'hi').
#  * Whisper hallucination filter: subtitle-style junk / ultra-short text that
#    leaks on noise frames is dropped, so junk never reaches the Brain and
#    never poisons the caches.

import os
import queue
import re

import numpy as np

_SAMPLE_RATE = 16000
SAMPLE_RATE = 16000

# script-sharing / commonly-mis-detected pairs -> what XTTS + our pipeline use
_LANG_ALIAS = {"ur": "hi"}  # whisper often hears Urdu for Hindi audio
# ONLY Hindi and English are supported (India deployment): anything else
# out of auto-detect means whisper is confused -> re-run with the session
# language forced; if that also fails, the turn counts as "didn't hear"
_WHICH_OK = {"hi", "en"}
# Devanagari initial prompt biases whisper's tokenizer toward Hindi
_HINDI_INIT_PROMPT = ("नमस्ते, आपकी बात सुन रहा हूँ, कैसे मदद कर सकता हूँ। "
                      "डीलक्स रूम, फैमिली सूट, एक्ज़ीक्यूटिव सूट, बुकिंग, "
                      "चेक-इन, दो रात, कितने रुपये?")
_EN_INIT_PROMPT = ("Hello, this is a hotel booking call. Check-in, check-out, "
                   "booking, confirmation, deluxe room, family suite, "
                   "executive suite.")

_TRIM_PAD_S = 0.3       # keep this much after the last voiced frame
_SEG_LATE_S = 0.4       # segment starting later than speech_end+this = silence junk
# \w matches Devanagari letters but NOT the combining matras (मात्रा, U+093E+),
# which split every word ('नाम' -> 'न','म') and gutted the echo-length gate for
# Hindi — include the whole Devanagari block so tokens are real words.
_WORD_RE = re.compile(r"[\w\u0900-\u097F]+", re.UNICODE)
# Function words that show up in prompt-echo debris. Domain words (booking,
# room, raat, ...) are deliberately absent — an utterance built only from
# domain words is real speech, not an echo.
_ECHO_FILLER = frozenset({
    "of", "are", "is", "was", "were", "the", "a", "an", "this", "that",
    "these", "those", "to", "and", "or", "in", "on", "at", "for", "with",
    "from", "by", "be", "it", "its", "then", "there", "here",
    "name", "names", "naam",
    "नाम", "है", "हैं", "और", "यह", "वह", "के", "का", "की", "से", "में", "को",
})


def _log(msg: str) -> None:
    if os.environ.get("AGENT_ASR_LOG", "1") == "1":
        print(msg, flush=True)


def _prompt_for(lang: str, name_vocab=None) -> str:
    """initial_prompt = domain vocabulary + optional session name hints.

    Whisper's initial_prompt is a tokenizer bias, not a guarantee — it nudges
    rare proper nouns toward their usual spelling but never overwrites what
    was actually heard. Hints come from the session (profile-known names and
    names already captured this call); nothing is ever fuzzy-matched or
    auto-substituted downstream."""
    base = _HINDI_INIT_PROMPT if (lang or "hi") == "hi" else _EN_INIT_PROMPT
    names = _names(name_vocab)
    if names:
        base += (" नाम: " if (lang or "hi") == "hi" else " Names: ")
        base += ", ".join(names)
    return base


def _names(name_vocab, limit: int = 6) -> list[str]:
    return [str(n).strip() for n in (name_vocab or []) if str(n).strip()][:limit]


def _names_prompt(name_vocab) -> str | None:
    """Proper-noun hints only — safe to attach to the language-detection pass
    without pulling Hindi domain text into an English utterance's decode."""
    names = _names(name_vocab)
    return ("Names: " + ", ".join(names)) if names else None


def speech_end(pcm: np.ndarray, win: int = 160) -> float:
    """Seconds of the last energy-bearing 10ms frame.

    Robust threshold: max(10% of p95 frame RMS, 60/32768 floor) — tolerates
    quiet speech tails while still ignoring dither noise."""
    x = np.abs(np.asarray(pcm, dtype=np.float32))
    n = max(1, len(x) // win)
    fr = x[: n * win].reshape(n, win).mean(1)
    thr = max(float(np.percentile(fr, 95)) * 0.10, 60.0)
    idx = np.where(fr > thr)[0]
    if not len(idx):
        return 0.0
    return (int(idx[-1]) * win + win) / SAMPLE_RATE


def _trim_tail(pcm: np.ndarray, pad_s: float = _TRIM_PAD_S):
    """Strip trailing silence past speech_end+pad.

    Whisper pads every decode toward 30s; the silent tail after the caller
    stops talking is a blank canvas where it writes initial_prompt-echo
    hallucinations ('Names of Names are ...'). Trim before decode; returns
    (trimmed_pcm, speech_end_s, original_dur_s)."""
    t_end = speech_end(pcm)
    if t_end <= 0:
        return pcm, 0.0, len(pcm) / SAMPLE_RATE
    cut = int(min(len(pcm), (t_end + pad_s) * SAMPLE_RATE))
    cut = max(cut, int(0.3 * SAMPLE_RATE))  # never below the min audio length
    if cut >= len(pcm):
        return pcm, t_end, len(pcm) / SAMPLE_RATE
    return pcm[:cut], t_end, len(pcm) / SAMPLE_RATE

_HALLUCINATIONS = (
    "thank you for watching", "thanks for watching", "subscribe",
    "welcome back to", "amara.org", "subtitles by", "transcriber",
    "audience", "mike distort",  # frequent whisper-default English junk
    "!त", "! आ", "!ह", "मोज़िला फायरफॉक्स", "मैं सस्ता",  # Hindi junk patterns
)
_JUNK_RE = re.compile(r"(.)\1{4,}")     # aaaaaa / दददददददद
_JUNK_LOOP2 = re.compile(r"(..)\1{4,}")  # abababab / च्च्च्च्च्च (2-char unit)


def _junk(text: str) -> bool:
    t = text.strip()
    if len(t) < 2:
        return True
    if not any(ch.isalnum() for ch in t):  # pure symbols: '। । ।', 'ॐ ॐ', 'ʕ ʔ'
        return True
    tl = t.lower()
    if any(h in tl for h in _HALLUCINATIONS):
        return True
    return bool(_JUNK_RE.search(t) or _JUNK_LOOP2.search(t))


class Mic:
    """Microphone capture (16kHz mono int16). Only pushes frames when unmuted."""

    def __init__(self, sr: int = SAMPLE_RATE, blocksize: int = 512):
        self.sr = sr
        self.blocksize = blocksize
        self.q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=200)
        self.muted = False
        self._stream = None
        self._started = False

    def _callback(self, indata, frames, t, status):
        if status:
            pass  # overflow etc; drop silently
        if self.muted:
            return
        try:
            self.q.put_nowait(indata[:, 0].copy())
        except queue.Full:
            pass  # drop if consumer is behind (keeps latency bounded)

    def start(self):
        import sounddevice as sd
        self._stream = sd.InputStream(
            samplerate=self.sr, channels=1, dtype="int16",
            blocksize=self.blocksize, callback=self._callback)
        self._stream.start()
        self._started = True

    def read(self):
        return self.q.get()

    def stop(self):
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
            self._started = False


class VAD:
    """Silero VAD state machine on 512-sample frames @16k.

    state: speech True after 2 consecutive voiced frames; goes False after
    `hangover_s` of silence (default 0.25s) -> endpoint event.
    """

    def __init__(self, threshold: float = 0.5, hangover_s: float = 0.25):
        from silero_vad import load_silero_vad
        self.model = load_silero_vad()
        self.threshold = threshold
        self.hangover_frames = max(1, int(hangover_s * SAMPLE_RATE / 512))
        self.views = 0          # consecutive voiced frames
        self.quiet = 0          # consecutive unvoiced frames during speech
        self.speech = False

    def update(self, frame: np.ndarray) -> str | None:
        """Feed one 512-frame; returns 'START' | 'END' | None."""
        import torch
        with torch.no_grad():
            prob = float(self.model(torch.from_numpy(
                frame.astype(np.float32) / 32768.0), SAMPLE_RATE).item())
        voiced = prob >= self.threshold
        ev = None
        if not self.speech:
            if voiced:
                self.views += 1
                self.quiet = 0
                if self.views >= 2:
                    self.speech = True
                    ev = "START"
            else:
                self.views = 0
        else:
            if voiced:
                self.quiet = 0
            else:
                self.quiet += 1
                if self.quiet >= self.hangover_frames:
                    self.speech = False
                    self.views = 0
                    self.quiet = 0
                    ev = "END"
        return ev


class ASR:
    """faster-whisper on CPU (int8) — transcribe with given or detected language."""

    def __init__(self, model_size: str | None = None):
        from faster_whisper import WhisperModel
        size = model_size or os.environ.get("AGENT_ASR_MODEL", "small")
        self.size = size
        self.model = WhisperModel(size, device="cpu", compute_type="int8")

    # -- internals -----------------------------------------------------------
    @staticmethod
    def _audio(pcm: np.ndarray) -> np.ndarray | None:
        if pcm is None or len(pcm) < SAMPLE_RATE * 3 // 10:  # <0.3s — ignore
            return None
        return pcm.astype(np.float32) / 32768.0

    def _run(self, audio: np.ndarray, language: str | None,
             initial_prompt: str | None = None, name_vocab: list | None = None,
             speech_end_s: float | None = None):
        """core transcribe call with the fallback ladder active."""
        segs, info = self.model.transcribe(
            audio, language=language, beam_size=1, best_of=1,
            condition_on_previous_text=False, vad_filter=False,
            temperature=[0.0, 0.4],  # ladder; more passes = slow junk retries
            no_speech_threshold=0.6,
            log_prob_threshold=-1.0,
            compression_ratio_threshold=2.2,
            initial_prompt=initial_prompt)
        raw, text, dropped = self._reconcile(
            segs, initial_prompt, name_vocab, speech_end_s)
        det = getattr(info, "language", language or "") or ""
        # raw whisper output, before collapse/degenerate filters — the record
        # that shows whether a name was lost in STT or later (may hold PII;
        # truncated, and only as verbose as AGENT_ASR_LOG allows)
        extra = ""
        for kind, seg_t in dropped:
            extra += f" dropped[{kind}]={seg_t[:32]!r}"
        _log(f"[asr] run lang_in={language} det={det!r} raw={raw[:64]!r}"
             f" final={text[:64]!r}{extra}")
        return text, det

    @classmethod
    def _reconcile(cls, segs, prompt: str | None, name_vocab: list | None,
                   speech_end_s: float | None = None):
        """Validate whisper's sequential segments before they are joined.

        Segments are time slices, not competing hypotheses — they are joined
        chronologically, but each one is judged first: a slice that starts
        past the caller's speech end, or that carries junk/prompt-echo text,
        is dropped instead of blindly appended. Returns (raw, joined, dropped)
        where raw is the unfiltered join — the diagnostic record."""
        raw_parts, kept, dropped = [], [], []
        for s in segs:
            t = " ".join((getattr(s, "text", "") or "").split())
            if not t:
                continue
            raw_parts.append(t)
            start = float(getattr(s, "start", 0.0) or 0.0)
            if speech_end_s is not None and start > speech_end_s + _SEG_LATE_S:
                dropped.append(("past-speech", t))
                continue
            if _junk(t) or cls._prompt_echo(t, prompt, name_vocab):
                dropped.append(("junk/echo", t))
                continue
            kept.append(t)
        raw = " ".join(raw_parts)
        text = cls._collapse(" ".join(kept))
        return raw, text, dropped

    # -- helpers ---------------------------------------------------------------
    @staticmethod
    def _has_speech(pcm: np.ndarray) -> bool:
        """Crest-factor gate: speech alternates near-silence with loud voiced
        frames (p99 >> p50 RMS); steady noise/silence pass ~1.0."""
        if len(pcm) < SAMPLE_RATE * 3 // 10:  # <0.3s — short replies are legit
            return False
        x = np.abs(pcm.astype(np.float32))
        n_fr = max(1, len(x) // 800)
        fr = x[: n_fr * 800].reshape(n_fr, 800).mean(1)  # 50 ms RMS frames
        p99, p50 = np.percentile(fr, 99), max(np.percentile(fr, 50), 1e-6)
        return p99 > 200 and (p99 / p50) > 1.8

    @classmethod
    def _collapse(cls, text: str) -> str:
        out, prev = [], "\0"
        for w in text.split():
            if w != prev:
                out.append(w)
            prev = w
        return " ".join(out)

    @classmethod
    def _prompt_echo(cls, text: str, prompt: str | None = None,
                     name_vocab: list | None = None) -> bool:
        """The initial_prompt can be 'heard' in silence as literal text.

        Name-aware: tokens that belong to the session name hints are removed
        from BOTH sides first. A transcript that consists only of hinted
        names ('Sujeet Vishwakarma') is the caller naming themselves — real
        speech backed by the energy gate — never an echo. Echo debris around
        the name ('Names of Names are ...') has no name content left and
        falls to the filler/containment rules below."""
        names = {t for n in _names(name_vocab) for t in _WORD_RE.findall(n.lower())}
        tw = [t for t in _WORD_RE.findall(text) if t.lower() not in names]
        if not tw:  # only hinted-name tokens — real naming, keep it
            return False
        norm = " ".join(tw)
        if len(norm) - norm.count(" ") < 8:  # too short to be a prompt copy
            return False
        base = prompt if prompt is not None else _HINDI_INIT_PROMPT
        pw_toks = [t for t in _WORD_RE.findall(base) if t.lower() not in names]
        if not pw_toks:
            return False
        pr = " ".join(pw_toks)
        if norm in pr or pr in norm:  # verbatim prompt copy (case-sensitive:
            return True               # echoes reproduce the prompt exactly)
        tw_l = [t.lower() for t in tw]
        if any(t in _ECHO_FILLER for t in tw_l):
            # connective evidence: the leftover reads like prompt prose
            core = [t for t in tw_l if t not in _ECHO_FILLER]
            if not core:
                return True  # filler debris only ('Names are', 'नाम है')
            if len(core) >= 2 and set(core) <= {t.lower() for t in pw_toks}:
                return True
            if len(core) == 1 and len(core[0]) >= 10 and \
                    core[0] in {t.lower() for t in pw_toks}:
                return True
        return False

    @classmethod
    def _degenerate(cls, text: str, prompt: str | None = None,
                    name_vocab: list | None = None) -> bool:
        if cls._prompt_echo(text, prompt, name_vocab):
            return True
        words = text.split()
        if not words:
            return True
        uniq = len(set(words))
        if len(words) >= 3 and uniq == 1:
            return True
        if len(words) >= 6 and uniq <= len(words) // 3:
            return True
        return _junk(text)

    @staticmethod
    def _canon(lang: str, fallback: str) -> str:
        lang = (lang or "").split("-")[0]
        lang = _LANG_ALIAS.get(lang, lang)
        if not lang:
            lang = fallback
        return lang

    def _prep(self, pcm: np.ndarray):
        """Energy gate + trailing-silence trim -> (audio, speech_end_s).

        speech_end_s is measured on the ORIGINAL buffer so segment timestamps
        can still be validated against where the caller actually stopped."""
        if pcm is None or len(pcm) < SAMPLE_RATE * 3 // 10:  # <0.3s
            return None, 0.0
        if not self._has_speech(pcm):
            return None, 0.0
        pcm_t, t_end, dur = _trim_tail(pcm)
        if len(pcm_t) < len(pcm):
            _log(f"[asr] trim {dur:.2f}s -> {len(pcm_t) / SAMPLE_RATE:.2f}s "
                 f"(speech_end={t_end:.2f}s)")
        return pcm_t.astype(np.float32) / 32768.0, t_end

    # -- public API ------------------------------------------------------------
    def transcribe(self, pcm: np.ndarray, language: str,
                   name_vocab: list | None = None) -> str:
        """pcm: int16 mono 16kHz, hint language -> text."""
        audio, t_end = self._prep(pcm)
        if audio is None:
            return ""
        prompt = _prompt_for(language, name_vocab)
        text, _ = self._run(audio, language, initial_prompt=prompt,
                            name_vocab=name_vocab, speech_end_s=t_end)
        text = self._collapse(text)
        return "" if self._degenerate(text, prompt, name_vocab) else text

    def transcribe_auto(self, pcm: np.ndarray, fallback_lang: str = "hi",
                        name_vocab: list | None = None):
        """Auto language detection pass.

        Whisper misdetects short/noisy Hindi clips as Russian/French/Urdu and
        loops or echoes its initial_prompt on silence, so every pass is
        energy-gated, trimmed of the silent echo canvas, and judged against
        the prompt it actually ran with. Returns (text, lang); text is ''
        when nothing was heard.
        """
        audio, t_end = self._prep(pcm)
        if audio is None:
            return "", fallback_lang
        # forced-retry prompt carries the session's name hints so a repeated
        # name stays biased toward its already-captured spelling
        fb_prompt = _prompt_for(fallback_lang, name_vocab)
        # detection pass gets proper-noun hints only; full domain prompt is
        # applied on forced-language retries below
        det_prompt = _names_prompt(name_vocab)
        text, lang = self._run(audio, None, initial_prompt=det_prompt,
                               name_vocab=name_vocab, speech_end_s=t_end)
        prompt_used = det_prompt
        if self._degenerate(text, det_prompt, name_vocab):
            # unusable pass -> retry with the session language forced
            re_text, re_lang = self._run(audio, fallback_lang,
                                         initial_prompt=fb_prompt,
                                         name_vocab=name_vocab,
                                         speech_end_s=t_end)
            re_text = self._collapse(re_text)
            prompt_used = fb_prompt
            if not self._degenerate(re_text, fb_prompt, name_vocab):
                text, lang = re_text, re_lang
        elif lang not in _WHICH_OK:
            # whisper said ko/ru/fr/... — those decodes hallucinate other
            # languages wholesale; retry with the session language forced
            re_text, re_lang = self._run(audio, fallback_lang,
                                         initial_prompt=fb_prompt,
                                         name_vocab=name_vocab,
                                         speech_end_s=t_end)
            re_text = self._collapse(re_text)
            prompt_used = fb_prompt
            if not self._degenerate(re_text, fb_prompt, name_vocab) and \
                    re_lang in _WHICH_OK:
                text, lang = re_text, re_lang
            else:
                return "", fallback_lang
        text = self._collapse(text)
        lang = self._canon(lang, fallback_lang)
        if lang not in _WHICH_OK:  # never hand a foreign language downstream
            lang = fallback_lang
        if self._degenerate(text, prompt_used, name_vocab):
            return "", lang
        return text, lang
