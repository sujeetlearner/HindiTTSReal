# STT robustness tests — no Whisper model, no network, no microphone.
# Covers the prompt-echo / name-discard / tail-hallucination fixes in asr.py:
# _junk, _prompt_echo (name-aware), _degenerate, _reconcile, _trim_tail /
# speech_end, _prep (energy gate + trim).
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import asr as A  # noqa: E402

SR = A.SAMPLE_RATE
PROMPT = "check in dopahar barah baje hota hai aur cancel muft hai"
NAMES = ["Sujeet Vishwakarma"]
ECHO_DEBRIS = "Names of Names are Sujeet Vishwakarma"


def seg(text, start=0.0):
    return SimpleNamespace(text=text, start=start)


def burst_speech(dur_s=1.0):
    """Loud/silent 40ms alternation — passes the crest-factor gate
    (p99 >> p50), unlike a steady sine."""
    n = int(SR * dur_s)
    x = np.zeros(n, np.int16)
    for off in range(0, n, 640):
        if (off // 640) % 2 == 0:
            t = np.arange(640)
            x[off:off + 640] = (
                np.sin(2 * np.pi * 300 * t / SR) * 14000).astype(np.int16)
    return x


# ---- _junk -----------------------------------------------------------------

def test_junk_rejects_short_symbol_and_loop_text():
    assert A._junk("")
    assert A._junk("x")
    assert A._junk("। । ।")          # no alphanumeric at all
    assert A._junk("aaaaaaa")          # 1-char unit loop
    assert A._junk("ababababab")       # 2-char unit loop (>=5 reps)


def test_junk_keeps_real_utterances():
    assert not A._junk("नमस्ते जी")
    assert not A._junk("deluxe do raat")


# ---- _prompt_echo (name-aware) --------------------------------------------

def test_name_only_transcript_is_never_echo():
    # the bug: 'Sujeet Vishwakarma' was discarded because the prompt hinted it
    assert not A.ASR._prompt_echo("Sujeet Vishwakarma", PROMPT, NAMES)
    assert not A.ASR._prompt_echo("Sujeet Vishwakarma", None, NAMES)
    assert not A.ASR._degenerate("Sujeet Vishwakarma", PROMPT, NAMES)


def test_echo_debris_around_name_is_dropped():
    # the bug: 'Names of Names are ...' + extra words survived the filters
    assert A.ASR._prompt_echo(ECHO_DEBRIS, PROMPT, NAMES)
    assert A.ASR._degenerate(ECHO_DEBRIS, PROMPT, NAMES)
    # filler debris without any name content (long enough for the echo gate)
    assert A.ASR._prompt_echo("नाम है नाम है", None, None)


def test_real_utterance_with_name_is_kept():
    assert not A.ASR._prompt_echo("मेरा नाम Sujeet Vishwakarma है", PROMPT, NAMES)
    assert not A.ASR._prompt_echo("deluxe do raat", PROMPT, None)


def test_verbatim_prompt_copy_is_echo():
    assert A.ASR._prompt_echo(PROMPT, PROMPT, None)
    assert A.ASR._prompt_echo(A._HINDI_INIT_PROMPT, None, None)


def test_domain_only_words_never_echo():
    # 'room booking' etc. may appear in the prompt — an utterance made only
    # of domain words must not be treated as an echo
    assert not A.ASR._prompt_echo("booking room", PROMPT, None)


# ---- _degenerate -----------------------------------------------------------

def test_degenerate_loop_guard_still_fires():
    assert A.ASR._degenerate("हाँ हाँ हाँ हाँ")
    assert A.ASR._degenerate("जी हाँ जी हाँ जी हाँ")
    assert not A.ASR._degenerate("नमस्ते मुझे एक कमरा चाहिए")


# ---- _reconcile (per-segment validation) ----------------------------------

def test_reconcile_drops_late_and_echo_segments():
    segs = [
        seg("नमस्ते जी", 0.1),
        seg("aur yeh text silence me aaya", 3.0),   # past speech end
        seg(ECHO_DEBRIS, 0.2),                      # prompt echo
    ]
    raw, joined, dropped = A.ASR._reconcile(segs, PROMPT, NAMES,
                                            speech_end_s=1.0)
    assert "नमस्ते जी" in raw and "aur yeh" in raw and ECHO_DEBRIS in raw
    assert joined == "नमस्ते जी"
    kinds = [k for k, _ in dropped]
    assert "past-speech" in kinds and "junk/echo" in kinds


def test_reconcile_keeps_real_name_speech():
    segs = [seg("मेरा नाम Sujeet Vishwakarma है", 0.1)]
    raw, joined, dropped = A.ASR._reconcile(segs, PROMPT, NAMES,
                                            speech_end_s=2.0)
    assert dropped == []
    assert "Sujeet Vishwakarma" in joined


# ---- speech_end / _trim_tail ----------------------------------------------

def test_speech_end_finds_last_voiced_frame():
    x = np.concatenate([burst_speech(1.0), np.zeros(int(SR * 2.5), np.int16)])
    t = A.speech_end(x)
    assert 0.9 <= t <= 1.1


def test_speech_end_silence_is_zero():
    assert A.speech_end(np.zeros(SR * 2, np.int16)) == 0.0


def test_trim_tail_strips_trailing_silence():
    x = np.concatenate([burst_speech(1.0), np.zeros(int(SR * 2.5), np.int16)])
    trimmed, t_end, dur = A._trim_tail(x)
    assert t_end > 0.9
    assert dur == pytest.approx(3.5, abs=0.1)
    # cut at speech_end + 0.3s pad — never leaves the 2s echo canvas
    assert len(trimmed) / SR < 1.6
    assert len(trimmed) < len(x)


def test_trim_tail_all_silence_returns_unchanged():
    x = np.zeros(SR * 2, np.int16)
    trimmed, t_end, dur = A._trim_tail(x)
    assert t_end == 0.0
    assert len(trimmed) == len(x)


# ---- _prep (energy gate + trim) -------------------------------------------

class _PrepSelf:
    """ASR instance without the Whisper model — _prep only calls _has_speech."""
    _has_speech = staticmethod(A.ASR._has_speech)
    _prep = A.ASR._prep          # plain function -> bound method on instance


def test_prep_rejects_silence_and_steady_noise():
    p = _PrepSelf()
    assert p._prep(np.zeros(SR * 3, np.int16)) == (None, 0.0)
    steady = np.full(SR * 3, 5000, np.int16)   # no crest factor -> not speech
    assert p._prep(steady) == (None, 0.0)
    assert p._prep(burst_speech(0.2)) == (None, 0.0)   # <0.3s


def test_prep_accepts_speech_and_returns_trimmed_audio():
    x = np.concatenate([burst_speech(1.2), np.zeros(int(SR * 2.0), np.int16)])
    audio, t_end = _PrepSelf()._prep(x)
    assert audio is not None and audio.dtype == np.float32
    assert 1.1 <= t_end <= 1.3
    assert len(audio) / SR < 1.7        # tail trimmed before decode
