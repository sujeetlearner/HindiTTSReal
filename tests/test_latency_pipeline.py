# Latency-pipeline tests — no XTTS, no Ollama, no microphone.
# voice is stubbed BEFORE importing orchestrator (the real webapp/voice.py
# imports the XTTS engine at module level). Covers: the single default hold
# phrase ('please be on the line', both languages cached, ON by default,
# played once past the 800ms threshold), the paced hold -> main PCM handoff,
# pre= (in-stream STT) with SILENCE on an unusable transcript, clause
# splitting, and the streaming decision assembly (mocked Ollama SSE).
import json
import os
import sys
import time
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# agent/orchestrator.py imports its siblings as TOP-LEVEL modules
# (`from brain import ...`), but `agent/` must stay off sys.path — the
# directory contains agent.py, which would shadow the `agent` package.
# Import the real modules first, then alias them for orchestrator's sake.
from agent import brain as B  # noqa: E402
from agent import semantic_cache as _sc  # noqa: E402

sys.modules.setdefault("brain", B)
sys.modules.setdefault("semantic_cache", _sc)

# voice pulls the XTTS engine at import time (webapp/voice.py -> app.py);
# never let it load in tests
if "voice" not in sys.modules:
    _v = types.ModuleType("voice")
    _v.Voice = type("Voice", (), {})
    _v.cache_key = lambda *a, **k: "k"
    _v.normalize = lambda s, *a: s
    sys.modules["voice"] = _v

from agent import orchestrator as O  # noqa: E402

FILLER_VAL = 50      # FakeVoice prewarmed-physics marker
ACK_24K = np.full(24000, FILLER_VAL, np.int16)   # 1s filler phrases


class FakeVoice:
    voice_id = "fake-xtts"

    def __init__(self, prewarmed=None):
        self.prewarmed = dict(prewarmed or {})

    def lookup(self, text, lang):
        return self.prewarmed.get((text, lang))

    def stream(self, text, lang, chunk_size=12):
        for i in range(4):                       # 4 x 0.2s main chunks
            yield np.full(4800, (i + 1) * 100, np.int16)

    def speak(self, text, lang, **kw):
        yield from self.stream(text, lang)

    def prewarm(self, pairs):
        pass


class FakeSem:
    def __init__(self):
        self.added = []

    def lookup(self, *a, **k):
        return None

    def add(self, *a, **k):
        self.added.append(a)


class ScriptedBrain:
    """Minimal structured brain: streams tokens, never touches a model."""
    structured = True
    hangup_requested = False
    last_intent = "faq"
    state = None

    def __init__(self, tokens, delay=0.0):
        self._tokens = list(tokens)
        self._delay = delay
        self.last_timings = {}
        self.seen = []

    def answer_stream(self, text):
        self.seen.append(text)
        if self._delay:
            time.sleep(self._delay)
        self.last_timings = {"llm_ttft_ms": 7, "decision_ms": 42}
        yield from self._tokens


def make_orch(brain=None, language="hi", prewarm_acks=True, ack_sec=1.0):
    o = O.Orchestrator.__new__(O.Orchestrator)
    o.language = language
    o.brain = brain or ScriptedBrain(["नमस्ते जी। ", "मैं रिया हूँ।"], delay=0.3)
    pre = {}
    if prewarm_acks:
        # both language variants of the default hold phrase, as the real
        # session start prewarms them
        for lang, t in O.HOLD_PHRASE.items():
            pre[(t, lang)] = np.full(int(24000 * ack_sec), FILLER_VAL,
                                     np.int16)
    o.voice = FakeVoice(pre)
    o.semcache = FakeSem()
    o._last_brain_first_ms = None
    o._last_ack_text = None
    o._last_collect = []
    return o


def drain(o, user_text, **kw):
    events = []
    for kind, payload in o.reply_events(user_text, **kw):
        events.append((kind, payload))
    return events


def stats_of(events):
    done = [p for k, p in events if k == "done"]
    assert len(done) == 1, "exactly one done event"
    return done[0]


def pcm_values(events):
    return [int(p[0]) for k, p in events if k == "pcm"]


# ---- _pick_fillers (single default hold phrase) -----------------------------

def test_pick_fillers_returns_single_default_hold_phrase():
    o = make_orch()
    plan = o._pick_fillers(expected_wait_ms=2000)     # wait well past 800ms
    assert len(plan) == 1                             # exactly ONE phrase
    pcm, text = plan[0]
    assert text == O.HOLD_PHRASE["hi"]                # the fixed default line
    assert pcm is not None and pcm[0] == FILLER_VAL   # prewarmed only
    # same fixed phrase every turn (no randomness, no repetition suppression)
    assert o._pick_fillers(expected_wait_ms=2000)[0][1] == text
    assert o._pick_fillers(expected_wait_ms=500) == []   # reply expected <800ms
    # an English session gets the English phrase
    en = make_orch(language="en")
    assert en._pick_fillers(expected_wait_ms=2000)[0][1] == O.HOLD_PHRASE["en"]


def test_pick_fillers_empty_when_wait_is_tiny_or_cold():
    o = make_orch()
    assert o._pick_fillers(expected_wait_ms=800) == []
    cold = make_orch(prewarm_acks=False)
    assert cold._pick_fillers(expected_wait_ms=5000) == []   # not cached


def test_pick_fillers_disabled_when_env_off(monkeypatch):
    monkeypatch.setattr(O, "FILLERS_ON", False)
    o = make_orch()
    assert o._pick_fillers(expected_wait_ms=5000) == []


# ---- reply_events: filler -> main ordering ---------------------------------

def test_filler_plays_during_slow_brain_then_main_audio_follows():
    # reply not out past the 800ms threshold -> the default hold phrase
    # plays once, then main audio follows (hold never trails main)
    o = make_orch(brain=ScriptedBrain(["पहला वाक्य। ", "दूसरा वाक्य।"],
                                      delay=1.2))
    ev = drain(o, "kya tum hotel ho")
    st = stats_of(ev)
    vals = pcm_values(ev)
    assert vals, "audio was produced"
    assert FILLER_VAL in vals, "filler should cover the brain wait"
    assert st["ack_ms"] is not None
    # ordering: no filler chunk may be queued after main audio started
    seen_main = False
    for v in vals:
        if v == FILLER_VAL:
            assert not seen_main, "filler blip AFTER main audio started"
        else:
            seen_main = True
    assert seen_main
    # metrics wiring
    assert st["brain_first_token_ms"] is not None
    assert st["brain_done_ms"] is not None
    assert st["first_pcm_ms"] is not None
    assert st["tts_first_audio_ms"] is not None
    assert st["first_pcm_ms"] <= st["tts_first_audio_ms"] + 1
    assert st["filler_s"] > 0
    assert st["llm_ttft_ms"] == 7 and st["decision_ms"] == 42
    assert st.get("chunk_gaps_ms_p50_p95_max")
    assert "पहला" in st["reply"] and "दूसरा" in st["reply"]


def test_fast_brain_still_completes_without_filler_requirement():
    o = make_orch(brain=ScriptedBrain(["ठीक है।"], delay=0.0))
    st = stats_of(drain(o, "haan theek hai"))
    assert st["reply"].strip()
    assert st["tts_first_audio_ms"] is not None


def test_wrong_language_junk_clause_is_never_spoken():
    # 6+ latin words, no Hinglish markers -> filtered for a hi session
    junk = "This is definitely english text okay sure"
    o = make_orch(brain=ScriptedBrain([junk + ". ", "नमस्ते जी।"],
                                      delay=0.2))
    st = stats_of(drain(o, "hello"))
    assert "definitely" not in st["reply"]
    assert st["reply"].strip()
    assert junk[:20] in (st.get("raw") or "")        # raw keeps the LLM text


# ---- pre= (in-stream STT) + silent failure ----------------------------------

def test_pre_runs_stt_and_feeds_the_brain():
    seen = {}

    def pre():
        seen["ran"] = True
        return "नमस्ते एक कमरा चाहिए", "hi", 200.0

    o = make_orch(brain=ScriptedBrain(["ज़रूर! "], delay=0.0))
    st = stats_of(drain(o, None, pre=pre))
    assert seen.get("ran")
    assert o.brain.seen == ["नमस्ते एक कमरा चाहिए"]
    assert st["stt_ms"] == 200.0
    assert st["transcript"] == "नमस्ते एक कमरा चाहिए"
    assert st["reply"].strip()


def test_empty_transcript_ends_turn_in_silence():
    # caller removed the "please repeat"/apology voices: a failed STT
    # turn must produce NO audio at all — never a retry phrase
    o = make_orch()
    ev = drain(o, None, pre=lambda: ("", "hi", 150.0))
    st = stats_of(ev)
    assert st["source"] == "stt_unusable"
    assert st["reply"] == ""
    assert st["stt_ms"] == 150.0
    assert st["transcript"] == ""
    assert pcm_values(ev) == []                        # zero audio bytes
    assert st.get("first_pcm_ms") is None
    assert st.get("ack_ms") is None
    assert o.brain.seen == []                          # no LLM call at all


# ---- clause splitting ------------------------------------------------------

def test_brain_clauses_split_on_sentence_endings():
    brain = ScriptedBrain(["नमस्ते जी। ", "मैं ", "रिया ", "हूँ।"])
    o = make_orch(brain=brain)
    stats = {}
    t0 = time.perf_counter()
    clauses = list(o._brain_clauses("hi", stats, t0))
    assert clauses == ["नमस्ते जी।", "मैं रिया हूँ।"]
    assert stats["brain_first_token_ms"] is not None
    assert stats["brain_done_ms"] >= stats["brain_first_token_ms"]
    assert stats["intent"] == "faq"


def test_brain_clauses_flushes_unpunctuated_tail():
    brain = ScriptedBrain(["बिना ", "प्रॉम्प्ट ", "चिह्न"])
    o = make_orch(brain=brain)
    clauses = list(o._brain_clauses("x", {}, time.perf_counter()))
    assert clauses == ["बिना प्रॉम्प्ट चिह्न"]


# ---- barge-in --------------------------------------------------------------

def test_consumer_abort_sets_cancel_without_error():
    o = make_orch(brain=ScriptedBrain(["नमस्ते जी। "], delay=0.4))
    gen = o.reply_events("barge in please")
    kind, _ = next(gen)
    assert kind == "pcm"
    gen.close()          # consumer aborted — must not raise
    # producer stops: give the threads a moment, then no further events
    time.sleep(0.05)


# ---- decision stream (mocked Ollama SSE) -----------------------------------

def test_decision_stream_assembles_token_stream(monkeypatch):
    raw = json.dumps({"intent": "faq",
                      "slots": {"room_type": None, "nights": None,
                                "name": None},
                      "faq_answer": "जी हाँ, चेक-इन दोपहर 12 बजे है।"},
                     ensure_ascii=False)
    pieces = [raw[:12], raw[12:30], raw[30:]]
    calls = {}

    class FakeResp:
        def raise_for_status(self):
            pass

        def iter_lines(self):
            for p in pieces:
                yield json.dumps(
                    {"message": {"content": p}, "done": False}).encode()
            yield json.dumps(
                {"message": {"content": ""}, "done": True}).encode()

    def fake_post(url, json=None, stream=None, timeout=None, **kw):
        calls["stream"] = stream
        return FakeResp()

    monkeypatch.setattr(B._SESSION, "post", fake_post)
    b = B.OllamaBrain(language="hi", instructions="x", model="m", rooms=None)
    out, ttft, total = b._decision_stream({"system": "s", "user": "u"})
    assert out == raw                       # fragments rejoined exactly
    assert calls["stream"] is True          # streaming really requested
    assert ttft is not None and total is not None and ttft <= total


def test_generate_decision_records_timings(monkeypatch):
    raw = json.dumps({"intent": "faq",
                      "slots": {"room_type": None, "nights": None,
                                "name": None},
                      "faq_answer": "जी हाँ।"}, ensure_ascii=False)

    class FakeResp:
        def raise_for_status(self):
            pass

        def iter_lines(self):
            yield json.dumps(
                {"message": {"content": raw}, "done": True}).encode()

    monkeypatch.setattr(B._SESSION, "post",
                        lambda *a, **k: FakeResp())
    b = B.OllamaBrain(language="hi", instructions="x", model="m", rooms=None)
    d = b._generate_decision("check-in kab hai")
    assert d.intent == "faq"
    assert isinstance(b.last_timings.get("llm_ttft_ms"), int)
    assert isinstance(b.last_timings.get("decision_ms"), int)
    assert b.last_timings["decision_ms"] >= b.last_timings["llm_ttft_ms"]


# ---- delayed default hold phrase + turn ids ---------------------------------

def test_slow_turn_gets_one_default_hold_phrase():
    # reply STILL not out after the 800ms threshold (2s brain) -> exactly
    # ONE 'please be on the line' phrase, contiguous, then the reply
    o = make_orch(brain=ScriptedBrain(["जी बताइए। ", "जवाब तैयार है।"],
                                      delay=2.0))
    ev = drain(o, "kya tum hotel ho")
    st = stats_of(ev)
    vals = pcm_values(ev)
    runs = sum(1 for i, v in enumerate(vals)
               if v == FILLER_VAL and (i == 0 or vals[i - 1] != FILLER_VAL))
    assert st["filler_n"] == 1                        # one hold, ever
    assert runs == 1                                  # one contiguous run
    assert st["ack_ms"] is not None
    assert st["ack_ms"] >= 800 - 1                    # fired at the threshold
    assert o._last_ack_text == O.HOLD_PHRASE["hi"]    # the fixed line
    assert "जी बताइए" in st["reply"]                   # the reply itself is fine


def test_fillers_can_be_disabled_for_a_turn(monkeypatch):
    # AGENT_FILLERS=0 -> no hold phrase even on a 2s wait
    monkeypatch.setattr(O, "FILLERS_ON", False)
    o = make_orch(brain=ScriptedBrain(["जी बताइए। ", "जवाब तैयार है।"],
                                      delay=2.0))
    ev = drain(o, "kya tum hotel ho")
    st = stats_of(ev)
    assert st["filler_n"] == 0
    assert st.get("ack_ms") is None
    assert FILLER_VAL not in pcm_values(ev)


def test_fast_turn_gets_no_hold_phrase():
    o = make_orch(brain=ScriptedBrain(["जी।"], delay=0.0))
    ev = drain(o, "haan theek hai")
    st = stats_of(ev)
    assert st.get("ack_ms") is None                  # reply beat the delay
    assert st["filler_n"] == 0
    assert FILLER_VAL not in pcm_values(ev)


def test_reply_events_carries_turn_id():
    o = make_orch(brain=ScriptedBrain(["ठीक है।"], delay=0.0))
    st = stats_of(drain(o, "hello", turn_id="003.ab12"))
    assert st["turn_id"] == "003.ab12"
