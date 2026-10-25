# Orchestrator — the voice-agent main loop.
#
#   User speaks -> VAD -> ASR -> [semantic cache ①] -> Brain -> [phrase cache ②]
#                -> Voice (streamed GPU TTS) -> user hears
#
#   orchestrator = Orchestrator(instructions="...", language="hi")
#   out = orchestrator.reply("नमस्ते", play=True)     # returns stats dict
#   orchestrator.run()                                # live mic loop
#
# Fast paths (in order): phrase cache ② (~2-5ms) > semantic cache ① (~30ms)
# > Brain + clause-streamed TTS. Half-duplex v1: mic muted while speaking.

import os
import random
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "webapp"))

import numpy as np

from brain import (OllamaBrain, CannedBrain, Brain, speech_text,
                   collapse_repeats, expand_digits_for_tts)
from semantic_cache import SemanticCache
from voice import Voice, cache_key, normalize

_CLAUSE_SPLIT = re.compile(r"([।.!?])")
_ARABIC_SCRIPT = re.compile(r"[\u0600-\u06FF\u0750-\u077F]")
# scripts the agent must never speak (whisper/LLM language confusions):
# Cyrillic, Greek, Hebrew, Japanese kana/kanji, CJK, Hangul, Thai, Khmer,
# Myanmar, Sinhala, Tamil, Telugu... (Indic beyond branch language still OK
# for code-mixed reads but rarely useful — only guard the loud offenders)
_FOREIGN_SCRIPT = re.compile(
    "[\u0400-\u04FF\u0370-\u03FF\u05D0-\u05EA\u3040-\u30FF\u4E00-\u9FFF"
    "\uAC00-\uD7AF\u0E00-\u0E7F\u1780-\u17FF\u1000-\u109F]")
_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
_LATIN = re.compile(r"[A-Za-z]")
# romanized Hindi markers — a Latin clause with one of these is Hinglish,
# not a foreign-language answer (mirror rule may produce them in 'hi')
_RH_FUNC = re.compile(
    r"\b(mujhe|mera|meri|kya|hai|hain|nahi|nahin|karo|kare|karne|kaise|aap|tum|"
    r"apna|apni|karna|krna|chahiye|liye|naam|batao|dijiye|kripya|thik|theek|"
    r"namaste|namaskar|haan|ji|aapka|aapko|uplabdh|karwana|krwana|pata|rata|"
    r"raat|kal|nhi|kr|nah)\b", re.IGNORECASE)
_RH_EXTRA = re.compile(
    r"\b(book|booking|cancel|confirm|door|price|rate|garden|view)\b",
    re.IGNORECASE)
_GREETINGS = {"hi": "नमस्ते! मैं आपकी क्या मदद कर सकता हूँ?",
              "en": "Hello! How can I help you today?"}
_CLOSINGS = {"hi": "जैसा आपने कहा। अलविदा!", "en": "Sure. Goodbye!"}


# spoken when the Brain produced nothing speakable (wrong-language output,
# empty reply) — the turn must never end in silence
_TURN_FALLBACK = {
    "hi": "क्षमा कीजिए, मैं वह नहीं बता पाया। बताइए, मैं और क्या मदद कर सकता हूँ?",
    "en": "Sorry, I couldn't answer that one. What else can I help you with?",
}

# hold-phrase gating: OFF by default — the caller explicitly asked for no
# random hold/apology voices ("remove that"). Set AGENT_FILLERS=1 to
# re-enable (measurement/debug only); the delayed single-ack logic below
# then applies when the reply is STILL not out FILLER_DELAY_S after t0.
FILLERS_ON = os.environ.get("AGENT_FILLERS", "0") == "1"
FILLER_DELAY_S = float(os.environ.get("AGENT_FILLER_DELAY_MS", "800")) / 1000.0

# instant acknowledgment played while the Brain streams (perception trick:
# dead air > 1s reads as "broken"; a half-second filler reads as "thinking")
# — only replayed when PRE-WARMED, never synthesized on the critical path
_SENDING_ACKS = {
    # Real agents vary their hold phrase; one canned line every turn reads
    # robotic. Short Devanagari (pronunciation-safe) + a couple of English
    # ones so the caller hears a natural mix. Only replayed when prewarmed.
    "hi": [
        "जी, एक मिनट रुकिए, मैं देख रही हूँ।",
        "ज़रूर, चेक करके बताती हूँ।",
        "एक पल रुकिए, अभी बताती हूँ।",
        "एक मिनट सर, मैं चेक कर रही हूँ।",
    ],
    "en": [
        "Sure, give me a moment.",
        "Let me check that for you.",
        "One second please.",
        "Alright, just a moment.",
    ],
}


class Orchestrator:
    def __init__(self, instructions: str | None = None, language: str = "hi",
                 speaker: str | None = None, speaker_wav: str | None = None,
                 brain: Brain | None = None, brain_model: str | None = None,
                 play: bool = True, persist: str | None = None):
        print("[orchestrator] loading Voice (XTTS MPS) ...", flush=True)
        t0 = time.perf_counter()
        self.voice = Voice(speaker=speaker, speaker_wav=speaker_wav)
        self.load_time = time.perf_counter() - t0
        self.language = language
        self.play = play
        self._out = None

        self.brain = brain or OllamaBrain(
            language=language, instructions=instructions, model=brain_model)
        persistence = persist or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "semantic_cache_store.jsonl")
        self.semcache = SemanticCache(persist_path=persistence)
        print(f"[orchestrator] Voice loaded in {self.load_time:.1f}s · "
              f"brain={self.brain.model if hasattr(self.brain, 'model') else type(self.brain).__name__}",
              flush=True)

        self._last_collect: list = []
        self._last_ack_text: str | None = None
        self._last_brain_first_ms: float | None = None
        # prewarm greeting + closings into the phrase cache (instant first
        # turn); hold phrases are NOT prewarmed — fillers are off by default
        if not os.environ.get("XTTS_NO_PREWARM"):
            warm = [(_GREETINGS[language], language),
                    (_CLOSINGS[language], language)]
            if language != "en":
                warm.append((_GREETINGS["en"], "en"))
            else:
                warm.append((_GREETINGS["hi"], "hi"))
            self.voice.prewarm(warm)

    # ---- audio out ----------------------------------------------------------
    def speaker(self):
        if self._out is None and self.play:
            import sounddevice as sd
            self._out = sd.OutputStream(samplerate=24000, channels=1,
                                        dtype="int16", blocksize=2048)
            self._out.start()
        return self._out

    def speak_pcm(self, pcm):
        out = self.speaker()
        if out is not None and pcm is not None:
            out.write(pcm)

    # ---- reply pipeline -------------------------------------------------------
    def _pick_fillers(self, expected_wait_ms: float | None = None,
                      max_count: int = 1) -> list[tuple]:
        """[(pcm, text), ...] cached hold phrases sized to cover the wait.

        AT MOST ONE short acknowledgment per turn (double-question brief:
        repeated hold phrases stacked back to back) — picked only when the
        expected wait is real. The pacing layer (reply_events) further
        delays it: the ack is emitted only if the reply is still not out
        after FILLER_DELAY_S, and cut the instant main audio starts."""
        if expected_wait_ms is None:
            expected_wait_ms = ((self._last_brain_first_ms
                                 if self._last_brain_first_ms is not None
                                 else 3500) + 1000)
        if expected_wait_ms < 900:      # the wait is real only when >0.9s
            return []
        other = "en" if self.language != "en" else "hi"
        pools = [(self.language, _SENDING_ACKS.get(self.language, []))]
        if random.random() < 0.25:
            pools.insert(0, (other, _SENDING_ACKS.get(other, [])))
        out: list[tuple] = []
        seen: set = {self._last_ack_text}
        total_ms = 0.0
        for lang, texts in pools:
            for t in texts:
                if t in seen:
                    continue
                pcm = self.voice.lookup(t, lang)
                if pcm is None:          # only PRE-WARMED phrases — never
                    continue             # synthesized on the critical path
                seen.add(t)
                out.append((pcm, t))
                total_ms += len(pcm) / 24.0   # 24000 Hz -> samples/ms /1000
                if total_ms >= expected_wait_ms or len(out) >= max_count:
                    break
            if total_ms >= expected_wait_ms or len(out) >= max_count:
                break
        if out:
            self._last_ack_text = out[0][1]
        return out

    # ---- stage 1: LLM text -> complete speakable clauses --------------------
    def _brain_clauses(self, user_text: str, stats: dict, t0: float):
        """Yield complete clauses the moment the token buffer has one (t3).

        Runs in the BRAIN thread; stats (brain_first_token/brain_done/raw)
        are written before the generator ends, and clause_queue handoff
        provides the happens-before edge for the consumer."""
        buf = ""
        for tok in self.brain.answer_stream(user_text):
            if stats.get("brain_first_token_ms") is None:
                stats["brain_first_token_ms"] = (time.perf_counter() - t0) * 1000
            stats.setdefault("raw", "")
            stats["raw"] += tok
            buf += tok
            while True:
                # drop complete bracket notes ("[Shall I confirm?]") before
                # splitting, and never split inside an unclosed bracket —
                # otherwise the "?" inside it becomes a clause boundary and
                # the fragments get spoken aloud as gibberish
                buf = re.sub(r"\[[^\[\]]{0,40}\}", " ", buf)
                cut = None
                for mm in _CLAUSE_SPLIT.finditer(buf):
                    head = buf[:mm.end()]
                    if head.count("[") > head.count("]"):
                        continue  # still inside a bracketed note
                    if len(head.split()) >= 2:
                        cut = mm.end()
                        break
                if cut is not None:
                    clause, buf = buf[:cut].strip(), buf[cut:]
                    yield clause
                    continue
                if len(buf) > 240:  # punctuation-less run — speak it anyway
                    clause, buf = buf.strip(), ""
                    yield clause
                break
        if buf.strip():
            yield buf.strip()
        stats["brain_done_ms"] = (time.perf_counter() - t0) * 1000
        stats["intent"] = getattr(self.brain, "last_intent", None)

    # ---- stage 2: one clause -> streamed PCM chunks -------------------------
    def _tts_clause(self, clause: str, stats: dict, t0: float,
                    tts_state: dict, spoken: list):
        """Yield PCM chunks for one clause as XTTS produces them (t4).

        Per-clause XTTS calls: each new call costs ~0.5-1.5s before its
        first chunk, but the queue stays ahead because chunks stream faster
        than playback inside a clause — smaller dips, no 4s hole."""
        clause = collapse_repeats(speech_text(clause))
        clause = expand_digits_for_tts(clause, self.language)
        if not clause or not re.search(r"[^\W\d_]", clause):
            return  # nothing pronounceable (stray punctuation etc.)
        dev = bool(_DEVANAGARI.search(clause))
        lat = bool(_LATIN.search(clause))
        words = len(clause.split())
        # Hinglish (romanized Hindi markers) counts as Hindi audio-wise
        hinglish = bool(lat and (_RH_FUNC.search(clause) or _RH_EXTRA.search(clause)))
        if (_ARABIC_SCRIPT.search(clause) or _FOREIGN_SCRIPT.search(clause)
                or (self.language == "hi" and lat and not dev and not hinglish
                    and words > 4)
                or (self.language == "en" and dev and not hinglish)):
            return  # wrong-language junk (whisper/LLM confusion) — never speak it
        cs = 12 if tts_state["first"] else 28  # measured MPS sweet spot: chunk 28-30
        # runs RTF ~0.93 (faster than playback) so the producer stays
        # ahead and clause-boundary gaps shrink to the ~0.9s first-chunk
        # latency only; cs 6/12 redecodes were 1.5-1.7s gaps (audible)
        tts_state["first"] = False
        spoken.append(clause)
        if stats.get("tts_req_ms") is None:
            stats["tts_req_ms"] = (time.perf_counter() - t0) * 1000
        _t_c = time.perf_counter()
        _t_first = None
        _n_c = 0
        # XTTS sometimes misses the stop token on short Hindi clauses and
        # babbles for several extra seconds. Expected duration from the
        # character count; hard-stop the clause at 1.7x that estimate.
        _max_s = (0.9 + 0.09 * len(clause)) * 1.35
        _clause_samples = 0
        for pcm in self.voice.stream(clause, self.language, chunk_size=cs):
            if _t_first is None:
                _t_first = time.perf_counter() - _t_c
            _n_c += 1
            _clause_samples += len(pcm)
            if _clause_samples / 24000 > _max_s:
                print(f"[tts] ramble-cut at {_clause_samples/24000:.1f}s "
                      f"(expected ~{_max_s/1.7:.1f}s) {clause[:40]!r}",
                      flush=True)
                break
            if stats.get("tts_first_audio_ms") is None:
                stats["tts_first_audio_ms"] = (time.perf_counter() - t0) * 1000
            stats.setdefault("_arrivals", []).append(
                time.perf_counter() - t0)
            yield pcm
        print(f"[tts] clause={clause[:30]!r} cs={cs} first={(_t_first or 0)*1000:.0f}ms "
              f"total={(time.perf_counter()-_t_c)*1000:.0f}ms chunks={_n_c} "
              f"audio_s={_clause_samples/24000:.2f}", flush=True)

    def reply_events(self, user_text: str, mute_cb=None, pre=None,
                     pre_extra_wait_ms: float = 0.0,
                     turn_id: str | None = None):
        """Full pipeline as a generator of events for any transport.

        Three cooperating stages over one bounded queue (max 400 chunks),
        all cancellable via barge-in (consumer abort -> cancel event):

          1. brain thread — LLM tokens -> complete clauses, handed over a
             queue as soon as one exists (never waits for the full reply)
          2. filler stage — DISABLED by default (FILLERS_ON=0: no random
             hold phrases, ever); with AGENT_FILLERS=1 it plays at most one
             delayed cached ack, cut the instant main audio starts
          3. TTS stage — per-clause XTTS inference_stream; chunks are
             synthesized ahead of playback into the queue

        Yields ('pcm', np.int16 chunk) and finally ('done', stats).
        `pre`: callable -> (text, lang, stt_ms) executed in the brain
        thread (voice turns). An unusable/absent transcript ends the turn
        in SILENCE (source='stt_unusable') — never an apology/hold phrase.
        """
        import queue
        import threading
        if mute_cb:
            mute_cb(True)
        cancel = threading.Event()
        STEP = 4096   # filler pacing granularity (0.17s) -> cut latency <=0.2s

        def flow(q):
            stats: dict = {"turn_id": turn_id, "filler_n": 0}
            t0 = time.perf_counter()
            audio_s = 0.0

            def put(evt):
                # barge-in: once the consumer (fetch) is aborted, drop all
                # further audio fast — never pile up behind a full queue
                if cancel.is_set():
                    return True
                try:
                    q.put(evt, timeout=20)
                except queue.Full:
                    cancel.set()
                    return True
                return cancel.is_set()

            def put_pcm(pcm):
                nonlocal audio_s
                if cancel.is_set():
                    return True
                if stats.get("first_pcm_ms") is None:
                    stats["first_pcm_ms"] = (time.perf_counter() - t0) * 1000
                self._last_collect.append(pcm)
                audio_s += len(pcm) / 24000.0
                return put(("pcm", pcm))

            try:
                self._last_collect = []
                # 1) phrase cache — greetings/intents (exact + prewarmed)
                cached = self.voice.lookup(user_text or "", self.language)
                if cached is not None:
                    stats["source"] = "phrase_cache"
                    stats["tts_first_audio_ms"] = (time.perf_counter() - t0) * 1000
                    stats["reply"] = user_text
                    if not put_pcm(cached):
                        q.put(("done", stats))
                    return
                # 2) semantic cache — similar question -> past reply.
                # Skipped for the structured brain: replaying old audio would
                # bypass intent/slot extraction and freeze the booking state.
                hit = (None if getattr(self.brain, "structured", False)
                       else self.semcache.lookup(user_text or "", self.language))
                if hit:
                    stats["source"] = "semantic_cache"
                    spoken = expand_digits_for_tts(speech_text(hit), self.language)
                    first = False
                    for pcm in self.voice.speak(spoken, self.language):
                        if not first:
                            stats["tts_first_audio_ms"] = \
                                (time.perf_counter() - t0) * 1000
                            first = True
                        if put_pcm(pcm):
                            break
                    stats["reply"] = hit
                    q.put(("done", stats))
                    return

                # ---- stage 1: brain thread ------------------------------
                clause_q: "queue.Queue" = queue.Queue(maxsize=32)
                done_evt = threading.Event()
                box: dict = {"err": None, "u": user_text or "", "lang": None}
                legacy_serial = (not getattr(self.brain, "structured", False)
                                 and os.environ.get("AGENT_TTS_OVERLAP") != "1")

                def run_brain():
                    try:
                        u = user_text or ""
                        if pre is not None:
                            t_stt = time.perf_counter()
                            u, lang, stt_ms = pre()
                            box["u"], box["lang"] = u or "", lang
                            stats["stt_ms"] = (stt_ms if stt_ms is not None
                                               else (time.perf_counter() - t_stt) * 1000)
                            stats["transcript"] = u or ""
                        if not u:
                            return   # no usable transcript -> silent turn below
                        for cl in self._brain_clauses(u, stats, t0):
                            if cancel.is_set():
                                return
                            clause_q.put(cl, timeout=10)
                    except Exception as e:  # noqa: BLE001 - reported below
                        box["err"] = e
                    finally:
                        done_evt.set()

                th = threading.Thread(target=run_brain, daemon=True)
                th.start()

                def grab(timeout=0.0):
                    # legacy streaming text path: 16GB MPS cannot run LLM and
                    # XTTS together (timesharing starves the pair) — hold the
                    # TTS stage until the brain finishes unless opted in
                    if legacy_serial and not done_evt.is_set():
                        return None
                    try:
                        return clause_q.get(timeout=timeout)
                    except queue.Empty:
                        return None

                # ---- stage 3 (thread): clauses -> TTS PCM -> queue -------
                # Runs CONCURRENTLY with the filler stage: fillers play until
                # the first MAIN chunk exists (never cut at clause-ready —
                # that would expose XTTS's ~0.9s time-to-first-chunk as
                # silence under the prebuffer).
                tts_state = {"first": True}
                spoken: list[str] = []
                main_started = threading.Event()
                tts_done = threading.Event()
                emit_lock = threading.Lock()
                box["tts_err"] = None

                def put_main(pcm):
                    # main audio takes the queue from here on; serialized
                    # with put_filler so a filler chunk can never be queued
                    # AFTER the first main chunk (would blip mid-answer)
                    with emit_lock:
                        main_started.set()
                        return put_pcm(pcm)

                def put_filler(pcm):
                    with emit_lock:
                        if main_started.is_set() or tts_done.is_set():
                            return True
                        return put_pcm(pcm)

                def run_tts():
                    try:
                        seq: list = []
                        try:
                            first = clause_q.get(timeout=0.05)
                        except queue.Empty:
                            first = None
                        while first is None and not cancel.is_set():
                            if legacy_serial and not done_evt.is_set():
                                time.sleep(0.03)   # serial: hold, brain busy
                            elif done_evt.is_set() and clause_q.empty():
                                break
                            try:
                                first = clause_q.get(timeout=0.05)
                            except queue.Empty:
                                first = None
                        if first is not None:
                            seq.append(first)
                            if legacy_serial:
                                # brain already done: drain what it queued
                                while True:
                                    c = grab(timeout=0)
                                    if c is None:
                                        break
                                    seq.append(c)
                        stopped = False
                        for cl in seq:
                            for pcm in self._tts_clause(cl, stats, t0,
                                                        tts_state, spoken):
                                if put_main(pcm):
                                    stopped = True
                                    break
                            if stopped:
                                break
                        if not stopped:
                            # stream remaining clauses as the brain releases
                            while not cancel.is_set():
                                try:
                                    cl = clause_q.get(timeout=0.05)
                                except queue.Empty:
                                    cl = None
                                if cl is None:
                                    if legacy_serial and not done_evt.is_set():
                                        continue
                                    if done_evt.is_set() and clause_q.empty():
                                        break
                                    continue
                                for pcm in self._tts_clause(cl, stats, t0,
                                                            tts_state, spoken):
                                    if put_main(pcm):
                                        stopped = True
                                        break
                                if stopped:
                                    break
                    except Exception as e:  # noqa: BLE001 - reported below
                        box["tts_err"] = e
                    finally:
                        tts_done.set()

                tts_th = threading.Thread(target=run_tts, daemon=True)
                tts_th.start()

                # ---- stage 2 (this thread): paced fillers until main ----
                # Cover: STT (voice) + decision (last observed, 3.5s cold)
                # + XTTS first-chunk (~1.1s) + margin. Under-planning left a
                # real hole when the decision ran longer than last turn's.
                exp_ms = ((stats.get("stt_ms") or 0) + pre_extra_wait_ms
                          + 2200.0
                          + (self._last_brain_first_ms
                             if self._last_brain_first_ms is not None else 3500))
                # hold phrases are OFF by default — no random "ek minute"
                # voices unless AGENT_FILLERS=1 explicitly re-enables them
                fillers = (self._pick_fillers(expected_wait_ms=exp_ms)
                           if FILLERS_ON else [])

                def filler_stop() -> bool:
                    return (cancel.is_set() or main_started.is_set()
                            or tts_done.is_set())

                # one SHORT ack, and only if the reply is still not out
                # after the delay — a fast turn never hears a hold phrase
                t_delay = time.perf_counter() + FILLER_DELAY_S
                while fillers and not filler_stop() \
                        and time.perf_counter() < t_delay:
                    time.sleep(0.03)
                if fillers and not filler_stop():
                    print(f"[ack] turn={turn_id or '-'} play "
                          f"lang={self.language} "
                          f"voice_id={self.voice.voice_id!r} "
                          f"delay={FILLER_DELAY_S * 1000:.0f}ms "
                          f"n={len(fillers)} wait~{exp_ms:.0f}ms "
                          f"text={fillers[0][1]!r}", flush=True)

                played_samples = 0
                filler_phrases = 0
                next_due = time.perf_counter()
                for f_pcm, _f_text in fillers:
                    if filler_stop():
                        break
                    off, first_chunk = 0, True
                    phrase_played = False
                    while off < len(f_pcm):
                        if filler_stop():
                            break
                        # first chunk unpaced and big (8192 = 0.34s) so the
                        # client's prebuffer arms on chunk 1 (~RTT, no 1.1s
                        # wait); the rest pace at real-time 4096-sample steps
                        step = 8192 if first_chunk else STEP
                        chunk = f_pcm[off:off + step]
                        off += len(chunk)
                        first_chunk = False
                        if stats.get("ack_ms") is None:
                            stats["ack_ms"] = (time.perf_counter() - t0) * 1000
                        if put_filler(chunk):
                            break
                        played_samples += len(chunk)
                        phrase_played = True
                        next_due = max(next_due, time.perf_counter()) \
                            + len(chunk) / 24000.0
                        while not filler_stop():
                            now = time.perf_counter()
                            if now >= next_due:
                                break
                            time.sleep(min(0.02, next_due - now))
                    if phrase_played:
                        filler_phrases += 1
                    if filler_stop():
                        break
                # fillers exhausted (or none): wait for main audio to start
                while not filler_stop():
                    time.sleep(0.03)
                if cancel.is_set():
                    print(f"[agent] barge-in: turn cancelled during wait "
                          f"({(box['u'] or user_text or '')[:24]!r})", flush=True)
                    return
                tts_th.join(timeout=180)
                if box["tts_err"] is not None:
                    raise box["tts_err"]
                if not tts_done.is_set():
                    raise RuntimeError("TTS stage did not finish")
                if cancel.is_set():
                    print(f"[agent] barge-in: turn cancelled mid-reply "
                          f"({(box['u'] or user_text or '')[:24]!r})", flush=True)
                    return

                # ---- wind-down: retry / fallback / hangup / stats -------
                done_evt.wait(timeout=60)   # brain thread (usually already done)
                if box["err"] is not None:
                    raise box["err"]
                bt = getattr(self.brain, "last_timings", None) or {}
                if bt.get("llm_ttft_ms") is not None:
                    stats.setdefault("llm_ttft_ms", bt["llm_ttft_ms"])
                if bt.get("decision_ms") is not None:
                    stats.setdefault("decision_ms", bt["decision_ms"])
                if pre is not None and not box["u"]:
                    # unusable/absent STT transcript -> end the turn in
                    # SILENCE. The caller explicitly asked to remove the
                    # repeated "please repeat"/apology voices — no audio
                    # is ever synthesized for a failed transcript.
                    stats["source"] = "stt_unusable"
                    stats["reply"] = ""
                else:
                    stats["reply"] = " ".join(spoken).strip() or ""
                    if stats.get("brain_first_token_ms") is not None:
                        self._last_brain_first_ms = stats["brain_first_token_ms"]
                    if not getattr(self.brain, "structured", False) \
                            and box["u"]:
                        self.semcache.add(box["u"], stats.get("reply") or "",
                                          self.language)
                    # wrong-language / empty brain output -> say a fallback line
                    # instead of ending the turn in silence
                    if not stats.get("reply"):
                        fb = _TURN_FALLBACK.get(self.language,
                                                _TURN_FALLBACK["en"])
                        for pcm in self.voice.speak(fb, self.language):
                            if put_pcm(pcm):
                                return
                        stats["reply"] = fb
                        stats["source"] = "fallback"
                    if getattr(self.brain, "hangup_requested", False):
                        close = self.voice.lookup(
                            _CLOSINGS.get(self.language, _CLOSINGS["en"]),
                            self.language)
                        if close is not None:
                            put_pcm(close)
                        stats["closed"] = True
                stats["filler_n"] = filler_phrases
                stats["filler_s"] = round(played_samples / 24000.0, 2)
                stats["filler_delay_ms"] = round(FILLER_DELAY_S * 1000)
                arr = stats.pop("_arrivals", [])
                if len(arr) > 1:
                    gaps = np.diff(np.asarray(arr)) * 1000
                    stats["chunk_gaps_ms_p50_p95_max"] = (
                        round(float(np.percentile(gaps, 50))),
                        round(float(np.percentile(gaps, 95))),
                        round(float(gaps.max())))
                wall = time.perf_counter() - t0
                stats["audio_s"] = round(audio_s, 2)
                stats["wall_s"] = round(wall, 3)
                stats["rtf"] = round(audio_s / wall, 2) if wall else 0
                # NOTE: full replies are deliberately NOT stored in the phrase
                # cache — it is only for fixed phrases (greeting/close/fallback)
                q.put(("done", stats))
            except Exception as e:  # never let the producer strand the consumer
                q.put(("error", repr(e)))

        qev = queue.Queue(maxsize=400)
        th = threading.Thread(target=lambda: flow(qev), daemon=True)
        th.start()
        stats, err = {}, None
        try:
            while True:
                kind, payload = qev.get()
                if kind == "pcm":
                    yield ("pcm", payload)
                elif kind == "done":
                    stats = payload or {}
                    break
                elif kind == "error":
                    err = payload
                    break
            th.join(timeout=10)
            if err:
                raise RuntimeError(f"pipeline: {err}")
            yield ("done", stats)
        except GeneratorExit:
            # consumer went away (client barge-in aborted the fetch): tell the
            # producer thread to stop synthesizing instead of finishing the reply
            cancel.set()
            raise
        finally:
            if mute_cb:
                mute_cb(False)

    def reply(self, user_text: str, mute_cb=None) -> dict:
        """Full pipeline for one utterance. Returns stats; plays if self.play."""
        stats = {}
        for kind, payload in self.reply_events(user_text, mute_cb):
            if kind == "pcm":
                self.speak_pcm(payload)
            elif kind == "done":
                stats = payload or {}
        return stats

    # convenience for tests: full reply pipeline with audio captured to array
    def process_text(self, user_text: str) -> dict:
        stats = self.reply(user_text)
        stats["pcm"] = (np.concatenate(self._last_collect)
                        if self._last_collect else None)
        return stats

    # ---- live mic loop ---------------------------------------------------------
    def run(self):
        from asr import ASR, Mic, VAD
        mic = Mic()
        vad = VAD()
        asr = ASR()   # size: AGENT_ASR_MODEL (default small) — base garbles Hindi

        print("[orchestrator] mic mode — headphones recommended (half-duplex).\n"
              "  Speak; ~0.25s when you pause, the agent answers. Ctrl+C to exit.", flush=True)
        greeting = _GREETINGS.get(self.language, _GREETINGS["en"])
        self.reply(greeting)  # instant via prewarmed phrase cache

        buf = []
        in_speech = False
        try:
            mic.start()
            while True:
                frame = mic.read()
                ev = vad.update(frame)
                if ev == "START" and not in_speech:
                    in_speech = True
                    buf = [frame]
                    print("   … listening", flush=True)
                elif in_speech:
                    buf.append(frame)
                    if len(buf) > SAMPLE_LIMIT:
                        buf = buf[-SAMPLE_LIMIT:]
                    if ev == "END":
                        in_speech = False
                        pcm = np.concatenate(buf)
                        buf = []
                        t0 = time.perf_counter()
                        text = asr.transcribe(pcm, self.language)
                        asr_ms = (time.perf_counter() - t0) * 1000
                        print(f'   heard ({len(pcm)/16000:.1f}s, ASR {asr_ms:.0f}ms): "{text}"', flush=True)
                        if text:
                            out = self.reply(text, mute_cb=lambda m: setattr(mic, "muted", m))
                            src = out.get("source", "brain")
                            first = out.get("tts_first_audio_ms")
                            print(f"   ↳ [{src}] reply: {out.get('reply','')!r}"
                                  + (f" · first audio {first:.0f}ms" if first else "")
                                  + (f" · closes={out.get('closed')}" if out.get('closed') else ""),
                                  flush=True)
                            if out.get("closed"):
                                self.brain.end_session()
                                print("[orchestrator] session ended.", flush=True)
        except KeyboardInterrupt:
            pass
        finally:
            mic.stop()

    def close(self):
        if self._out:
            self._out.stop()
            self._out.close()
            self._out = None


SAMPLE_LIMIT = 16000 * 15  # cap utterance at 15s
