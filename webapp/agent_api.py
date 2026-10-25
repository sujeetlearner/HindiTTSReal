# Voice-agent HTTP API (web sessions of the Orchestrator architecture).
#
# Attaches to webapp/app.py as a Blueprint; one server process serves both the
# plain TTS demo (/) and the agent UI (/agent).
#
# AGENT PROFILES — any kind of phone agent, defined entirely from the frontend:
# a profile bundles {name, persona (agent first name), business, language,
# speaker, brain, model, greeting, instructions/policy}. Greeting templates may
# use {agent} and {business} placeholders (auto-replaced at call time).
#
#   GET    /agent                    frontend (templates/agent.html)
#   GET    /agent/profiles           {"profiles":[...]}
#   POST   /agent/profiles           create / update (with "id") a profile
#   GET    /agent/profiles/<pid>
#   DELETE /agent/profiles/<pid>
#   POST   /agent/session/start      {profile_id} or inline overrides
#                                  -> {session_id, greeting, ...}
#   GET    /agent/session/<id>/greeting.pcm   -> raw int16 PCM 24k (cached)
#   POST   /agent/session/<id>/say   form {text}|file{audio} -> chunked PCM +
#                                  '##AGTF1##' + b64(json) footer (reply text,
#                                  heard transcript, turn stats).
#   POST   /agent/session/<id>/end   free the session
#
# brain: 'ollama' (local LLM, OLLAMA_URL) | 'canned' (playbook, no LLM).
import base64
import json
import os
import re
import sys
import threading
import time
import urllib.parse
import uuid

import numpy as np
from flask import Blueprint, Response, jsonify, render_template, request

# agent/* modules (orchestrator, brain, asr) live one level up from webapp/
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "agent"))

# Skip the heavyweight default greeting prewarm inside Orchestrator.__init__;
# sessions prewarm only their own configured greeting at /start.
os.environ.setdefault("XTTS_NO_PREWARM", "1")

agent_bp = Blueprint("agent", __name__)

_SESSIONS: dict = {}
_SESS_LOCK = threading.Lock()
_ASR = None

# per-turn latency samples for the /agent/latency dashboard (p50/p95/p99 on
# every stage — the tail, not the median, is what callers feel)
_TURN_METRICS: list = []          # dicts: one per turn, client fields merged
_METRICS_LOCK = threading.Lock()
_METRICS_MAX = 400

# stages reported on /agent/latency (name -> stats key); client_* rows are
# merged in later by the /agent/session/<sid>/timing beacon
_STAGES = ("tts_first", "brain_first", "wall", "gaps_p95", "stt",
           "llm_ttft", "decision", "tts_req", "first_pcm", "phrase1",
           "filler_s", "client_e2e", "client_prebuffer",
           "client_req_to_first")


def _record_turn(stats: dict, sess: dict | None = None):
    if not stats:
        return
    gaps = stats.get("chunk_gaps_ms_p50_p95_max") or (None, None, None)
    row = {"source": stats.get("source"),
           "turn_id": stats.get("turn_id"),
           "tts_first": stats.get("tts_first_audio_ms"),
           "brain_first": stats.get("brain_first_token_ms"),
           "wall": stats.get("wall_ms") if stats.get("wall_ms") is not None
           else (round(stats["wall_s"] * 1000)
                 if stats.get("wall_s") is not None else None),
           "gaps_p95": gaps[1],
           "stt": stats.get("stt_ms"),
           "llm_ttft": stats.get("llm_ttft_ms"),
           "decision": stats.get("decision_ms"),
           "tts_req": stats.get("tts_req_ms"),
           "first_pcm": stats.get("first_pcm_ms"),
           "phrase1": stats.get("ack_ms"),
           "filler_s": stats.get("filler_s")}
    if sess is not None:
        row["turn"] = sess.get("turns")
        with _METRICS_LOCK:
            _TURN_METRICS.append(row)
            del _TURN_METRICS[:-_METRICS_MAX]
            sess["_last_row"] = row     # beacon target (same dict object)
        return
    with _METRICS_LOCK:
        _TURN_METRICS.append(row)
        del _TURN_METRICS[:-_METRICS_MAX]


@agent_bp.route("/agent/session/<sid>/timing", methods=["POST"])
def session_timing(sid):
    """Beacon from the browser AFTER audio starts playing (client clock):
    the only place the true speech-end -> audible-reply and prebuffer delays
    are measurable. Merged into the turn's metric row when it is still
    resident in the window."""
    s = _sess(sid)
    body = request.get_json(force=True, silent=True) or {}
    if not s:
        return jsonify({"ok": False, "error": "no such session"}), 404
    with _METRICS_LOCK:
        row = s.get("_last_row")
        if row is not None and body.get("turn") in (None, row.get("turn")):
            for src_key, dst in (("e2e_ms", "client_e2e"),
                                 ("prebuffer_ms", "client_prebuffer"),
                                 ("req_to_first_ms", "client_req_to_first"),
                                 ("barge_n", "barge_n")):
                v = body.get(src_key)
                if isinstance(v, (int, float)):
                    row[dst] = round(v)
    return jsonify({"ok": True})


@agent_bp.route("/agent/latency")
def agent_latency():
    def pct(vals, p):
        vals = sorted(v for v in vals if v is not None)
        if not vals:
            return None
        i = min(len(vals) - 1, max(0, int(round((p / 100) * (len(vals) - 1)))))
        return round(vals[i])

    with _METRICS_LOCK:
        rows = list(_TURN_METRICS)
        out = {"turns": len(rows), "n": {}}
    for stage in _STAGES:
        vals = [r.get(stage) for r in rows]
        out["n"][stage] = {"p50": pct(vals, 50), "p95": pct(vals, 95),
                           "p99": pct(vals, 99)}
    by_src: dict[str, int] = {}
    for r in rows:
        by_src[r["source"] or "brain"] = by_src.get(r["source"] or "brain", 0) + 1
    out["sources"] = by_src
    # browser-reported barge-ins (mic cut the agent off) — echo/self-trigger
    # diagnosis needs this count next to the latency percentiles
    out["barge_total"] = sum(int(r.get("barge_n") or 0) for r in rows)
    return jsonify(out)
_ASR_LOCK = threading.Lock()
_MAX_SESSIONS = 8
# India deployment: the product speaks Hindi and English only
AGENT_LANGS = ["hi", "en"]

_PROFILES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "agent_profiles.json")
_PROFILES_LOCK = threading.Lock()


# ---- profile store ----------------------------------------------------------
def _load_profiles() -> dict:
    try:
        with open(_PROFILES_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_profiles(d: dict):
    tmp = _PROFILES_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    os.replace(tmp, _PROFILES_PATH)


def _seed_profiles():
    if os.path.exists(_PROFILES_PATH):
        return
    _save_profiles({
        "hotel_front_desk": {
            "id": "hotel_front_desk", "name": "Hotel front desk",
            "persona": "Riya", "business": "Royal Heritage Hotel",
            "language": "hi", "speaker": "Claribel Dervla", "brain": "ollama",
            "model": "qwen3:1.7b",
            "greeting": ("नमस्ते! रॉयल हेरिटेज होटल में आपका स्वागत है। मैं "
                         "{agent} बोल रही हूँ। मैं आपकी क्या मदद कर सकती हूँ?"),
            "instructions": (
                "आप रॉयल हेरिटेज होटल की फ्रंट डेस्क एजेंट रिया हैं। चेक-इन "
                "दोपहर 12 बजे, चेक-आउट सुबह 11 बजे। चेक-इन से 24 घंटे पहले तक "
                "मुफ़्त कैंसिलेशन। जो काम नहीं कर सकतीं, उसके लिए विनम्रता से "
                "मना करें।"),
            "rooms": [
                {"id": "deluxe", "hi": "डीलक्स गार्डन व्यू",
                 "en": "Deluxe garden view", "price": 2500},
                {"id": "family", "hi": "फैमिली सूट", "en": "Family suite",
                 "price": 4000},
                {"id": "executive", "hi": "एक्ज़ीक्यूटिव सूट",
                 "en": "Executive suite", "price": 6000},
            ],
            "created": time.time(), "updated": time.time(),
        },
    })


_seed_profiles()


def _warm_llm_async(model: str | None = None):
    """Ping the LLM once (1 token) in the background so the next first turn
    pays ~100ms instead of a multi-second cold load."""
    def warm():
        import requests
        from brain import OllamaBrain
        m = model or OllamaBrain._autodetect()
        try:
            requests.post(f"{os.environ.get('OLLAMA_URL', 'http://127.0.0.1:11434')}/api/chat",
                          json={"model": m, "messages": [{"role": "user", "content": "hi"}],
                                "stream": False, "keep_alive": "30m",
                                "options": {"num_predict": 1}},
                          timeout=180)
            print(f"[agent] LLM {m} preloaded (call 1 is warm)", flush=True)
        except Exception as e:
            print(f"[agent] LLM preload skipped ({e!r})", flush=True)
    threading.Thread(target=warm, daemon=True).start()


_preload_llm = _warm_llm_async  # legacy alias (boot-time preload)
_preload_llm()


def _default_instructions(business: str, name: str) -> str:
    who = f"the phone agent {name}" if name else "the phone agent"
    biz = f" working for {business}" if business else ""
    return (
        f"You are {who}{biz}. Understand what the caller wants and help them "
        "step by step: confirm the important details, then clearly say what "
        "has been arranged. Keep every reply to 1-2 short sentences. If asked "
        "about something you cannot do, politely redirect to what you can do. "
        "When the caller is done or says goodbye, thank them and end with "
        "[HANGUP].")


def _default_greeting(lang: str, business: str, name: str) -> str:
    if lang == "hi":
        pre = f"मैं {business} की" if business else "मैं"
        return (f"नमस्ते! {pre} {name} बोल रही हूँ। "
                "मैं आपकी क्या मदद कर सकती हूँ?")
    if business:
        return (f"Hello! This is {name} from {business}. "
                "How can I help you today?")
    return f"Hello! This is {name}. How can I help you today?"


def _format_greeting(text: str, business: str, name: str) -> str:
    return (text or "").replace("{agent}", name).replace("{business}", business)


@agent_bp.route("/agent")
def agent_page():
    import app as engine
    return render_template("agent.html",
                           speakers=engine.SPEAKERS, languages=AGENT_LANGS)


# ---- profile CRUD -----------------------------------------------------------
_PROFILE_KEYS = ("name", "persona", "business", "language", "speaker",
                 "brain", "model", "greeting", "instructions", "known_names")


@agent_bp.route("/agent/profiles", methods=["GET"])
def profiles_list():
    d = _load_profiles()
    items = sorted(d.values(), key=lambda p: p.get("created", 0))
    return jsonify({"profiles": items})


@agent_bp.route("/agent/profiles", methods=["POST"])
def profiles_upsert():
    import app as engine
    body = request.get_json(force=True, silent=True) or {}
    pid = (body.get("id") or "").strip() or uuid.uuid4().hex[:8]
    if not (body.get("name") or "").strip():
        return jsonify({"error": "profile needs a name"}), 400
    lang = (body.get("language") or "hi")
    if lang not in AGENT_LANGS:
        return jsonify({"error": f"language '{lang}' not supported — agent calls are Hindi/English only"}), 400
    speaker = body.get("speaker") or engine.SPEAKERS[0]
    if speaker not in engine.SPEAKERS:
        return jsonify({"error": f"voice '{speaker}' is not a built-in speaker"}), 400
    d = _load_profiles()
    if pid not in d and body.get("id"):
        return jsonify({"error": f"profile '{pid}' not found"}), 404
    with _PROFILES_LOCK:
        d = _load_profiles()
        prev = d.get(pid, {})
        p = dict(prev)
        for k in _PROFILE_KEYS:
            v = body.get(k)
            if v is not None:
                p[k] = v
        p.update({"id": pid, "created": prev.get("created", time.time()),
                  "updated": time.time()})
        d[pid] = p
        _save_profiles(d)
    return jsonify(p)


@agent_bp.route("/agent/profiles/<pid>", methods=["GET"])
def profile_get(pid):
    p = _load_profiles().get(pid)
    if not p:
        return jsonify({"error": "not found"}), 404
    return jsonify(p)


@agent_bp.route("/agent/profiles/<pid>", methods=["DELETE"])
def profile_del(pid):
    with _PROFILES_LOCK:
        d = _load_profiles()
        if pid not in d:
            return jsonify({"error": "not found"}), 404
        d.pop(pid)
        _save_profiles(d)
    return jsonify({"deleted": pid})


# ---- call sessions ----------------------------------------------------------
def _sess(sid):
    with _SESS_LOCK:
        return _SESSIONS.get(sid)


def _asr():
    """Process-wide Whisper shared by web sessions (size: AGENT_ASR_MODEL, def small)."""
    global _ASR
    with _ASR_LOCK:
        if _ASR is None:
            from asr import ASR
            _ASR = ASR()
        return _ASR


def _start_orchestrator(cfg):
    from orchestrator import Orchestrator
    from brain import CannedBrain, OllamaBrain

    lang = (cfg.get("language") or "hi").split("-")[0]
    brain_mode = (cfg.get("brain") or "ollama").lower()
    instructions = cfg.get("instructions") or _default_instructions(
        (cfg.get("business") or "").strip(), cfg.get("persona") or "")
    if brain_mode == "canned":
        brain = CannedBrain(language=lang)
    else:
        brain = OllamaBrain(language=lang, instructions=instructions,
                            model=cfg.get("model") or None,
                            rooms=cfg.get("rooms") or None)
    persist = f"/tmp/agent_sess_{cfg['sid']}.jsonl"
    orch = Orchestrator(instructions=instructions, language=lang,
                        speaker=cfg.get("speaker") or None,
                        speaker_wav=cfg.get("speaker_wav") or None,
                        brain=brain, play=False, persist=persist)
    return orch, lang, instructions


@agent_bp.route("/agent/session/start", methods=["POST"])
def session_start():
    import app as engine
    body = request.get_json(force=True, silent=True) or {}
    with _SESS_LOCK:
        if len(_SESSIONS) >= _MAX_SESSIONS:
            return jsonify({"error": "too many active sessions; end one first"}), 429
    # resolve: inline overrides > saved profile > generic defaults
    prof = {}
    if (body.get("profile_id") or "").strip():
        prof = _load_profiles().get(body["profile_id"].strip())
        if not prof:
            return jsonify({"error": "profile not found"}), 404
    cfg = {}
    for k in _PROFILE_KEYS:
        cfg[k] = (body.get(k) if body.get(k) is not None
                  else prof.get(k)) or ""
    cfg["model"] = cfg["model"] or (body.get("model") if body.get("model") else None) \
        or (prof.get("model") if prof.get("model") else None)
    engine_lang = (cfg["language"] or "hi").split("-")[0]
    if engine_lang not in AGENT_LANGS:
        return jsonify({"error": "agent calls are Hindi/English only"}), 400
    speaker = cfg["speaker"] or engine.SPEAKERS[0]
    if speaker not in engine.SPEAKERS:
        return jsonify({"error": f"voice '{speaker}' is not a built-in speaker"}), 400

    sid = uuid.uuid4().hex[:12]
    cfg["sid"] = sid
    name = cfg["persona"] or "Agent"
    business = cfg["business"].strip()
    t0 = time.perf_counter()
    try:
        orch, lang, instructions = _start_orchestrator(cfg)
    except Exception as e:
        return jsonify({"error": f"failed to start agent: {e!r}"}), 500
    greeting = _format_greeting(cfg["greeting"], business, name).strip() \
        or _default_greeting(lang, business, name)
    # Bake greeting + the default hold phrase in BOTH languages (hi + en):
    # the 'please be on the line' audio must exist before the 800ms
    # threshold can fire — cached on disk after the first ever synthesis,
    # never synthesized on the critical path of a turn.
    try:
        from orchestrator import HOLD_PHRASE
        pairs = [(greeting, lang)] + [(t, l) for l, t in HOLD_PHRASE.items()]
        print(f"[start] prewarm: greeting={greeting[:24]!r} lang={lang} "
              f"+ hold(hi,en)", flush=True)
        orch.voice.prewarm(pairs)
    except Exception as _e:
        print(f"[start] prewarm skipped: {_e!r}", flush=True)
    if cfg["brain"] == "ollama":
        _warm_llm_async(cfg.get("model") or None)
    # session name vocabulary: profile-declared names + names learned from
    # the caller; fed to whisper's initial_prompt on later turns (a spelling
    # bias, never an auto-replace) and never shared across sessions
    known = body.get("known_names") or prof.get("known_names") or []
    if not isinstance(known, list):
        known = []
    name_vocab = [str(n).strip() for n in known if str(n).strip()][:8]
    sess = {"sid": sid, "cfg": {k: v for k, v in cfg.items() if k != "sid"},
            "profile_id": prof.get("id"), "orch": orch, "lang": lang,
            "greeting": greeting, "name_vocab": name_vocab,
            "start_ms": round((time.perf_counter() - t0) * 1000),
            "created": time.time(), "closed": False, "turns": 0}
    with _SESS_LOCK:
        _SESSIONS[sid] = sess
    # effective structured-JSON mode + model in the log (brief #8: the mode
    # must be observable from server logs, not just source code)
    print(f"[session] {sid} lang={lang} brain={(cfg.get('brain') or 'ollama')} "
          f"AGENT_STRUCT={os.environ.get('AGENT_STRUCT', '1')!r} "
          f"structured={getattr(orch.brain, 'structured', None)} "
          f"model={getattr(orch.brain, 'model', None)} "
          f"speaker={speaker} start_ms={sess['start_ms']}", flush=True)
    return jsonify({"session_id": sid, "greeting": greeting,
                    "policy": bool(instructions), "start_ms": sess["start_ms"],
                    "language": lang, "profile_id": prof.get("id")})


@agent_bp.route("/agent/session/<sid>/greeting.pcm", methods=["GET"])
def session_greeting(sid):
    s = _sess(sid)
    if not s:
        return jsonify({"error": "no such session"}), 404
    pcm = s["orch"].voice.lookup(s["greeting"], s["lang"])
    if pcm is None:  # not baked yet -> generate on the spot
        chunks = [c for c in s["orch"].voice.stream(s["greeting"], s["lang"],
                                                   chunk_size=12)]
        pcm = np.concatenate(chunks)
        try:
            s["orch"].voice.store(s["greeting"], s["lang"], pcm)
        except Exception:
            pass
    resp = Response(pcm.astype(np.int16).tobytes(),
                    content_type="application/octet-stream")
    resp.headers["X-Greeting"] = urllib.parse.quote(s["greeting"])
    resp.headers["X-Session"] = sid
    return resp


def _to16k(pcm: np.ndarray, sr: int) -> np.ndarray:
    """Anti-aliased resample to 16k — naive decimation mangles any rate whose
    ratio isn't an exact integer (24k -> step 2 = 12k chipmunk audio)."""
    if sr == 16000:
        return pcm
    x = pcm.astype(np.float32)
    try:
        import math
        from scipy.signal import resample_poly
        g = math.gcd(int(sr), 16000)
        return resample_poly(x, 16000 // g, sr // g).astype(np.int16)
    except Exception:
        n = int(round(len(x) * 16000 / sr))
        idx = np.linspace(0, max(1, len(x) - 1), n)
        return np.interp(idx, np.arange(len(x)), x).astype(np.int16)


def _transcript_usable(text: str) -> bool:
    """Final firewall before the Brain: whisper sometimes returns IPA/symbol
    junk ('ʕ ʔ') or a foreign-language hallucination that passes the loop
    filters. A real hi/en utterance has a Devanagari char or a proper Latin
    word — everything else is noise."""
    if not text:
        return False
    if any("\u0900" <= c <= "\u097F" for c in text):
        return True
    return bool(re.search(r"[A-Za-z]{2,}", text))


def _audio_decode(file_bytes: bytes):
    """Browser wav (any rate) -> true 16k mono int16 PCM. Runs synchronously
    in the request (10-50ms) so a corrupt file still returns 400 before the
    streaming response starts. The SLOW part (Whisper) moved into `_stt_pre`,
    which reply_events runs in its brain thread while the response streams."""
    import io
    import soundfile as sf
    ast, sr = sf.read(io.BytesIO(file_bytes), dtype="int16", always_2d=True)
    pcm = _to16k(ast[:, 0], int(sr))
    return pcm, int(sr)


def _stt_pre(sess: dict, pcm: np.ndarray, sr: int):
    """pre= closure for reply_events: Whisper + firewall + language switch,
    executed in the BRAIN thread so the HTTP response streams immediately.
    Returns (text, lang, stt_ms); empty text ends the turn in silence
    (source='stt_unusable' in stats) — no repeat/apology phrase, per the
    caller's explicit request."""
    def pre():
        _t = time.perf_counter()
        text, lang = _asr().transcribe_auto(pcm, sess["lang"],
                                            name_vocab=sess.get("name_vocab"))
        raw = text  # pre-firewall record: shows whether junk died in ASR or here
        if not _transcript_usable(text):  # 'ʕ ʔ' / IPA / foreign-junk -> silence
            text = ""
        stt_ms = (time.perf_counter() - _t) * 1000
        print(f"[asr] stt={stt_ms:.0f}ms in_sr={sr} samples={len(pcm)} "
              f"detected={lang!r} raw={raw[:48]!r} text={text[:48]!r}",
              flush=True)
        if text:
            _switch_language(sess, lang)
        return text, (lang if text else sess["lang"]), stt_ms
    return pre


_RH_FUNC = re.compile(
    r"\b(mujhe|mera|meri|kya|hai|hain|nahi|nahin|karo|kare|karne|kaise|aap|tum|"
    r"apna|apni|karna|krna|chahiye|liye|naam|batao|dijiye|kripya|thik|theek|"
    r"namaste|namaskar|haan|ji)\b", re.IGNORECASE)
_RH_EXTRA = re.compile(
    r"\b(book|booking|cancel|confirm|door|nhi|kr|krna|kya|nah)\b", re.IGNORECASE)


_EN_STOP = re.compile(
    r"\b(the|is|are|was|were|can|could|would|should|you|your|i|we|my|me|"
    r"what|which|where|when|how|please|want|need|have|has|does|to|for|"
    r"of|and|any|available|sorry|hello|understand|not|this|that|there|"
    r"with|from|about|just|tell|give)\b", re.IGNORECASE)


def _text_language(text: str, base_lang: str) -> str:
    """Typed input language: Devanagari / romanized Hindi -> 'hi', a clear
    English sentence -> 'en' (so the Brain + voice mirror the caller)."""
    if not text:
        return base_lang
    dev = sum(1 for c in text if "\u0900" <= c <= "\u097F")
    if dev >= max(2, len(text) // 4):
        return "hi"
    func = len(_RH_FUNC.findall(text))
    if func >= 1 and func + len(_RH_EXTRA.findall(text)) >= 3:
        return "hi"
    if func or _RH_EXTRA.findall(text):
        return "hi"      # romanized Hindi markers win over English keywords
    latin = len(re.findall(r"[A-Za-z]{2,}", text))
    en_hits = len({m.lower() for m in _EN_STOP.findall(text)})
    if latin >= 4 and en_hits >= 2:
        return "en"
    return base_lang


def _switch_language(sess, lang: str):
    """Per-turn language (ASR-detected): Brain + TTS follow the caller.
    Hard whitelist — a whisper misdetect ('ko' for a short Hindi clip) must
    never flip the whole session into Korean."""
    if lang in ("hi", "en") and lang != sess["lang"]:
        orch = sess["orch"]
        sess["lang"] = lang
        orch.language = lang
        if hasattr(orch.brain, "language"):
            orch.brain.language = lang


# NOTE: the former `_TRY_AGAIN` "please repeat" phrases were REMOVED by the
# caller's request — an unusable mic transcript now ends the turn in silence
# (orchestrator reply_events -> source='stt_unusable'), never repeated audio.


def _say_response(sess, user_text: str | None, transcript: str | None = None,
                  pre=None, pre_extra_wait_ms: float = 0.0) -> Response:
    """Streaming chunked-PCM response around reply_events.

    `user_text=None` + `pre`: voice turn — STT runs inside the pipeline,
    the footer carries the transcript (the header cannot: it is fixed
    before the stream starts); an unusable transcript produces NO audio.
    `sess['busy']` is held until the stream actually finishes (gen finally),
    not just until the Response object is built."""
    orch = sess["orch"]
    quote = urllib.parse.quote
    # turn id: stable for the whole request — every log line, the stats
    # dict, the footer and the metric row carry it (per-turn trace, brief #1)
    tid = f"{sess['turns']:03d}.{sess['sid'][:4]}"
    st0 = getattr(orch.brain, "state", None)
    state_before = dict(st0.as_dict()) if st0 is not None else {}
    if state_before.get("name"):
        state_before["name"] = state_before["name"][:1] + "***"
    print(f"[turn] {tid} begin src={'voice' if pre is not None else 'text'} "
          f"lang={sess['lang']} user={str(user_text or '')[:40]!r}",
          flush=True)

    def gen():
        try:
            stats = {}
            n_pcm = 0
            _t0 = time.perf_counter()
            try:
                for kind, payload in orch.reply_events(
                        user_text, pre=pre,
                        pre_extra_wait_ms=pre_extra_wait_ms, turn_id=tid):
                    if kind == "pcm":
                        n_pcm += 1
                        yield payload.astype(np.int16).tobytes()
                    elif kind == "done":
                        stats = payload or {}
            except GeneratorExit:
                # client aborted the fetch (barge-in): keep metrics, then re-raise
                print(f"[turn] {tid} barge-cancel pcm={n_pcm} "
                      f"wall={int((time.perf_counter() - _t0) * 1000)}ms",
                      flush=True)
                _record_turn({"source": "barge_in_cancelled", "turn_id": tid,
                              "wall_ms": int((time.perf_counter() - _t0) * 1000)},
                             sess)
                raise
            stats["wall_ms"] = int((time.perf_counter() - _t0) * 1000)
            _record_turn(stats, sess)
            st = getattr(orch.brain, "state", None)
            stj = st.as_dict() if st is not None else {}
            if stj.get("name"):
                stj["name"] = stj["name"][:1] + "***"   # PII redacted by default
            # learn the captured name so the next transcription is biased toward
            # its spelling (hint only — the raw transcript is never overwritten)
            if st is not None and getattr(st, "name", None):
                vocab = sess.setdefault("name_vocab", [])
                if st.name not in vocab:
                    vocab.append(st.name)
                    del vocab[:-8]
            if stats and os.environ.get("AGENT_TURN_LOG", "1") == "1":
                print(f"[turn] {tid} done intent={getattr(orch.brain, 'last_intent', None)} "
                      f"src={stats.get('source')} "
                      f"stt={stats.get('stt_ms')}ms "
                      f"ack={stats.get('ack_ms')}ms "
                      f"filler_n={stats.get('filler_n')} "
                      f"llm_ttft={stats.get('llm_ttft_ms')}ms "
                      f"decision={stats.get('decision_ms')}ms "
                      f"brain_token={stats.get('brain_first_token_ms')}ms "
                      f"brain_done={stats.get('brain_done_ms')}ms "
                      f"tts_req={stats.get('tts_req_ms')}ms "
                      f"tts_first={stats.get('tts_first_audio_ms')}ms "
                      f"first_pcm={stats.get('first_pcm_ms')}ms "
                      f"gaps={stats.get('chunk_gaps_ms_p50_p95_max')} "
                      f"wall={stats.get('wall_ms')}ms "
                      f"state_before={state_before} state_after={stj} "
                      f"user={str(user_text or stats.get('transcript') or '')[:40]!r} "
                      f"reply={str(stats.get('reply'))[:80]!r} "
                      f"raw={str(stats.get('raw'))[:110]!r}",
                      flush=True)
            foot = {
                # voice turns: transcript arrives HERE (header was empty) —
                # the UI renders the user's bubble from the footer instead
                "transcript": (transcript if transcript is not None
                               else stats.get("transcript") or ""),
                "reply": stats.get("reply") or "",
                "lang": sess["lang"], "source": stats.get("source"),
                "intent": stats.get("intent"),
                "state": stj,                    # post-turn state (name redacted)
                "raw": str(stats.get("raw") or "")[:240],  # pre-TTS brain text
                "closed": bool(stats.get("closed")),
                "brain_first_token_ms": stats.get("brain_first_token_ms"),
                "tts_first_audio_ms": stats.get("tts_first_audio_ms"),
                "gaps": stats.get("chunk_gaps_ms_p50_p95_max"),
                "stt_ms": stats.get("stt_ms"),
                "llm_ttft_ms": stats.get("llm_ttft_ms"),
                "decision_ms": stats.get("decision_ms"),
                "tts_req_ms": stats.get("tts_req_ms"),
                "first_pcm_ms": stats.get("first_pcm_ms"),
                "ack_ms": stats.get("ack_ms"),
                "filler_s": stats.get("filler_s"),
                "filler_n": stats.get("filler_n"),
                "turn_id": stats.get("turn_id") or tid,
                "wall_ms": stats.get("wall_ms"),
                "turn": sess["turns"],
            }
            sess["turns"] += 1
            sess["last"] = foot
            if foot["closed"]:
                sess["closed"] = True
            b = json.dumps(foot, ensure_ascii=False).encode("utf-8")
            yield b"##AGTF1##" + base64.urlsafe_b64encode(b)
        finally:
            # released only when the stream is truly done (or aborted) — a
            # second /say during the answer still gets the 429
            sess["busy"] = False

    resp = Response(gen(), content_type="application/octet-stream")
    resp.headers["X-Transcript"] = quote(transcript or "")
    resp.headers["X-Session"] = sess["sid"]
    resp.headers["Cache-Control"] = "no-store"
    return resp


@agent_bp.route("/agent/session/<sid>/say", methods=["POST"])
def session_say(sid):
    s = _sess(sid)
    if not s:
        return jsonify({"error": "no such session"}), 404
    if s["closed"]:
        return jsonify({"error": "session already ended; restart the call"}), 409
    if s.get("busy"):  # one turn at a time; the orchestrator state is not reentrant
        return jsonify({"error": "the agent is still answering — wait for it to finish"}), 429
    s["busy"] = True
    streamed = False   # busy is released in _say_response's gen finally
    try:
        if request.form.get("text"):
            text = request.form["text"].strip()
            lang = _text_language(text, s["lang"])
            _switch_language(s, lang)
            streamed = True
            return _say_response(s, text, transcript=text)
        if request.files.get("audio"):
            try:
                pcm, sr = _audio_decode(request.files["audio"].read())
            except Exception as e:
                return jsonify({"error": f"audio decode failed: {e!r}"}), 400
            # Whisper runs INSIDE the response; unusable speech -> silent
            # turn (stats.source='stt_unusable'), never a repeat phrase.
            streamed = True
            return _say_response(
                s, None, pre=_stt_pre(s, pcm, sr),
                pre_extra_wait_ms=1200.0)
        return jsonify({"error": "no text or audio provided"}), 400
    finally:
        if not streamed:
            s["busy"] = False


@agent_bp.route("/agent/session/<sid>/end", methods=["POST"])
def session_end(sid):
    s = _sess(sid)
    if not s:
        return jsonify({"error": "no such session"}), 404
    try:
        s["orch"].brain.end_session()
        s["orch"].close()
    except Exception:
        pass
    with _SESS_LOCK:
        _SESSIONS.pop(sid, None)
    return jsonify({"ended": True})


@agent_bp.route("/agent/session/<sid>/status", methods=["GET"])
def session_status(sid):
    s = _sess(sid)
    if not s:
        return jsonify({"error": "no such session"}), 404
    return jsonify({"session_id": sid, "turns": s["turns"], "closed": s["closed"],
                    "language": s["lang"], "greeting": s["greeting"],
                    "profile_id": s.get("profile_id"),
                    "cfg": {k: v for k, v in s["cfg"].items() if k != "sid"}})
