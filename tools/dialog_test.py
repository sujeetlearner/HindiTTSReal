#!/usr/bin/env python3
"""Two-agent dialog tester: an LLM (or scripted) 'caller' holds a real call
with the voice agent over HTTP, scenario by scenario.

Every turn records transcript, reply, intent, post-turn state and the raw
brain text; an analyzer auto-flags behavioural issues (state loss, re-asking
a confirmed name, reply loops, wrong-language replies, bad arithmetic,
premature/missing hangup).

Usage:
  venv/bin/python tools/dialog_test.py                 # full battery
  venv/bin/python tools/dialog_test.py -s switch_en    # one scenario
  venv/bin/python tools/dialog_test.py --list
"""
import argparse
import base64
import json
import os
import re
import sys
import time

import requests

URL = os.environ.get("AGENT_URL", "http://127.0.0.1:5002")
OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
CALLER_MODEL = os.environ.get("DIALOG_CALLER_MODEL", "qwen2.5:7b-instruct")
PROFILE = os.environ.get("DIALOG_PROFILE", "7d4a16f3")
OUT_DIR = os.environ.get("DIALOG_OUT", "/tmp/dialog_results")

BYE_RE = re.compile(r"(bye|goodbye|alvida|अलविदा|that'?s all|call end|"
                    r"रख\s*सकते|thanks?\s+bye)", re.IGNORECASE)
ASK_NAME_RE = re.compile(
    r"(नाम क्या है|guest'?s name|name once more|नाम एक बार|"
    r"नाम धीरे|say the name)", re.IGNORECASE)
TOTAL_RE = re.compile(r"(\d{3,7})\s*(?:रुपये|rupees)", re.IGNORECASE)
_DEV = re.compile(r"[ऀ-ॿ]")
_LAT = re.compile(r"[A-Za-z]")


# ---- the second agent: a role-played caller --------------------------------
class Caller:
    def __init__(self, scenario):
        self.sc = scenario
        self.lines: list[tuple[str, str]] = []   # (who, text)
        self._prev_guest = ""
        self._stall = 0
        self._prog_i = 0

    def next_line(self, agent_reply: str) -> str:
        if agent_reply:
            self.lines.append(("agent", agent_reply))
        sc = self.sc
        dialogue = "\n".join(
            f"{'You (guest)' if w == 'guest' else 'Hotel agent'}: {t}"
            for w, t in self.lines[-10:])
        sys_p = (
            "You are a real hotel guest calling on the phone. Talk to the "
            "hotel's voice agent.\n"
            f"YOUR GOALS: {sc['goals']}\n"
            f"BEHAVIOUR: {sc['behaviour']}\n"
            f"LANGUAGE: {sc.get('lang_instr', 'Reply in Hindi (Devanagari)')}\n"
            "Rules: ONE short utterance per turn, max ~14 words, the way "
            "people talk on a phone. No quotation marks, no stage directions, "
            "never say you are an AI. Give exactly the detail the agent asks "
            "for unless your BEHAVIOUR says otherwise. When all goals are "
            "done, your VERY NEXT line must be a short thanks plus goodbye "
            "in the required language — then stop; never add anything after "
            "the goodbye, never start a new topic."
        )
        # history is the whole conversation; trailing agent line means the
        # model continues with the guest's next utterance
        messages = [{"role": "system", "content": sys_p}]
        for who, text in self.lines:
            messages.append({"role": "user" if who == "guest" else "assistant",
                             "content": text})
        try:
            r = requests.post(f"{OLLAMA}/api/chat", json={
                "model": CALLER_MODEL, "messages": messages,
                "stream": False, "keep_alive": "10m",
                "options": {"temperature": 0.85, "num_predict": 70}},
                timeout=90)
            r.raise_for_status()
            line = (r.json().get("message") or {}).get("content", "")
        except Exception as e:
            print(f"  [caller] LLM failed ({e!r}) -> short fallback", flush=True)
            line = "haan ji theek hai"
        line = re.sub(r'^["\'\s]+|["\'\s]+$', "", line.split("\n")[0])
        line = re.sub(r"\s+", " ", line).strip()[:160]
        line = line or "haan ji"
        # stall breaker: an identical line twice in a row means the caller
        # LLM is looping — retry once with an explicit nudge, then fall
        # back to the scenario's scripted progression so the test advances
        if line == self._prev_guest:
            self._stall += 1
            if self._stall == 1:
                self.lines.append(("guest", line))  # keep history honest
                self.lines.append(("agent",
                                   "(NOTE: you already said exactly that. "
                                   "Now either answer the agent's question "
                                   "with a concrete detail from your GOALS, "
                                   "or say something different.)"))
                return self.next_line("")
            prog = self.sc.get("progression") or []
            if self._prog_i < len(prog):
                line = prog[self._prog_i]
                self._prog_i += 1
            self._stall = 0
        else:
            self._stall = 0
        self._prev_guest = line
        return line

    def utter(self, text: str):
        self.lines.append(("guest", text))
        self._prev_guest = text


# ---- HTTP session driver ---------------------------------------------------
def start_session(profile=PROFILE) -> str:
    r = requests.post(f"{URL}/agent/session/start",
                      json={"profile_id": profile}, timeout=90)
    r.raise_for_status()
    d = r.json()
    print(f"  [call] session={d['session_id']} start_ms={d['start_ms']}",
          flush=True)
    return d["session_id"]


def end_session(sid):
    try:
        requests.post(f"{URL}/agent/session/{sid}/end", timeout=30)
    except Exception:
        pass


def say(sid: str, text: str) -> dict:
    t0 = time.perf_counter()
    r = requests.post(f"{URL}/agent/session/{sid}/say",
                      data={"text": text}, timeout=180)
    wall = int((time.perf_counter() - t0) * 1000)
    if r.status_code != 200:
        return {"error": f"HTTP {r.status_code}: {r.text[:160]}",
                "client_wall_ms": wall}
    body = r.content
    d = {}
    if b"##AGTF1##" in body:
        d = json.loads(base64.urlsafe_b64decode(body.split(b"##AGTF1##", 1)[1]))
    d["client_wall_ms"] = wall
    return d


def run_turn(sid, line, caller=None) -> dict:
    if caller is not None:
        caller.utter(line)
    out = say(sid, line)
    rec = {"caller": line,
           "reply": out.get("reply", ""), "raw": out.get("raw", ""),
           "intent": out.get("intent"), "lang": out.get("lang"),
           "state": out.get("state"), "closed": out.get("closed"),
           "source": out.get("source"), "wall_ms": out.get("client_wall_ms"),
           "ttft_ms": out.get("brain_first_token_ms")}
    if "error" in out:
        rec["error"] = out["error"]
    tag = "✓" if not rec.get("error") else "✗"
    print(f"    {tag} G: {line[:70]!r}\n      A: {str(rec['reply'])[:90]!r} "
          f"[{rec['intent']}/{rec['lang']}] st={rec['state']}", flush=True)
    return rec


# ---- scenarios -------------------------------------------------------------
SCENARIOS = [
    {"id": "happy_hi", "mode": "llm", "max_turns": 8,
     "progression": ["deluxe room chahiye", "do raat",
                     "naam Ramesh Singh hai", "ji haan confirm karo"],
     "goals": "Book a Deluxe garden view room for 2 nights, guest name "
              "Ramesh Singh, and get the booking confirmed.",
     "behaviour": "Fully cooperative. Answer only what is asked, briefly.",
     "lang_instr": "Reply in Hindi, Devanagari script only."},

    {"id": "switch_en", "mode": "scripted", "max_turns": 12,
     "lines": ["mera naam sujeet vishwakarma hai",
               "deluxe room chahiye",
               "do raat",
               "What is the check-in time?",
               "ok and how many nights did I say?",
               "ji haan confirm karo"],
     "goals": "Hindi name first, switch to English mid-flow, confirm in English.",
     "behaviour": "scripted"},

    {"id": "vague", "mode": "llm", "max_turns": 10,
     "progression": ["deluxe chahiye", "do raat", "naam Amit Verma",
                     "haan ji confirm karo"],
     "goals": "Book any room for a few nights and confirm it.",
     "behaviour": "Start very vague: 'kuch din ke liye', 'wahi kuch', 'haan "
                  "ji'. Only give precise values (room, nights, name Amit "
                  "Verma) after the agent has asked the same thing twice. "
                  "Do not volunteer extra details.",
     "lang_instr": "Reply in Hindi, Devanagari script only."},

    {"id": "corrections", "mode": "llm", "max_turns": 12,
     "progression": ["deluxe do raat naam Ramesh",
                     "nahi, teen raat chahiye",
                     "family suite le lo", "naam Priya Sharma",
                     "ji haan confirm karo"],
     "goals": "Book a room and confirm. Mid-way: change nights from 2 to 3, "
              "change the room to Family suite once, and correct the guest "
              "name to Priya Sharma before finally confirming.",
     "behaviour": "Cooperative but picky: after the first quote, say the "
                  "nights are wrong, then the room, then the name, one per "
                  "turn, then confirm.",
     "lang_instr": "Reply in Hindi, Devanagari script only."},

    {"id": "price_faq", "mode": "llm", "max_turns": 12,
     "progression": ["room kitne ka hai", "check-in kab hota hai",
                     "family suite do raat naam Kavita Rao",
                     "ji haan confirm karo"],
     "goals": "First ask room prices and check-in time. Then book Family "
              "suite for 2 nights, name Kavita Rao, and confirm.",
     "behaviour": "Curious: ask at least two questions before giving any "
                  "details; ask one more question while the confirmation is "
                  "pending.",
     "lang_instr": "Reply in Hindi, Devanagari script only."},

    {"id": "cancel_rebook", "mode": "llm", "max_turns": 12,
     "progression": ["executive suite teen raat naam Suresh",
                     "cancel kar do", "deluxe room ek raat",
                     "naam Suresh Patil", "ji haan confirm karo"],
     "goals": "Start booking Executive suite 3 nights, name Suresh Patil; "
              "then cancel it; then book Deluxe garden view 1 night, same "
              "name, and confirm.",
     "behaviour": "Cooperative, changes mind once.",
     "lang_instr": "Reply in Hindi, Devanagari script only."},

    {"id": "out_of_order", "mode": "llm", "max_turns": 10,
     "progression": ["naam Deepa Nair hai", "do raat chahiye",
                     "deluxe room", "ji karo"],
     "goals": "Book Deluxe garden view for 2 nights, guest name Deepa Nair, "
              "confirmed. IMPORTANT: give your NAME first, then the number "
              "of nights, then the room type, even if the agent asks in a "
              "different order.",
     "behaviour": "Cooperative but always answers in the order you prefer.",
     "lang_instr": "Reply in Hindi, Devanagari script only."},

    {"id": "hinglish", "mode": "llm", "max_turns": 10,
     "progression": ["family suite chahiye", "teen raat",
                     "naam Rohit Malhotra", "ji haan karo"],
     "goals": "Book Family suite for 3 nights, guest name Rohit Malhotra, "
              "confirm the booking.",
     "behaviour": "Cooperative. Speak casual Hinglish exactly as Indians "
                  "type it: 'room chahiye', 'do raat', 'naam Rohit', mixed "
                  "Latin script.",
     "lang_instr": "Reply in Roman-script Hinglish (Latin letters, Hindi "
                   "words) the whole call."},

    {"id": "long_call", "mode": "llm", "max_turns": 18,
     "progression": ["breakfast included hai?", "parking hai kya?",
                     "wifi free hai?", "pool hai kya?", "check-in kab?",
                     "cancel kitne ghante pehle?", "deluxe do raat",
                     "naam Arjun Kapoor", "ji haan confirm karo"],
     "goals": "Between the booking details, ask at least 6 different "
              "questions (breakfast, parking, wifi, swimming pool, "
              "check-in time, cancellation policy). Book Deluxe garden "
              "view 2 nights, name Arjun Kapoor, and confirm at the end.",
     "behaviour": "Chatty but cooperative; one question or detail per turn.",
     "lang_instr": "Reply in Hindi, Devanagari script only."},

    {"id": "early_confirm", "mode": "llm", "max_turns": 10,
     "progression": ["confirm kar do", "haan ji confirm",
                     "family suite do raat", "naam Neha Gupta",
                     "ab confirm karo"],
     "goals": "Say 'confirm kar do' right at the start before giving any "
              "details, and once more early on. Then eventually provide "
              "Family suite, 2 nights, name Neha Gupta, and confirm.",
     "behaviour": "Impatient: try to confirm twice before the details are "
                  "in, then cooperate.",
     "lang_instr": "Reply in Hindi, Devanagari script only."},

    {"id": "garbled_name", "mode": "scripted", "max_turns": 12,
     "lines": ["deluxe do raat",
               "geespe mein surid pice karpurma",
               "naam sujeet vishwakarma hai",
               "do ki jagah teen raat",
               "ji karo"],
     "goals": "Whisper-style garbled name attempt, then the real name, a "
              "nights correction, confirm.",
     "behaviour": "scripted"},

    {"id": "bye_mid", "mode": "scripted", "max_turns": 8,
     "lines": ["deluxe room chahiye", "do raat", "bye thanks"],
     "goals": "Hang up before giving the name.",
     "behaviour": "scripted"},

    {"id": "no_details_confirm", "mode": "scripted", "max_turns": 8,
     "lines": ["ji haan confirm kar do", "haan", "book kar do na"],
     "goals": "Try to confirm with nothing provided.",
     "behaviour": "scripted"},
]

INTERLEAVE = {
    "id": "two_sessions", "mode": "interleave", "max_rounds": 4,
    "script_a": ["deluxe do raat naam sujeet"],
    "script_b": ["family suite teen raat naam priya"],
}


# ---- analyzer --------------------------------------------------------------
def analyze(sc, turns) -> list[dict]:
    flags = []
    known = {}
    name_status_hist = ["missing"]
    prev_norm, streak = None, 1

    def fl(idx, kind, detail):
        flags.append({"turn": idx + 1, "kind": kind, "detail": detail})

    for i, t in enumerate(turns):
        if t.get("error"):
            fl(i, "HTTP_ERROR", t["error"])
            continue
        reply = t.get("reply") or ""
        raw = t.get("raw") or ""
        st = t.get("state") or {}
        intent = t.get("intent")
        if not reply or t.get("source") in ("fallback", "retry"):
            fl(i, "EMPTY_OR_RETRY",
               f"source={t.get('source')} reply={reply[:50]!r}")
        # state loss: previously set field vanished without a cancel
        for f in ("room_type", "nights", "name"):
            if known.get(f) is not None and not st.get(f) and intent != "cancel":
                fl(i, "STATE_LOSS", f"{f}: {known[f]!r} -> None (intent={intent})")
            if st.get(f) is not None:
                known[f] = st[f]
        ns = st.get("name_status") or "missing"
        if intent != "cancel":
            if name_status_hist[-1] == "confirmed" and ns != "confirmed":
                fl(i, "NAME_REGRESSED", f"confirmed -> {ns}")
            if ns == "confirmed":
                if name_status_hist[-1] != "confirmed":
                    name_status_hist.append("confirmed")
            elif name_status_hist[-1] == "missing" and ns == "uncertain":
                name_status_hist.append("uncertain")
        elif intent == "cancel":
            known.clear()
            name_status_hist[:] = ["missing"]
        # re-asking a confirmed name
        if ns == "confirmed" and intent != "cancel" and ASK_NAME_RE.search(reply):
            fl(i, "NAME_REASK", reply[:80])
        # reply loop
        norm = re.sub(r"\s+", " ", reply.strip().lower())
        if norm and norm == prev_norm:
            streak += 1
            if streak == 3:
                fl(i, "REPEAT_LOOP", reply[:80])
        else:
            streak, prev_norm = 1, norm
        # language mismatch: reply script vs session language
        dev, lat = len(_DEV.findall(reply)), len(_LAT.findall(reply))
        if t.get("lang") == "en" and dev > 6 and lat == 0:
            fl(i, "WRONG_LANG", f"Devanagari reply in en session: {reply[:60]!r}")
        if t.get("lang") == "hi" and dev == 0 and lat >= 6:
            fl(i, "WRONG_LANG", f"Latin-only reply in hi session: {reply[:60]!r}")
        # arithmetic: quote/confirm totals must equal price x nights
        if st.get("room_type") and st.get("nights") and (
                st.get("stage") in ("awaiting_confirm", "confirmed")):
            cands = [int(x) for x in TOTAL_RE.findall(raw)]
            if cands:
                # per-night prices also appear ("2500 per night") — flag only
                # when the expected total is absent from every amount quoted
                prices = {"deluxe": 2500, "family": 4000, "executive": 6000}
                exp = prices.get(st["room_type"], -1) * st["nights"]
                if exp > 0 and exp not in cands:
                    fl(i, "ARITH", f"expected {exp} ({st['room_type']}x"
                       f"{st['nights']}) not in {cands} raw={raw[:70]!r}")
        # hangup bookkeeping
        if t.get("closed") and not BYE_RE.search(t.get("caller") or ""):
            if sc.get("goals") and "confirm" in sc.get("goals", "").lower() \
                    and st.get("stage") != "confirmed":
                fl(i, "PREMATURE_HANGUP", f"closed with stage={st.get('stage')}")
    if turns and not turns[-1].get("closed") and BYE_RE.search(
            turns[-1].get("caller") or ""):
        fl(len(turns) - 1, "NO_HANGUP", "caller said bye, session stayed open")
    return flags


# ---- runners ---------------------------------------------------------------
def run_scripted(sc, sid) -> list[dict]:
    caller = Caller(sc)
    turns = []
    for line in sc["lines"][:sc.get("max_turns", 12)]:
        caller.utter(line)
        t = run_turn(sid, line)
        turns.append(t)
        if t.get("closed") or t.get("error"):
            break
    return turns, caller


def run_llm(sc, sid) -> tuple[list[dict], Caller]:
    caller = Caller(sc)
    turns = []
    last_reply = ""
    for _ in range(sc.get("max_turns", 12)):
        line = caller.next_line(last_reply)   # appends agent reply to history
        caller.utter(line)                     # record the guest's line
        t = run_turn(sid, line, caller=None)
        turns.append(t)
        if t.get("closed") or t.get("error"):
            break
        last_reply = t.get("reply") or ""
        if BYE_RE.search(line) and not t.get("closed"):
            # caller said bye but agent kept going — give it one more chance
            continue
    return turns, caller


def run_interleave(sc) -> dict:
    sa, sb = start_session(), start_session()
    try:
        rec_a, rec_b = [], []
        for r in range(sc["max_rounds"]):
            for sid, script, rec in ((sa, sc["script_a"], rec_a),
                                     (sb, sc["script_b"], rec_b)):
                if r < len(script):
                    t = run_turn(sid, script[r])
                    rec.append(t)
        # cross-talk check: A's state must never show B's guest details
        st_a = rec_a[-1].get("state") or {}
        st_b = rec_b[-1].get("state") or {}
        flags = []
        if st_a and st_b:
            if st_a.get("name") and st_a.get("name") == st_b.get("name"):
                flags.append({"turn": 0, "kind": "CROSS_SESSION",
                              "detail": "sessions share a guest name"})
            if st_a.get("room_type") == "family" and st_a.get("nights") == 3:
                flags.append({"turn": 0, "kind": "CROSS_SESSION",
                              "detail": "A holds B's booking"})
        return {"turns": {"A": rec_a, "B": rec_b}, "flags": flags}
    finally:
        end_session(sa)
        end_session(sb)


def main() -> int:
    global PROFILE
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--scenario", action="append",
                    help="run only these scenario ids")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--profile", default=PROFILE)
    args = ap.parse_args()
    PROFILE = args.profile

    if args.list:
        for sc in SCENARIOS + [INTERLEAVE]:
            print(f"{sc['id']:18} {sc['mode']:10} {sc.get('goals','')[:70]}")
        return 0

    pick = args.scenario or [sc["id"] for sc in SCENARIOS + [INTERLEAVE]]
    os.makedirs(OUT_DIR, exist_ok=True)
    results, rc = {}, 0

    for sc in SCENARIOS + [INTERLEAVE]:
        if sc["id"] not in pick:
            continue
        print(f"\n=== {sc['id']} ({sc['mode']}) ===", flush=True)
        if sc["mode"] == "interleave":
            res = run_interleave(sc)
            res["id"] = sc["id"]
            results[sc["id"]] = res
            for f in res["flags"]:
                rc = 1
                print(f"  FLAG {f['kind']}: {f['detail']}", flush=True)
            if not res["flags"]:
                print("  clean", flush=True)
            with open(os.path.join(OUT_DIR, "latest_run.json"), "w",
                      encoding="utf-8") as fh:
                json.dump(results, fh, ensure_ascii=False, indent=1)
            continue
        sid = start_session(PROFILE)
        caller = Caller(sc)
        try:
            if sc["mode"] == "scripted":
                turns, caller = run_scripted(sc, sid)
            else:
                turns, caller = run_llm(sc, sid)
        finally:
            end_session(sid)
        flags = analyze(sc, turns)
        results[sc["id"]] = {"id": sc["id"], "turns": turns, "flags": flags,
                             "dialogue": getattr(caller, "lines", [])}
        for f in flags:
            rc = 1
            print(f"  FLAG {f['kind']} @turn {f['turn']}: {f['detail']}",
                  flush=True)
        if not flags:
            print("  clean", flush=True)
        with open(os.path.join(OUT_DIR, "latest_run.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(results, fh, ensure_ascii=False, indent=1)

    out = os.path.join(OUT_DIR, "latest_run.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    n_flags = sum(len(r.get("flags", [])) for r in results.values())
    print(f"\n{len(results)} scenarios, {n_flags} flags -> {out}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
