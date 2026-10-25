#!/usr/bin/env python3
"""Replay recorded utterances against a live agent session — no microphone.

Starts a session (default profile 8775d8c6), feeds each turn, and prints the
server-side turn diagnostics plus the footer (transcript/reply/intent/latency).

Usage:
  venv/bin/python tools/replay.py "deluxe room chahiye" "do raat"
  venv/bin/python tools/replay.py --script tests/fixtures/hotel_turns.txt
  venv/bin/python tools/replay.py --audio /tmp/utterance.wav "ji karo"

Script file: one utterance per line; lines starting with '@' are wav files
(e.g. @/tmp/hi_test.wav) sent as audio through the real STT path.
"""
import argparse
import base64
import json
import sys
import time

import requests

URL = "http://127.0.0.1:5002"


def start_session(profile_id: str) -> str:
    r = requests.post(f"{URL}/agent/session/start", json={
        "profile_id": profile_id}, timeout=60)
    r.raise_for_status()
    d = r.json()
    print(f"[replay] session={d['session_id']} start_ms={d['start_ms']}")
    return d["session_id"]


def send_turn(sid: str, text: str | None = None,
              audio_path: str | None = None) -> dict:
    t0 = time.perf_counter()
    if audio_path:
        with open(audio_path, "rb") as f:
            r = requests.post(f"{URL}/agent/session/{sid}/say",
                              files={"audio": (audio_path, f.read())},
                              timeout=120)
    else:
        r = requests.post(f"{URL}/agent/session/{sid}/say",
                          data={"text": text}, timeout=120)
    wall = int((time.perf_counter() - t0) * 1000)
    if r.status_code != 200:
        return {"error": r.status_code, "body": r.text[:200], "wall": wall}
    body = r.content
    if b"##AGTF1##" in body:
        footer = body.split(b"##AGTF1##", 1)[1]
        d = json.loads(base64.urlsafe_b64decode(footer))
    else:
        d = {"warning": "no footer (no audio?)", "bytes": len(body)}
    d["client_wall_ms"] = wall
    return d


def main() -> int:
    global URL
    ap = argparse.ArgumentParser()
    ap.add_argument("turns", nargs="*", help="utterances to replay")
    ap.add_argument("--script", help="file with one utterance per line")
    ap.add_argument("--audio", action="append", default=[],
                    help="wav file(s) to send as speech (STT path)")
    ap.add_argument("--profile", default="8775d8c6")
    ap.add_argument("--url", default=URL)
    args = ap.parse_args()
    URL = args.url

    turns: list[str] = list(args.turns)
    if args.script:
        for line in open(args.script, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#"):
                turns.append(line)

    sid = start_session(args.profile)
    audio_queue = list(args.audio)
    rc = 0
    for i, t in enumerate(turns):
        audio = t[1:] if t.startswith("@") else None
        out = send_turn(sid, text=None if audio else t, audio_path=audio)
        print(f"[replay] U: {t}")
        if "error" in out:
            print(f"         ERROR {out['error']} {out['body']}")
            rc = 1
            continue
        print(f"         transcript={out.get('transcript')!r}")
        print(f"         reply={out.get('reply')!r}")
        print(f"         lang={out.get('lang')} intent={out.get('intent')} "
              f"src={out.get('source')} "
              f"ttft={out.get('brain_first_token_ms')}ms "
              f"tts1={out.get('tts_first_audio_ms')}ms "
              f"gaps={out.get('gaps')} client_wall={out.get('client_wall_ms')}ms")
    for wav in audio_queue:
        out = send_turn(sid, audio_path=wav)
        print(f"[replay] AUDIO {wav}")
        print(f"         transcript={out.get('transcript')!r} "
              f"reply={out.get('reply')!r} lang={out.get('lang')}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
