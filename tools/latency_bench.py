#!/usr/bin/env python3
"""Repeatable end-to-end latency benchmark for the voice agent.

Drives the REAL HTTP pipeline (POST /agent/session/<sid>/say) with a fixed
sequence of turns and records, per turn:

  send_ms         request sent (t0 proxy for text turns)
  first_byte_ms   first audio byte from the server (pipeline + transport)
  arm_ms          simulated browser playback start — replicates agent.html
                  prebuffer exactly (burst<300ms -> 0.25s target, else 1.1s,
                  24kHz) so "time to first AUDIBLE audio" is comparable
  brain_first_ms  server: decision/first-token available (footer)
  tts_first_ms    server: first TTS chunk synthesized (footer)
  wall_ms         server: reply-generation wall (footer)
  gaps_p95_ms     server: inter-chunk gap p95 (footer)
  total_ms       full request round-trip (client clock)

Same input sequence every run -> before/after comparison is meaningful.
Also snapshots GET /agent/latency (server-wide p50/p95/p99).

Usage:
  venv/bin/python tools/latency_bench.py --label baseline
  venv/bin/python tools/latency_bench.py --label after [--audio] [--reps 2]
"""
import argparse
import base64
import json
import os
import sys
import time

import numpy as np
import requests

BASE = os.environ.get("AGENT_BENCH_URL", "http://127.0.0.1:5002")
SAMPLE_RATE = 24000
FOOTER = b"##AGTF1##"
OUT_DIR = "/var/folders/p7/49q8q7vd4sl1py3bxncxgv3r0000gn/T/opencode"

# Fixed input sequence — identical across runs (booking flow + 2 FAQs that
# force real Ollama generation; no farewell so the session stays open).
TURNS = [
    "नमस्ते, मुझे बुकिंग करनी है",
    "कितने का है?",
    "डीलक्स रूम चाहिए",
    "दो रात के लिए",
    "नाम राहुल शर्मा है",
    "बुकिंग कन्फर्म करो",
    "क्या आप पालतू जानवरों की अनुमति देते हैं?",
    "फ्री कैंसिलेशन कब तक है?",
]


def pct(vals, p):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    i = min(len(vals) - 1, max(0, int(round((p / 100) * (len(vals) - 1)))))
    return round(vals[i])


def simulate_arm(arrivals):
    """arrivals: [(t_rel_s, samples)] in arrival order — agent.html logic."""
    prebuf = 0.0
    armed_at = None
    last_queue = None
    for t, n in arrivals:
        if armed_at is not None:
            continue
        burst = last_queue is not None and (t - last_queue) < 0.3 and prebuf > 0
        target = 0.25 if burst else 1.1
        prebuf += n / SAMPLE_RATE
        if prebuf >= target:
            armed_at = t
        last_queue = t
    if armed_at is None and arrivals:
        armed_at = arrivals[-1][0]  # JS armPlayback() flush at stream end
    return armed_at


def read_stream(resp, t_send):
    """Drain the octet-stream; return (audio_bytes, arrivals, footer, total)."""
    arrivals = []
    got = 0
    t_first = None
    buf = bytearray()
    for chunk in resp.iter_content(chunk_size=8192):
        now = time.perf_counter() - t_send
        if t_first is None and chunk:
            t_first = now
        buf.extend(chunk)
        got += len(chunk)
        # arrival timeline of AUDIO bytes only (footer arrives last)
        if FOOTER not in buf:
            arrivals.append((now, len(chunk)))
    total = time.perf_counter() - t_send
    idx = bytes(buf).find(FOOTER)
    footer = {}
    if idx >= 0:
        b64 = bytes(buf)[idx + len(FOOTER):].decode().strip()
        pad = "=" * (-len(b64) % 4)
        try:
            footer = json.loads(base64.urlsafe_b64decode(b64 + pad))
        except Exception:
            footer = {}
        arrivals = [(t, n) for (t, n) in arrivals]
    return t_first, arrivals, footer, total


def hole_stats(arrivals):
    """Audible holes: moments where NO bytes arrive for >0.4s mid-stream
    (localhost pacing max step is 0.17s, so anything bigger is synthesis
    stall — the filler stage must cover these). Returns (count, total_ms)."""
    n, total = 0, 0.0
    for (t0, _), (t1, _) in zip(arrivals, arrivals[1:]):
        d = t1 - t0
        if d > 0.4:
            n += 1
            total += d
    return n, round(total * 1000)


def one_turn(sid, text=None, audio=None, timeout=120):
    data = {"text": text} if text is not None else None
    files = {"audio": ("t.wav", audio, "audio/wav")} if audio is not None else None
    t_send = time.perf_counter()
    r = requests.post(f"{BASE}/agent/session/{sid}/say", data=data,
                      files=files, timeout=timeout, stream=True)
    if r.status_code != 200:
        return {"error": f"HTTP {r.status_code}: {r.text[:160]}"}
    t_first, arrivals, footer, total = read_stream(r, t_send)
    arm = simulate_arm(arrivals)
    holes_n, holes_ms = hole_stats(arrivals)
    return {
        "text": (text or "(audio)")[:40],
        "first_byte_ms": round(t_first * 1000) if t_first else None,
        "arm_ms": round(arm * 1000) if arm is not None else None,
        "brain_first_ms": footer.get("brain_first_token_ms"),
        "tts_first_ms": footer.get("tts_first_audio_ms"),
        "wall_ms": footer.get("wall_ms"),
        "gaps_p95_ms": (footer.get("gaps") or [None, None, None])[1],
        "stt_ms": footer.get("stt_ms"),
        "llm_ttft_ms": footer.get("llm_ttft_ms"),
        "decision_ms": footer.get("decision_ms"),
        "tts_req_ms": footer.get("tts_req_ms"),
        "first_pcm_ms": footer.get("first_pcm_ms"),
        "ack_ms": footer.get("ack_ms"),
        "filler_s": footer.get("filler_s"),
        "holes_n": holes_n,
        "holes_ms": holes_ms,
        "source": footer.get("source"),
        "intent": footer.get("intent"),
        "total_ms": round(total * 1000),
        "reply": (footer.get("reply") or "")[:60],
    }


def make_audio(text, language="hi"):
    r = requests.post(f"{BASE}/synthesize",
                      data={"text": text, "language": language}, timeout=120)
    r.raise_for_status()
    url = r.json().get("audio_url") or ""
    if url.startswith("/"):
        url = BASE + url
    return requests.get(url, timeout=60).content


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="run")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--audio", action="store_true",
                    help="append 2 STT (audio upload) turns")
    args = ap.parse_args()

    health = requests.get(f"{BASE}/health", timeout=5).json()
    try:
        lat_before = requests.get(f"{BASE}/agent/latency", timeout=5).json()
    except Exception:
        lat_before = {}
    sess = requests.post(f"{BASE}/agent/session/start", json={
        "name": "Bench", "persona": "Riya",
        "business": "Royal Heritage Hotel", "language": "hi",
        "brain": "ollama"}, timeout=120).json()
    if "session_id" not in sess:
        print("session start failed:", sess, file=sys.stderr)
        return 1
    sid = sess["session_id"]
    print(f"[bench] label={args.label} session={sid} start_ms={sess.get('start_ms')} "
          f"device={health.get('device')} warmed={health.get('warmed')}", flush=True)

    rows = []
    try:
        for rep in range(args.reps):
            for text in TURNS:
                row = one_turn(sid, text=text)
                row["rep"] = rep
                rows.append(row)
                tag = row.get("error") or f"arm={row['arm_ms']}ms " \
                    f"brain={row['brain_first_ms']} tts={row['tts_first_ms']} " \
                    f"fb={row['first_byte_ms']} total={row['total_ms']}"
                print(f"[{len(rows):02d}] {row['text'][:34]!r} -> {tag}", flush=True)
        if args.audio:
            for text in ("नमस्ते", "कितने का है?"):
                wav = make_audio(text)
                row = one_turn(sid, audio=wav)
                row["rep"] = "audio"
                rows.append(row)
                tag = row.get("error") or f"arm={row['arm_ms']}ms " \
                    f"brain={row['brain_first_ms']} total={row['total_ms']}"
                print(f"[A] {text!r} -> {tag}", flush=True)
    finally:
        try:
            requests.post(f"{BASE}/agent/session/{sid}/end", timeout=10)
        except Exception:
            pass

    ok = [r for r in rows if not r.get("error")]
    stages = ("first_byte_ms", "arm_ms", "brain_first_ms", "tts_first_ms",
              "wall_ms", "gaps_p95_ms", "total_ms",
              "stt_ms", "llm_ttft_ms", "decision_ms", "tts_req_ms",
              "first_pcm_ms", "ack_ms", "filler_s")
    stats = {s: {"p50": pct([r.get(s) for r in ok], 50),
                 "p95": pct([r.get(s) for r in ok], 95),
                 "max": max([r[s] for r in ok if r.get(s) is not None],
                            default=None)} for s in stages}
    # derived: decision->first TTS chunk, first byte->audible (prebuffer)
    for r in ok:
        if r.get("tts_first_ms") is not None and r.get("brain_first_ms") is not None:
            r["tts_after_brain_ms"] = max(0, r["tts_first_ms"] - r["brain_first_ms"])
        if r.get("arm_ms") is not None and r.get("first_byte_ms") is not None:
            r["prebuf_ms"] = max(0, r["arm_ms"] - r["first_byte_ms"])
    stats["tts_after_brain_ms"] = {"p50": pct([r.get("tts_after_brain_ms") for r in ok], 50),
                                   "p95": pct([r.get("tts_after_brain_ms") for r in ok], 95)}
    stats["prebuf_ms"] = {"p50": pct([r.get("prebuf_ms") for r in ok], 50),
                          "p95": pct([r.get("prebuf_ms") for r in ok], 95)}
    # audible-hole budget: turns with a >0.4s arrival stall, total stall time
    stats["holes"] = {
        "turns": sum(1 for r in ok if r.get("holes_n")),
        "n": sum(r.get("holes_n") or 0 for r in ok),
        "ms": sum(r.get("holes_ms") or 0 for r in ok)}

    out = {"label": args.label, "reps": args.reps, "audio": args.audio,
           "device": health.get("device"), "fp16": health.get("fp16"),
           "warmed": health.get("warmed"),
           "latency_route_before": lat_before, "turns": rows, "stats": stats}
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"latency_{args.label}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\n[bench] {len(ok)}/{len(rows)} ok -> {path}")
    print(f"{'stage':22s} {'p50':>7s} {'p95':>7s} {'max':>7s}")
    for s in stages + ("tts_after_brain_ms", "prebuf_ms"):
        v = stats.get(s) or {}
        print(f"{s:22s} {str(v.get('p50')):>7s} {str(v.get('p95')):>7s} "
              f"{str(v.get('max')):>7s}")
    h = stats.get("holes") or {}
    print(f"{'holes(>0.4s)':22s} {'n=' + str(h.get('n')):>7s} "
          f"{'turns=' + str(h.get('turns')):>7s} "
          f"{'ms=' + str(h.get('ms')):>7s}")
    return 0 if len(ok) == len(rows) else 2


if __name__ == "__main__":
    sys.exit(main())
