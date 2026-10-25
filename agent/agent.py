#!/usr/bin/env python
# Voice Agent CLI (Phase A).
#
#   python agent/agent.py --text "नमस्ते"            # synthetic e2e (no mic)
#   python agent/agent.py                            # live mic loop
#   python agent/agent.py --instructions "You are a sales agent for XYZ bank.
#       Politely ask ... If user says do-not-call, say goodbye and hang up."
#   --language hi|en --speaker "Name" --no-play (measure only, save wav)
#
# Run from repo root with the venv:  venv/bin/python agent/agent.py …

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "webapp"))


def fmt_stats(s: dict) -> str:
    src = s.get("source", "?")
    first = s.get("tts_first_audio_ms")
    line = f"source={src} first_audio={first:.0f}ms" if first else f"source={src}"
    if src not in ("semantic_cache", "phrase_cache"):
        bt = s.get("brain_first_token_ms")
        if bt:
            line += f" brain_tok={bt:.0f}ms"
        if s.get("chunk_gaps_ms_p50_p95_max"):
            p50, p95, mx = s["chunk_gaps_ms_p50_p95_max"]
            line += f" chunk_gaps {p50}/{p95}/{mx}ms"
        if s.get("rtf") is not None:
            line += f" rtf={s['rtf']:.2f}x"
    line += f" audio={s.get('audio_s', 0):.2f}s reply={s.get('reply', '')!r}"
    if s.get("closed"):
        line += " [HANGUP]"
    return line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default=None, help="synthetic utterance (no mic)")
    ap.add_argument("--instructions", default=None)
    ap.add_argument("--language", default=os.environ.get("AGENT_LANG", "hi"))
    ap.add_argument("--speaker", default=None)
    ap.add_argument("--clone", default=None, help="reference wav for voice clone")
    ap.add_argument("--brain", default="ollama", choices=["ollama", "canned"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--no-play", action="store_true")
    ap.add_argument("--out", default=None, help="save reply wav here (no-play)")
    args = ap.parse_args()

    from brain import CannedBrain, OllamaBrain
    brain = None
    if args.brain == "canned":
        brain = CannedBrain(language=args.language, instructions=args.instructions)
    if brain is None:
        brain = OllamaBrain(language=args.language, instructions=args.instructions,
                            model=args.model)

    from orchestrator import Orchestrator
    orch = Orchestrator(instructions=args.instructions, language=args.language,
                        speaker=args.speaker, speaker_wav=args.clone,
                        brain=brain, play=not args.no_play)

    if args.text:
        for utterance in args.text.split("||"):
            u = utterance.strip()
            if not u:
                continue
            print(f'\n▶ "{u}"', flush=True)
            t0 = time.perf_counter()
            stats = orch.process_text(u)
            stat_pcm = stats.get("pcm")
            stats["audio_s"] = (len(stat_pcm) if stat_pcm is not None else 0) / 24000
            if args.out and stats.get("pcm") is not None:
                import soundfile as sf
                sf.write(args.out, stats["pcm"].astype(np.float32) / 32767.0, 24000)
            print(f"⏱ {fmt_stats(stats)} wall={time.perf_counter()-t0:.2f}s", flush=True)
            if stats.get("closed"):
                print("   (session would end here)", flush=True)
    else:
        orch.run()
    orch.close()


if __name__ == "__main__":
    import numpy as np
    main()
