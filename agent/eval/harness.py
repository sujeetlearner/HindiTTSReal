# PCVA/IFSS evaluation harness (week 1) -- replay recorded user utterances
# through the voice-agent pipeline and record stage-by-stage latency.
#
# Modes (research ladder):
#   baseline   offline ASR -> whole reply -> full wav; first_audible at the end.
#   streaming  production Orchestrator reply path: streamed Brain + streamed
#              TTS with caches, ASR-final fed in like the mic-loop would.
#   speculative reserved (weeks 2-3): + speculative prefix workers.
#   proposed   reserved (week 6): + invariant selection + compute scheduler.
#
# Usage (from repo root):
#   venv/bin/python agent/eval/harness.py --modes streaming,baseline \
#       [--subset id,id] [--brain canned|ollama] [--caches 0|1]
#
# Writes agent/eval/results/<mode>_<ts>.jsonl, prints summaries.
# NOTE: battery / low-power throttles the M2 Pro ~2x; re-run on AC power.
import argparse
import difflib
import json
import os
import re
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))            # agent/eval
_repo = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(_repo, "agent"))
sys.path.insert(0, os.path.join(_repo, "webapp"))

SR = 24000


def load_dataset(subset=None):
    rows = []
    with open(os.path.join(HERE, "utterances.jsonl")) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if subset:
        keep = {s.strip() for s in subset.split(",")}
        rows = [r for r in rows if r["id"] in keep]
    return rows


def tokens(s):
    return re.findall(r"\w+", (s or "").lower())


def ref_similarity(a, b):
    return round(difflib.SequenceMatcher(None, tokens(a), tokens(b)).ratio(), 3)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(q * len(xs)) - 1))] if xs else None


class AsrMeter:
    """Whisper timing for offline replay (the real agent streams VAD chunks;
    end-of-speech latency below is measured from ASR-final onward)."""

    def __init__(self):
        from asr import ASR
        self.asr = ASR()

    def transcribe(self, wav_path, lang, checkpoints=(0.5, 0.8)):
        import soundfile as sf
        data, sr = sf.read(wav_path)
        if data.ndim > 1:
            data = data[:, 0]
        if sr != SR:
            print(f"[harness] sr={sr} != {SR}; using as-is", flush=True)
        t0 = time.perf_counter()
        # prefix checkpoints approximate live partial transcripts
        partials = {}
        segs, info = self.asr.model.transcribe(wav_path, language=lang, beam_size=1)
        for seg in segs:  # consumes the generator; final transcript below
            pass
        asr_final_s = time.perf_counter() - t0

        text = ""
        segs, _info = self.asr.model.transcribe(wav_path, language=lang, beam_size=1)
        text = " ".join((s.text or "") for s in segs).strip()
        partials = {}
        for cp in checkpoints:
            end_s = (len(data) / sr) * cp
            t1 = time.perf_counter()
            psegs, _i = self.asr.model.transcribe(
                wav_path, language=lang, beam_size=1, clip_timestamps=[0.0, end_s])
            p = []
            for s in psegs:
                p.append(s.text or "")
                if partials.get("ms") is None:      # first segment = early partial
                    partials["ms"] = round(((time.perf_counter() - t1) * 1000) / cp)
            partials[str(cp)] = {"text_s": round(end_s, 2),
                                 "text": "".join(p).strip()}
        return text, asr_final_s, partials


def summarize(mode, rows):
    keys = ["first_audible_ms", "tts_first_audio_ms", "brain_ttft_ms",
            "asr_final_ms", "wall_s"]
    print(f"\n== {mode} ({len(rows)} utt) ==", flush=True)
    print("metric".ljust(22) + "  median    p95    max")
    for k in keys:
        xs = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        if not xs:
            continue
        m = statistics.median(xs)
        print(k.ljust(22) + f" {m:>7}: {pct(xs, .95)}   {max(xs):>6}")
    sims = [r["sim_ref"] for r in rows if r.get("sim_ref") is not None]
    if sims:
        print("asr_sim_mean".ljust(22) + f" {statistics.mean(sims):>6.2f}")
    for r in rows:
        f = r.get("first_audible_ms") or r.get("tts_first_audio_ms")
        print(f"  {r.get('id','-'):<14} src={r.get('source','-'):<15} first={str(f):>5}"
              f" wall={r.get('wall_s','-')} reply={(r.get('reply') or '')[:36]!r}",
              flush=True)


def run_baseline(rows, brain):
    import soundfile as sf
    from voice import Voice
    import numpy as np
    v = Voice()
    meter = AsrMeter()
    out = []
    for r in rows:
        row = {"mode": "baseline", "id": r["id"], "category": r["category"]}
        t0 = time.perf_counter()
        text, asr_s, _ = meter.transcribe(r["wav"], r["lang"], checkpoints=())
        row["transcript"] = text
        row["asr_final_ms"] = round(asr_s * 1000)
        t1 = time.perf_counter()
        chunks = []
        for tok in brain.answer_stream(text):
            chunks.append(tok)
            row["brain_ttft_ms"] = round((time.perf_counter() - t1) * 1000)
        reply = "".join(chunks).strip()
        row["reply"] = reply
        # whole-wav synthesis; playback begins only when complete
        wav = []
        t2 = time.perf_counter()
        for pcm in v.stream(reply, r["lang"], chunk_size=60):
            wav.append(pcm)
        row["tts_done_ms"] = round((time.perf_counter() - t2) * 1000)
        row["first_audible_ms"] = row["asr_final_ms"] + row["tts_done_ms"] \
            + (row.get("brain_ttft_ms") or 0)
        row["audio_s"] = sum(len(p) for p in wav) / SR
        row["sim_ref"] = ref_similarity(text, r["text"])
        row["sim_source"] = "whole_wav"
        row["wall_s"] = round(time.perf_counter() - t0, 2)
        out.append(row)
    return out


def run_streaming(rows, brain, use_caches=True):
    from orchestrator import Orchestrator
    persist = os.path.join(HERE, "results", "nosem_streaming.jsonl")
    try:
        os.remove(persist)
    except FileNotFoundError:
        pass
    orch = Orchestrator(brain=brain, play=False, language="hi", persist=persist)
    meter = AsrMeter()
    out = []
    for r in rows:
        row = {"mode": "streaming", "id": r["id"], "category": r["category"]}
        text, asr_s, partials = meter.transcribe(r["wav"], r["lang"])
        row["transcript"] = text
        row["asr_final_ms"] = round(asr_s * 1000)
        row["asr_partials"] = partials
        row["sim_ref"] = ref_similarity(text, r["text"])
        # speech "ends" here (offline replay); run production reply path
        t0 = time.perf_counter()
        st = orch.process_text(text)
        st.pop("pcm", None)
        row.update({k: st.get(k) for k in st if k != "pcm"})
        row["first_audible_ms"] = row["asr_final_ms"] + (
            row.get("tts_first_audio_ms") or 0)
        row["reply_similarity"] = None
        row["wall_s"] = round(time.perf_counter() - t0, 2)
        out.append(row)
    orch.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="streaming,baseline")
    ap.add_argument("--subset", default=None)
    ap.add_argument("--brain", default="canned", choices=["canned", "ollama"])
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    os.environ.setdefault("XTTS_NO_PREWARM", "1")
    rows = load_dataset(args.subset)
    if not rows:
        print("[harness] no utterances selected")
        raise SystemExit(1)
    from brain import CannedBrain, OllamaBrain

    stamp = time.strftime("%m%d_%H%M")
    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        brain = CannedBrain(language="hi") if args.brain == "canned" else \
            OllamaBrain(language="hi", model=args.model)
        t0 = time.perf_counter()
        if mode == "baseline":
            res = run_baseline(rows, brain)
        elif mode == "streaming":
            res = run_streaming(rows, brain)
        else:
            print(f"[harness] mode '{mode}' reserved for weeks 2-6; skipping")
            continue
        outp = os.path.join(HERE, "results", f"{mode}_{stamp}.jsonl")
        with open(outp, "w") as f:
            for r in res:
                f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        print(f"[harness] {mode}: {len(res)} rows in {time.perf_counter()-t0:.1f}s "
              f"-> {outp}", flush=True)
        summarize(mode, res)


if __name__ == "__main__":
    main()
