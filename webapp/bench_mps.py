# XTTS v2 streaming benchmark — benches EXACTLY the server configuration.
# Reuses webapp/app.py (patches: MPS device, fp16 GPT+HiFiGAN, windowed
# streamer, conv fallback, isin workaround) so numbers match production.
#
# Reports TTFB (time to first chunk), wall time and RTF
# (audio_seconds / wall_seconds; >1.0x = real-time).
#
# Usage (from webapp/ dir):
#   python ../venv/bin/python bench_mps.py            # warmed chunk sweep + stock A/B
#   python bench_mps.py --stock-only, --chunks 8,20, --lang hi
#
# Cold-start numbers (pre-warmup) measured live: TTFB 11.2s / RTF 0.11x;
# with boot warmup the server's first real request ran TTFB 2.1s -> 1.4s.
import os, time, argparse, gc, sys
os.environ.setdefault("COQUI_TOS_AGREED", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from TTS.tts.models.xtts import Xtts

DEFAULT_TEXT = "नमस्ते! यह कोक्वी टेक्स्ट टू स्पीच की गुणवत्ता परीक्षण है।"


def measure(m, text, lang, gcl, se, cs, stock=False):
    t0 = time.perf_counter()
    first = None
    samples, chunks = 0, 0
    if stock:
        gen = Xtts._stock_inference_stream(m, text, lang, gcl, se,
                                           stream_chunk_size=cs, enable_text_splitting=True)
    else:
        gen = m.inference_stream(text, lang, gcl, se,
                                 stream_chunk_size=cs, enable_text_splitting=True)
    for wav_chunk in gen:
        if first is None:
            first = time.perf_counter() - t0
        samples += wav_chunk.shape[0]
        chunks += 1
    wall = time.perf_counter() - t0
    audio = samples / 24000.0
    return {"ttfb_ms": (first or 0) * 1000, "wall_s": wall, "audio_s": audio,
            "chunks": chunks, "rtf": audio / wall if wall else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="hi")
    ap.add_argument("--text", default=DEFAULT_TEXT)
    ap.add_argument("--chunks", default="4,8,12,20,30")
    ap.add_argument("--no-stock", action="store_true")
    args = ap.parse_args()

    import app  # loads model with all server patches (no server started)
    m = app.tts.synthesizer.tts_model
    speaker = app.SPEAKERS[0]
    gcl, se = app._get_latents(speaker=speaker)
    print(f"benching app config: device={app.DEVICE} fp16={app.USE_FP16} "
          f"speaker={speaker} streamer=windowed", flush=True)

    def run(cs, stock=False):
        r1 = measure(m, args.text, args.lang, gcl, se, cs, stock)
        r2 = measure(m, args.text, args.lang, gcl, se, cs, stock)
        best = r1 if r1["rtf"] > r2["rtf"] else r2
        tag = "stock" if stock else "windowed"
        return f"{tag:>8} chunk={cs:>2}", best

    rows = []
    try:
        for cs in [int(c) for c in args.chunks.split(",")]:
            rows.append(run(cs))
            gc.collect()
        if not args.no_stock:
            for cs in [20]:
                rows.append(run(cs, stock=True))
                gc.collect()
    except Exception as e:
        print(f"[bench] failed: {e!r:.200}", flush=True)

    print(f"\n{'config':>20} | {'TTFB(ms)':>9} | {'wall(s)':>7} | {'audio(s)':>8} | {'RTF':>7} | {'chunks':>6}")
    print("-" * 78)
    for label, r in rows:
        print(f"{label:>20} | {r['ttfb_ms']:>9.0f} | {r['wall_s']:>7.2f} | "
              f"{r['audio_s']:>8.2f} | {r['rtf']:>6.2f}x | {r['chunks']:>6}")


if __name__ == "__main__":
    main()
