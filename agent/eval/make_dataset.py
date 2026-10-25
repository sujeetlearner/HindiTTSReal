# Build the phone-call evaluation set for PCVA/IFSS research.
# Synthesizes the user-side utterances with the SAME TTS engine (acceptable
# proxy for latency measurements; ASR accuracy numbers get a disclaimer).
#
#   venv/bin/python agent/eval/make_dataset.py [--speaker "Damien Black"]
#
# Writes:
#   agent/eval/dataset/*.wav
#   agent/eval/utterances.jsonl  (id, text, lang, category, wav)
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))          # .../agent/eval
_repo = os.path.dirname(os.path.dirname(HERE))             # repo root
sys.path.insert(0, os.path.join(_repo, "agent"))           # agent modules
sys.path.insert(0, os.path.join(_repo, "webapp"))          # voice/app modules
# (id, text, lang, category)  -- Hindi phone-call style prompts, incl.
# disfluency, code-switching, ambiguity, noise-free but varied lengths.
UTTERANCES = [
    ("hello_hi", "नमस्ते, मुझे एक मुद्दे में हेल्प कर सकते हैं?", "hi", "greeting"),
    ("acct_block", "मेरा अकाउंट में लॉगिन नहीं हो रहा, कृपया हेल्प करें।", "hi", "support"),
    ("bill_ambig", "बिल से सम्बंधित समस्या के लिए आप क्या कर सकते हैं?", "hi", "ambiguous"),
    ("short_ok", "ठीक है, धन्यवाद।", "hi", "short_ack"),
    ("long_detail", "मैंने पिछले महीने किराया भरा था पर मेरे स्टेटमेंट में वह शो नहीं हो रहा है जिस कारण मैं चिंतित हूँ।", "hi", "long"),
    ("disfluency", "यानी, उम, एक्चुअली मैं यह कहना चाह रहा था कि रिफंड मिलेगा?", "hi", "disfluency"),
    ("codeswitch", "मेरी EMI का auto-debit नहीं हुआ, क्या reminder भेज सकते हो?", "hi", "codeswitch"),
    ("farewell", "ठीक है, बाद में बात करते हैं, अलविदा।", "hi", "hangup"),
    ("weather_q", "आज का मौसम कैसा है?", "hi", "general"),
    ("booking_short", "क्या मैं अपना टेबल बुक कर सकता हूँ?", "hi", "booking"),
]


def main():
    os.makedirs(os.path.join(HERE, "dataset"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    from voice import Voice
    import numpy as np
    import soundfile as sf

    v = Voice()  # default builtin speaker unless --speaker passed
    meta_path = os.path.join(HERE, "utterances.jsonl")
    rows = []
    t_all = time.perf_counter()
    for i, (uid, text, lang, cat) in enumerate(UTTERANCES):
        wavp = os.path.join(HERE, "dataset", f"{uid}.wav")
        parts = []
        for pcm in v.stream(text, lang, chunk_size=12):
            parts.append(pcm)
        full = np.concatenate([p for p in parts if len(p)]) if parts else np.zeros(1, np.int16)
        sf.write(wavp, full.astype(np.float32) / 32767.0, 24000)
        rows.append({"id": uid, "text": text, "lang": lang, "category": cat,
                     "wav": wavp, "audio_s": round(len(full) / 24000, 2)})
        print(f"[make_dataset] {uid}: {len(full)/24000:.2f}s", flush=True)
    with open(meta_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[make_dataset] {len(rows)} utterances in {time.perf_counter()-t_all:.1f}s -> {meta_path}")


if __name__ == "__main__":
    main()
