#!/usr/bin/env python3
"""Pre-render all hotel intent replies and store them in MongoDB.

Run this once per voice (or with --voices all). The runtime loads only the
configured voice at startup and switches to another voice on demand.

Examples:
    python scripts/build_speech_cache.py --dry-run
    python scripts/build_speech_cache.py
    python scripts/build_speech_cache.py --voices Speaker_1,Speaker_2
"""

from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEBAPP = os.path.join(ROOT, "webapp")
for path in (ROOT, WEBAPP):
    if path not in sys.path:
        sys.path.insert(0, path)

os.environ["SPEECH_CACHE_PRELOAD"] = "0"

from speech_corpus import build_speech_corpus  # noqa: E402
from prerendered_speech import (  # noqa: E402
    SAMPLE_RATE,
    PrerenderedSpeechStore,
    configured_corpus_version,
    configured_languages,
    configured_mongodb_uri,
    resolve_tts_language,
    speech_cache_key,
    speech_text_hash,
)

DEFAULT_LANGUAGES = ("en", "hi", "hinglish")


def _parse_languages(raw):
    if not raw:
        return list(configured_languages())
    values = [item.strip().lower() for item in raw.split(",") if item.strip()]
    bad = [item for item in values if item not in DEFAULT_LANGUAGES]
    if bad:
        raise SystemExit(
            f"Unsupported language(s): {bad}. "
            f"Choose from {', '.join(DEFAULT_LANGUAGES)}."
        )
    return list(dict.fromkeys(values)) or list(DEFAULT_LANGUAGES)


def _normalize_speaker(value):
    text = (value or "").strip()
    if text.startswith("builtin:"):
        return text.split(":", 1)[1]
    return text


def _resolve_speakers(raw, engine):
    speakers = list(engine.SPEAKERS)
    raw = (raw or "").strip()
    if raw.lower() in {"all", "*"}:
        return speakers
    if raw:
        requested = [
            _normalize_speaker(item)
            for item in raw.split(",")
            if item.strip()
        ]
    else:
        configured = (
            os.environ.get("SPEECH_CACHE_VOICES")
            or os.environ.get("SPEECH_CACHE_VOICE")
            or ""
        )
        if configured.lower() in {"all", "*"}:
            return speakers
        requested = [
            _normalize_speaker(item)
            for item in configured.split(",")
            if item.strip()
        ] or [speakers[0]]
    invalid = [name for name in requested if name not in speakers]
    if invalid:
        raise SystemExit(
            f"Unknown speaker(s): {invalid}. Available: {', '.join(speakers)}"
        )
    return list(dict.fromkeys(requested))


def _synthesize_once(voice, text, tts_language):
    import numpy as np

    chunks = []
    for chunk in voice.stream(
            text, tts_language, chunk_size=12, enable_split=True):
        chunks.append(np.asarray(chunk, dtype=np.int16))
    if not chunks:
        return None
    return np.concatenate(chunks)


def _synthesize_valid(voice, text, tts_language, max_attempts=3):
    expected = 0.9 + 0.09 * len(text)
    upper_factor = 1.6 if tts_language == "hi" else 1.5
    lo, hi = 0.5 * expected, upper_factor * expected
    best = None
    best_dur = None
    attempts = 0
    for attempt in range(1, max_attempts + 1):
        attempts = attempt
        audio = _synthesize_once(voice, text, tts_language)
        if audio is None or len(audio) == 0:
            continue
        duration = len(audio) / float(SAMPLE_RATE)
        if best is None or abs(duration - expected) < abs(best_dur - expected):
            best, best_dur = audio, duration
        if lo <= duration <= hi:
            return audio, duration, attempts
    return None, best_dur, attempts


def _generate_for_voice(args, engine, voice_mod, speaker, phrases, store,
                        version, model_name):
    voice = voice_mod.Voice(speaker=speaker)
    voice_id = voice.voice_id
    existing = store.existing_keys(
        voice_id,
        languages=args.languages,
        corpus_version=version,
    ) if not args.force else set()
    total = len(phrases)
    stored = skipped = failed = 0
    t0 = time.perf_counter()
    print(
        f"[build] voice={speaker!r} voice_id={voice_id} total={total} "
        f"existing={len(existing)} languages={','.join(args.languages)} "
        f"version={version}",
        flush=True,
    )
    for index, phrase in enumerate(phrases, 1):
        text = phrase["text"]
        language = phrase["language"]
        tts_language = resolve_tts_language(language)
        text_hash = speech_text_hash(text)
        dedupe = (text_hash, tts_language)
        if not args.force and dedupe in existing:
            skipped += 1
            if index % 25 == 0 or index == total:
                print(
                    f"[build] {index}/{total} stored={stored} "
                    f"skipped={skipped} failed={failed}",
                    flush=True,
                )
            continue
        audio, duration, attempts = _synthesize_valid(
            voice, text, tts_language, max_attempts=args.attempts)
        attempts_used = attempts
        metadata = {
            "intent": phrase.get("intent"),
            "kind": phrase.get("kind"),
            "variant": phrase.get("variant"),
            "model_name": model_name,
            "attempts": attempts_used,
        }
        if audio is None:
            failed += 1
            store.record_failure(
                text,
                language,
                voice_id,
                speaker,
                f"duration outside expected range ({duration})",
                corpus_version=version,
                attempts=attempts_used,
                metadata=metadata,
            )
            print(
                f"[build] FAILED {index}/{total} lang={language} "
                f"dur={duration} text={text[:60]!r}",
                flush=True,
            )
            continue
        pcm = audio.astype("<i2", copy=False).tobytes()
        key = speech_cache_key(text, voice_id, tts_language)
        result = store.put(
            text,
            language,
            voice_id,
            speaker,
            pcm,
            corpus_version=version,
            metadata=metadata,
            force=args.force,
        )
        if result.get("status") == "exists":
            skipped += 1
        else:
            stored += 1
            existing.add(dedupe)
        if index % 10 == 0 or index == total or stored <= 3:
            elapsed = time.perf_counter() - t0
            rate = elapsed / max(1, index)
            eta = rate * max(0, total - index)
            print(
                f"[build] {index}/{total} stored={stored} skipped={skipped} "
                f"failed={failed} dur={duration:.1f}s key={key[:10]} "
                f"text={text[:45]!r} eta={eta:.0f}s",
                flush=True,
            )
    elapsed = time.perf_counter() - t0
    print(
        f"[build] DONE voice={speaker!r} stored={stored} skipped={skipped} "
        f"failed={failed} elapsed={elapsed:.1f}s",
        flush=True,
    )
    return stored, skipped, failed


def main():
    parser = argparse.ArgumentParser(
        description="Pre-render hotel reply speech into MongoDB.")
    parser.add_argument(
        "--languages",
        default=os.environ.get("SPEECH_CACHE_LANGUAGES")
        or ",".join(DEFAULT_LANGUAGES),
        help="Comma list of en,hi,hinglish (default: all three).",
    )
    parser.add_argument(
        "--voices",
        default=os.environ.get("SPEECH_CACHE_VOICES")
        or os.environ.get("SPEECH_CACHE_VOICE")
        or "",
        help="Comma list of speakers, or 'all'. Default: configured voice "
             "or the first built-in speaker.",
    )
    parser.add_argument("--hotel-name", default=os.environ.get(
        "HOTEL_NAME", "the hotel"))
    parser.add_argument("--mongodb-uri", default=configured_mongodb_uri())
    parser.add_argument("--db", default=os.environ.get(
        "SPEECH_CACHE_DB", "AudioDB"))
    parser.add_argument("--version", default=configured_corpus_version())
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--attempts", type=int, default=3)
    args = parser.parse_args()
    args.languages = _parse_languages(args.languages)
    if args.dry_run:
        corpus = build_speech_corpus(
            languages=args.languages, hotel_name=args.hotel_name)
        counts = {lang: 0 for lang in args.languages}
        for item in corpus:
            counts[item["language"]] = counts.get(item["language"], 0) + 1
        print(
            f"[dry-run] phrases={len(corpus)} by_language={counts} "
            f"voices={args.voices or '(configured/first)'} "
            f"hotel_name={args.hotel_name!r} version={args.version}"
        )
        print(
            f"[dry-run] approximate synthesis time: "
            f"{len(corpus) * 10 / 3600:.1f} h per voice at 10 s/clip; "
            f"PCM storage ~{len(corpus) * 6 * 48000 / (1024 * 1024):.0f} MB "
            f"per voice"
        )
        return 0

    try:
        import pymongo  # noqa: F401
        import gridfs  # noqa: F401
    except ImportError:
        raise SystemExit(
            "pymongo is required for speech cache builds. "
            "Install it with: pip install pymongo"
        )

    # Importing app loads XTTS; disable any runtime preload first.
    import app as engine  # noqa: E402
    import voice as voice_mod  # noqa: E402

    speakers = _resolve_speakers(args.voices, engine)
    corpus = build_speech_corpus(
        languages=args.languages, hotel_name=args.hotel_name)
    if args.limit and args.limit > 0:
        corpus = corpus[:args.limit]
    print(
        f"[build] phrases={len(corpus)} languages={args.languages} "
        f"speakers={speakers} mongo={args.mongodb_uri}/{args.db}",
        flush=True,
    )
    store = PrerenderedSpeechStore(
        uri=args.mongodb_uri,
        db_name=args.db,
    )
    version = args.version
    model_name = getattr(engine, "MODEL_NAME", None)
    total_stored = total_skipped = total_failed = 0
    for speaker in speakers:
        stored, skipped, failed = _generate_for_voice(
            args, engine, voice_mod, speaker, corpus, store, version,
            model_name)
        total_stored += stored
        total_skipped += skipped
        total_failed += failed
    print(
        f"[build] ALL DONE stored={total_stored} skipped={total_skipped} "
        f"failed={total_failed}",
        flush=True,
    )
    return 0 if total_failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
