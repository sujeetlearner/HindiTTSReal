"""Mongo-backed exact speech cache for pre-rendered hotel replies.

The offline builder stores one PCM clip per normalized phrase, voice and
language. At runtime only one configured voice is kept in memory; if another
built-in voice is requested, its clips are loaded from Mongo first and the old
voice is evicted atomically.
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
import time
from datetime import datetime, timezone

SAMPLE_RATE = 24000
CHANNELS = 1
DEFAULT_MONGODB_URI = "mongodb://127.0.0.1:27017"
DEFAULT_DB_NAME = "AudioDB"
DEFAULT_COLLECTION = "PrerenderedSpeech"
DEFAULT_GRIDFS_BUCKET = "prerendered_audio"
DEFAULT_LANGUAGES = ("en", "hi", "hinglish")
DEFAULT_CORPUS_VERSION = "1"


def normalize_speech_text(text: str) -> str:
    text = (text or "").lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text


def resolve_tts_language(language: str | None) -> str:
    lang = (language or "en").strip().lower()
    if lang == "hinglish":
        return "en"
    return lang or "en"


def speech_cache_key(text: str, voice_id: str, language: str) -> str:
    raw = (
        f"{normalize_speech_text(text)}|{voice_id}|"
        f"{resolve_tts_language(language)}|{SAMPLE_RATE}|mono"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def speech_text_hash(text: str) -> str:
    return hashlib.sha256(
        normalize_speech_text(text).encode("utf-8")).hexdigest()


def configured_mongodb_uri() -> str:
    return (
        os.environ.get("SPEECH_CACHE_MONGODB_URI")
        or os.environ.get("AUDIO_CACHE_MONGODB_URI")
        or DEFAULT_MONGODB_URI
    )


def configured_db_name() -> str:
    return (
        os.environ.get("SPEECH_CACHE_DB")
        or os.environ.get("AUDIO_CACHE_DB")
        or DEFAULT_DB_NAME
    )


def configured_languages() -> tuple[str, ...]:
    raw = os.environ.get("SPEECH_CACHE_LANGUAGES", ",".join(DEFAULT_LANGUAGES))
    values = [item.strip().lower() for item in raw.split(",") if item.strip()]
    return tuple(dict.fromkeys(values)) or DEFAULT_LANGUAGES


def configured_corpus_version() -> str:
    return os.environ.get("SPEECH_CACHE_VERSION", DEFAULT_CORPUS_VERSION)


def voice_id_for_speaker(speaker: str | None) -> str | None:
    if not speaker:
        return None
    value = str(speaker).strip()
    if not value:
        return None
    if value.startswith(("builtin:", "clone:")):
        return value
    return f"builtin:{value}"


def default_voice_id(fallback_speaker: str | None = None) -> str:
    configured = os.environ.get("SPEECH_CACHE_VOICE", "").strip()
    if configured:
        return voice_id_for_speaker(configured) or f"builtin:{configured}"
    if fallback_speaker:
        return voice_id_for_speaker(fallback_speaker) or "builtin:default"
    return "builtin:default"


def _cached_response_cls():
    try:
        from tts_cache import CachedTTSResponse
    except ImportError:
        from webapp.tts_cache import CachedTTSResponse
    return CachedTTSResponse


class PrerenderedSpeechStore:
    """Mongo metadata collection + GridFS PCM bucket."""

    def __init__(self, uri=None, db_name=None, collection_name=None,
                 bucket_name=None, client=None, db=None,
                 server_selection_timeout_ms=1500):
        self._uri = uri or configured_mongodb_uri()
        self._db_name = db_name or configured_db_name()
        self._collection_name = collection_name or os.environ.get(
            "SPEECH_CACHE_COLLECTION", DEFAULT_COLLECTION)
        self._bucket_name = bucket_name or os.environ.get(
            "SPEECH_CACHE_GRIDFS_BUCKET", DEFAULT_GRIDFS_BUCKET)
        self._timeout_ms = int(server_selection_timeout_ms)
        self._client = client
        self._db = db
        self._collection = None
        self._gridfs = None
        self._lock = threading.Lock()
        self._indexes_ready = False

    def _connect(self):
        if self._collection is not None and self._gridfs is not None:
            return
        with self._lock:
            if self._collection is not None and self._gridfs is not None:
                return
            if self._db is None:
                from pymongo import MongoClient
                client = self._client or MongoClient(
                    self._uri,
                    serverSelectionTimeoutMS=self._timeout_ms,
                    connectTimeoutMS=self._timeout_ms,
                )
                client.admin.command("ping")
                self._client = client
                self._db = client[self._db_name]
            from gridfs import GridFS
            self._collection = self._db[self._collection_name]
            self._gridfs = GridFS(self._db, collection=self._bucket_name)
            if not self._indexes_ready:
                self._collection.create_index(
                    [
                        ("text_hash", 1),
                        ("voice_id", 1),
                        ("tts_language", 1),
                        ("corpus_version", 1),
                    ],
                    unique=True,
                    name="uniq_phrase_voice_language_version",
                )
                self._collection.create_index(
                    [
                        ("voice_id", 1),
                        ("tts_language", 1),
                        ("corpus_version", 1),
                        ("status", 1),
                    ],
                    name="voice_language_version_status",
                )
                self._indexes_ready = True

    def close(self):
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
        self._client = None
        self._db = None
        self._collection = None
        self._gridfs = None
        self._indexes_ready = False

    def exists(self, text, voice_id, language, corpus_version=None):
        self._connect()
        version = corpus_version or configured_corpus_version()
        tts_language = resolve_tts_language(language)
        doc = self._collection.find_one(
            {
                "text_hash": speech_text_hash(text),
                "voice_id": voice_id,
                "tts_language": tts_language,
                "corpus_version": version,
                "status": "ready",
            },
            {"_id": 1},
        )
        return doc is not None

    def _delete_doc(self, doc):
        audio_id = doc.get("audio_id")
        if audio_id is not None:
            try:
                self._gridfs.delete(audio_id)
            except Exception:
                pass
        try:
            self._collection.delete_one({"_id": doc["_id"]})
        except Exception:
            pass

    def put(self, text, language, voice_id, speaker, pcm, corpus_version=None,
            metadata=None, force=False):
        if not text or not voice_id:
            raise ValueError("text and voice_id are required")
        if not isinstance(pcm, (bytes, bytearray)):
            raise TypeError("pcm must be bytes")
        pcm = bytes(pcm)
        if len(pcm) == 0 or len(pcm) % 2:
            raise ValueError("pcm must contain 16-bit samples")
        self._connect()
        version = corpus_version or configured_corpus_version()
        tts_language = resolve_tts_language(language)
        text_hash = speech_text_hash(text)
        query = {
            "text_hash": text_hash,
            "voice_id": voice_id,
            "tts_language": tts_language,
            "corpus_version": version,
        }
        existing = self._collection.find_one(query)
        if existing is not None:
            if existing.get("status") == "ready" and not force:
                return {
                    "status": "exists",
                    "document_id": str(existing["_id"]),
                    "audio_id": str(existing.get("audio_id")),
                }
            self._delete_doc(existing)

        meta = dict(metadata or {})
        audio_id = self._gridfs.put(
            pcm,
            filename=(
                f"{text_hash[:16]}_{voice_id.replace(':', '_')}_"
                f"{tts_language}.pcm"
            ),
            content_type="audio/pcm",
        )
        now = datetime.now(timezone.utc)
        duration_s = len(pcm) / float(2 * SAMPLE_RATE)
        doc = {
            "text": text,
            "normalized_text": normalize_speech_text(text),
            "text_hash": text_hash,
            "intent": meta.get("intent"),
            "kind": meta.get("kind"),
            "variant": meta.get("variant"),
            "language": (language or "en").strip().lower(),
            "tts_language": tts_language,
            "voice_id": voice_id,
            "speaker": speaker,
            "audio_id": audio_id,
            "sample_rate": SAMPLE_RATE,
            "channels": CHANNELS,
            "format": "pcm_s16le",
            "duration_s": duration_s,
            "size_bytes": len(pcm),
            "corpus_version": version,
            "model_name": meta.get("model_name"),
            "status": "ready",
            "attempts": int(meta.get("attempts") or 1),
            "error": None,
            "pcm_sha256": hashlib.sha256(pcm).hexdigest(),
            "created_at": now,
            "updated_at": now,
        }
        try:
            result = self._collection.insert_one(doc)
        except Exception:
            self._gridfs.delete(audio_id)
            if not force:
                existing = self._collection.find_one(query)
                if existing is not None:
                    return {
                        "status": "exists",
                        "document_id": str(existing["_id"]),
                        "audio_id": str(existing.get("audio_id")),
                    }
            raise
        return {
            "status": "stored",
            "document_id": str(result.inserted_id),
            "audio_id": str(audio_id),
            "duration_s": duration_s,
        }

    def record_failure(self, text, language, voice_id, speaker, error,
                       corpus_version=None, attempts=1, metadata=None):
        self._connect()
        version = corpus_version or configured_corpus_version()
        tts_language = resolve_tts_language(language)
        text_hash = speech_text_hash(text)
        now = datetime.now(timezone.utc)
        meta = dict(metadata or {})
        self._collection.update_one(
            {
                "text_hash": text_hash,
                "voice_id": voice_id,
                "tts_language": tts_language,
                "corpus_version": version,
            },
            {
                "$set": {
                    "text": text,
                    "normalized_text": normalize_speech_text(text),
                    "text_hash": text_hash,
                    "intent": meta.get("intent"),
                    "kind": meta.get("kind"),
                    "variant": meta.get("variant"),
                    "language": (language or "en").strip().lower(),
                    "tts_language": tts_language,
                    "voice_id": voice_id,
                    "speaker": speaker,
                    "corpus_version": version,
                    "status": "failed",
                    "attempts": int(attempts),
                    "error": str(error)[:1000],
                    "updated_at": now,
                },
                "$setOnInsert": {"created_at": now},
            },
            upsert=True,
        )

    def load_voice(self, voice_id, languages=None, corpus_version=None):
        self._connect()
        version = corpus_version or configured_corpus_version()
        requested = tuple(languages or configured_languages())
        tts_languages = sorted({resolve_tts_language(lang) for lang in requested})
        cursor = self._collection.find(
            {
                "voice_id": voice_id,
                "tts_language": {"$in": tts_languages},
                "corpus_version": version,
                "status": "ready",
            },
            {
                "text": 1,
                "tts_language": 1,
                "language": 1,
                "audio_id": 1,
                "sample_rate": 1,
                "duration_s": 1,
            },
        )
        response_cls = _cached_response_cls()
        entries = {}
        for doc in cursor:
            try:
                audio_id = doc.get("audio_id")
                if audio_id is None:
                    continue
                pcm = self._gridfs.get(audio_id).read()
                if not pcm:
                    continue
                sample_rate = int(doc.get("sample_rate") or SAMPLE_RATE)
                duration_s = float(
                    doc.get("duration_s") or (len(pcm) / float(2 * sample_rate)))
                tts_language = doc.get("tts_language") or "en"
                key = speech_cache_key(doc["text"], voice_id, tts_language)
                entries[key] = response_cls(
                    pcm,
                    sample_rate,
                    duration_s,
                    voice_id,
                    tts_language,
                )
            except Exception as exc:
                print(
                    f"[speech-cache] skipping corrupt clip "
                    f"{doc.get('audio_id')}: {exc}",
                    flush=True,
                )
        return entries

    def existing_keys(self, voice_id, languages=None, corpus_version=None):
        self._connect()
        query = {
            "voice_id": voice_id,
            "corpus_version": corpus_version or configured_corpus_version(),
            "status": "ready",
        }
        if languages:
            query["tts_language"] = {
                "$in": sorted({resolve_tts_language(x) for x in languages})
            }
        return {
            (doc.get("text_hash"), doc.get("tts_language"))
            for doc in self._collection.find(
                query, {"text_hash": 1, "tts_language": 1})
        }

    def count(self, voice_id=None, languages=None, corpus_version=None):
        self._connect()
        query = {
            "corpus_version": corpus_version or configured_corpus_version(),
            "status": "ready",
        }
        if voice_id:
            query["voice_id"] = voice_id
        if languages:
            query["tts_language"] = {
                "$in": sorted({resolve_tts_language(x) for x in languages})
            }
        return self._collection.count_documents(query)


class PrerenderedSpeechCache:
    """In-memory exact cache that keeps only one active voice at a time."""

    def __init__(self, store=None, voice_id=None, languages=None,
                 corpus_version=None):
        self._store = store or PrerenderedSpeechStore()
        self._requested_voice_id = voice_id or default_voice_id()
        self._languages = tuple(languages or configured_languages())
        self._corpus_version = corpus_version or configured_corpus_version()
        self._entries = {}
        self._active_voice_id = None
        self._missing_voices = set()
        self._lock = threading.RLock()
        self._load_lock = threading.Lock()
        self._stats = {
            "hits": 0,
            "misses": 0,
            "voice_switches": 0,
            "voice_load_failures": 0,
            "preload_ms": None,
            "loaded_at": None,
            "last_evicted_voice": None,
            "last_evicted_entries": 0,
            "last_error": None,
        }

    @property
    def active_voice_id(self):
        with self._lock:
            return self._active_voice_id

    @property
    def requested_voice_id(self):
        return self._requested_voice_id

    @property
    def languages(self):
        return self._languages

    @property
    def corpus_version(self):
        return self._corpus_version

    def configure(self, voice_id=None, languages=None, corpus_version=None):
        if voice_id:
            self._requested_voice_id = voice_id
        if languages:
            self._languages = tuple(languages)
        if corpus_version:
            self._corpus_version = corpus_version
        if voice_id:
            with self._lock:
                self._missing_voices.discard(voice_id)

    def _load_entries(self, voice_id):
        try:
            return self._store.load_voice(
                voice_id,
                languages=self._languages,
                corpus_version=self._corpus_version,
            )
        except Exception as exc:
            with self._lock:
                self._stats["last_error"] = repr(exc)
            print(
                f"[speech-cache] failed to load voice {voice_id}: {exc}",
                flush=True,
            )
            return None

    def _swap(self, voice_id, entries):
        with self._lock:
            old_entries = self._entries
            old_voice = self._active_voice_id
            old_count = len(old_entries)
            self._entries = entries
            self._active_voice_id = voice_id
            self._stats["loaded_at"] = time.time()
            if old_voice and old_voice != voice_id:
                self._stats["voice_switches"] += 1
                self._stats["last_evicted_voice"] = old_voice
                self._stats["last_evicted_entries"] = old_count
                old_entries.clear()
            elif old_voice == voice_id:
                old_entries.clear()
        if old_voice and old_voice != voice_id:
            print(
                f"[speech-cache] switched voice {old_voice} -> {voice_id} "
                f"({len(entries)} clips); evicted {old_count} old clips",
                flush=True,
            )
        else:
            print(
                f"[speech-cache] loaded voice {voice_id} "
                f"({len(entries)} clips)",
                flush=True,
            )

    def preload(self, voice_id=None):
        target = voice_id or self._requested_voice_id
        if not target:
            return 0
        with self._load_lock:
            if self._active_voice_id == target and self._entries:
                return len(self._entries)
            t0 = time.perf_counter()
            entries = self._load_entries(target)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self._stats["preload_ms"] = round(elapsed_ms, 1)
            if not entries:
                if entries is None:
                    with self._lock:
                        self._stats["voice_load_failures"] += 1
                        self._missing_voices.add(target)
                else:
                    with self._lock:
                        self._missing_voices.add(target)
                    print(
                        f"[speech-cache] no pre-rendered clips for {target}",
                        flush=True,
                    )
                return 0
            self._requested_voice_id = target
            self._swap(target, entries)
            return len(entries)

    def ensure_voice(self, voice_id):
        target = voice_id_for_speaker(voice_id) if voice_id else None
        if not target:
            return False
        if target.startswith("clone:"):
            return False
        with self._lock:
            if target == self._active_voice_id:
                return True
            if target in self._missing_voices:
                return False
        with self._load_lock:
            with self._lock:
                if target == self._active_voice_id:
                    return True
                if target in self._missing_voices:
                    return False
            entries = self._load_entries(target)
            if not entries:
                with self._lock:
                    if entries is None:
                        self._stats["voice_load_failures"] += 1
                    self._missing_voices.add(target)
                return False
            self._requested_voice_id = target
            self._swap(target, entries)
            return True

    def lookup(self, key, count_miss=True):
        with self._lock:
            resp = self._entries.get(key)
            if resp is not None:
                self._stats["hits"] += 1
                return resp
            if count_miss:
                self._stats["misses"] += 1
            return None

    def contains(self, key):
        with self._lock:
            return key in self._entries

    def clear(self):
        with self._lock:
            self._entries.clear()
            self._active_voice_id = None
            self._missing_voices.clear()

    def stats(self):
        with self._lock:
            nbytes = sum(len(resp.pcm) for resp in self._entries.values())
            return {
                "enabled": os.environ.get("SPEECH_CACHE_ENABLED", "1") != "0",
                "configured_voice_id": self._requested_voice_id,
                "active_voice_id": self._active_voice_id,
                "languages": list(self._languages),
                "corpus_version": self._corpus_version,
                "entries": len(self._entries),
                "bytes": nbytes,
                "hits": self._stats["hits"],
                "misses": self._stats["misses"],
                "voice_switches": self._stats["voice_switches"],
                "voice_load_failures": self._stats["voice_load_failures"],
                "preload_ms": self._stats["preload_ms"],
                "loaded_at": self._stats["loaded_at"],
                "last_evicted_voice": self._stats["last_evicted_voice"],
                "last_evicted_entries": self._stats["last_evicted_entries"],
                "missing_voices": sorted(self._missing_voices),
                "last_error": self._stats["last_error"],
            }


_RUNTIME_CACHE = None
_RUNTIME_LOCK = threading.Lock()


def get_runtime_cache():
    global _RUNTIME_CACHE
    if _RUNTIME_CACHE is None:
        with _RUNTIME_LOCK:
            if _RUNTIME_CACHE is None:
                _RUNTIME_CACHE = PrerenderedSpeechCache()
    return _RUNTIME_CACHE


def set_runtime_cache(cache):
    global _RUNTIME_CACHE
    with _RUNTIME_LOCK:
        _RUNTIME_CACHE = cache
    return cache
