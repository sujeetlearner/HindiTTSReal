# TTSCache — port of omChauhanDev/pipecat-tts-cache backend semantics
# (BSD-2-Clause, https://github.com/omChauhanDev/pipecat-tts-cache), adapted
# from its asyncio `MemoryCacheBackend` to Flask's threaded (sync) model.
#
# Faithful behaviors: LRU OrderedDict with popitem(last=False) eviction, TTL
# with "ttl <= 0 or None means never expire", expired-on-read deletes + counts
# a miss, namespace clear via "{namespace}:" key prefix, stats dict with the
# same field names (type/size/max_size/hits/misses/evictions/hit_rate).
#
# Extension for this app: stores finished int16 PCM payload with metadata so
# /stream replays straight from RAM (~0.1ms scale), plus an accumulation of
# saved synth calls / audio seconds for the stats endpoint.
#
# NOTE: pipecat-tts-cache also ships a Redis backend for multi-process
# deployments; this single-process app uses the memory backend only (no new
# dependencies).

import threading
import time
from collections import OrderedDict
from typing import Optional


class CachedTTSResponse:
    """Tiny data holder mirroring pipecat_tts_cache.models.CachedTTSResponse."""

    __slots__ = ("pcm", "sample_rate", "audio_s", "voice_id", "language", "created")

    def __init__(self, pcm: bytes, sample_rate: int, audio_s: float,
                 voice_id: str = "", language: str = ""):
        self.pcm = pcm
        self.sample_rate = sample_rate
        self.audio_s = audio_s
        self.voice_id = voice_id
        self.language = language
        self.created = time.time()


class TTSCache:
    """Sync LRU + TTL cache of cached TTS responses (memory backend)."""

    def __init__(self, max_size: int = 1000, default_ttl: Optional[int] = 86400):
        self._cache: "OrderedDict[str, tuple[CachedTTSResponse, float]]" = OrderedDict()
        self._max_size = max(1, max_size)
        self._default_ttl = default_ttl
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._saved_calls = 0
        self._saved_audio_s = 0.0
        self._disk_hits = 0

    # -- internal key shaping (namespace prefix, backend semantics) ----------
    @staticmethod
    def _ns_key(key: str, namespace: Optional[str]) -> str:
        return f"{namespace}:{key}" if namespace else key

    # -- core API ------------------------------------------------------------
    def get(self, key: str, namespace: Optional[str] = None) -> Optional[CachedTTSResponse]:
        """Retrieval with TTL check; None if miss or expired."""
        with self._lock:
            k = self._ns_key(key, namespace)
            if k not in self._cache:
                self._misses += 1
                return None
            response, expiry = self._cache[k]
            if expiry > 0 and time.time() > expiry:
                del self._cache[k]
                self._misses += 1
                return None
            self._cache.move_to_end(k)
            self._hits += 1
            self._saved_calls += 1
            self._saved_audio_s += response.audio_s
            return response

    def set(self, key: str, response: CachedTTSResponse,
            ttl: Optional[int] = None, namespace: Optional[str] = None) -> bool:
        """Store a response. ttl omitted -> class default; <=0 -> no expiry."""
        with self._lock:
            try:
                eff_ttl = self._default_ttl if ttl is None else ttl
                expiry = time.time() + eff_ttl if eff_ttl and eff_ttl > 0 else 0.0
                k = self._ns_key(key, namespace)
                if len(self._cache) >= self._max_size and k not in self._cache:
                    self._cache.popitem(last=False)
                    self._evictions += 1
                self._cache[k] = (response, expiry)
                self._cache.move_to_end(k)
                return True
            except Exception:
                return False

    # -- app-level accounting for disk fallback populates ---------------------
    def count_disk_hit(self, response: Optional[CachedTTSResponse]) -> None:
        """Count a hit that was served via the durable disk layer."""
        if response is None:
            return
        self._hits += 1
        self._disk_hits += 1
        self._saved_calls += 1
        self._saved_audio_s += response.audio_s

    def delete(self, key: str, namespace: Optional[str] = None) -> bool:
        with self._lock:
            k = self._ns_key(key, namespace)
            if k in self._cache:
                del self._cache[k]
                return True
            return False

    def clear(self, namespace: Optional[str] = None) -> int:
        """Clear all entries, or those under `namespace:*. Returns count."""
        with self._lock:
            if namespace is None:
                count = len(self._cache)
                self._cache.clear()
                self._saved_calls = 0
                self._saved_audio_s = 0.0
                return count
            prefix = f"{namespace}:"
            doomed = [k for k in self._cache if k.startswith(prefix)]
            for k in doomed:
                del self._cache[k]
            return len(doomed)

    def exists(self, key: str, namespace: Optional[str] = None) -> bool:
        with self._lock:
            k = self._ns_key(key, namespace)
            if k not in self._cache:
                return False
            _, expiry = self._cache[k]
            if expiry > 0 and time.time() > expiry:
                del self._cache[k]
                return False
            return True

    def stats(self) -> dict:
        with self._lock:
            total = self._hits + self._misses
            nbytes = sum(r.pcm.__sizeof__() for r, _ in self._cache.values())
            return {
                "type": "memory",   # backend type, pipecat-tts-cache naming
                "size": len(self._cache),
                "max_size": self._max_size,
                "backend_hits": self._hits,
                "backend_misses": self._misses,
                "evictions": self._evictions,
                "hit_rate": self._hits / total if total > 0 else 0.0,
                "saved_calls": self._saved_calls,
                "saved_audio_seconds": round(self._saved_audio_s, 1),
                "bytes": nbytes,
                "disk_hits": self._disk_hits,
                "ttl_seconds": self._default_ttl,
            }

    def close(self) -> None:
        with self._lock:
            self._cache.clear()
