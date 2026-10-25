# SemanticCache (query-side) — between ASR and Brain.
#
# Purpose (per architecture): same/similar utterance -> replay the Brain's
# past reply directly, skipping the LLM entirely (latency + cost win).
#
#   sc = SemanticCache(persist_path="agent/cache_store.jsonl")
#   sc.lookup("what are your hours")   -> "..." | None   (cos>=0.90, MiniLM)
#   sc.add(text, reply)

import json
import os
import re
import threading

import numpy as np

_SIMILARITY_THRESHOLD = float(os.environ.get("SEMANTIC_THRESHOLD", "0.90"))

_FOREIGN_SCRIPT = re.compile(
    "[\u0400-\u04FF\u0370-\u03FF\u05D0-\u05EA\u3040-\u30FF\u4E00-\u9FFF"
    "\uAC00-\uD7AF\u0E00-\u0E7F\u1780-\u17FF\u1000-\u109F\u0600-\u06FF]")
_DEVA = re.compile(r"[\u0900-\u097F]")


def _ok_reply(reply: str) -> bool:
    """Junk-repetition guard: never admit/replay degenerate synth text."""
    out, prev = [], "\0"
    for w in (reply or "").split():
        if w != prev:
            out.append(w)
        prev = w
    words = out
    if len(words) < 2 or sum(map(len, words)) < 8 or _FOREIGN_SCRIPT.search(" ".join(words)):
        return False
    uniq = len(set(words))
    if len(words) >= 3 and uniq == 1:
        return False
    if len(words) >= 6 and uniq <= len(words) // 3:
        return False
    return True


def _ok_text(text: str) -> bool:
    """Don't index garbage transcripts (whisper loops pollute retrieval)."""
    out, prev = [], "\0"
    for w in (text or "").split():
        if w != prev:
            out.append(w)
        prev = w
    if len(out) < 3:
        return False
    return len(set(out)) >= max(2, len(out) // 2)


def _norm(text: str) -> str:
    t = text.lower().strip()
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"[^\w\s\u0900-\u097F]", "", t)  # keep Devanagari too
    return t


class SemanticCache:
    def __init__(self, persist_path: str | None = None, device: str | None = None):
        self._lock = threading.Lock()
        self._keys: list[np.ndarray] = []   # embeddings
        self._replies: list[str] = []
        self._langs: list[str | None] = []  # entry language (None = legacy)
        self.persist_path = persist_path
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2",
            device=device or ("mps" if __import__("torch").backends.mps.is_available() else "cpu"))
        if persist_path and os.path.exists(persist_path):
            self._load()

    def _embed(self, text: str) -> np.ndarray:
        return self.model.encode(_norm(text), normalize_embeddings=True)

    # -- persistence ----------------------------------------------------------
    def _load(self):
        try:
            with open(self.persist_path, "r", encoding="utf-8") as f:
                for line in f:
                    obj = json.loads(line)
                    if not (obj.get("text") and obj.get("reply")):
                        continue
                    if not (_ok_reply(obj["reply"]) and _ok_text(obj["text"])):
                        continue  # silently drop legacy junk entries
                    if not obj.get("lang"):
                        continue  # legacy entries have no lang tag: can replay foreign audio
                    self._keys.append(np.asarray(obj["vec"], dtype=np.float32))
                    self._replies.append(obj["reply"])
                    self._langs.append(obj.get("lang"))
        except Exception:
            pass

    def _append(self, text: str, reply: str, vec: np.ndarray, lang: str | None):
        if not self.persist_path:
            return
        try:
            os.makedirs(os.path.dirname(self.persist_path) or ".", exist_ok=True)
            with open(self.persist_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"text": text, "reply": reply, "lang": lang,
                                    "vec": vec.tolist()}, ensure_ascii=False) + "\n")
        except Exception:
            pass

    # -- API --------------------------------------------------------------------
    def lookup(self, text: str, lang: str | None = None) -> str | None:
        with self._lock:
            if not self._keys:
                return None
            v = self._embed(text)
            best_i, best_s = -1, 0.0
            for i, k in enumerate(self._keys):
                if lang and self._langs[i] and self._langs[i] != lang:
                    continue  # don't replay another language's reply
                s = float(np.dot(v, k))
                if s > best_s:
                    best_i, best_s = i, s
            if best_i >= 0 and best_s >= _SIMILARITY_THRESHOLD:
                return self._replies[best_i]
            return None

    def add(self, text: str, reply: str, lang: str | None = None):
        if not (_ok_reply(reply) and _ok_text(text)):
            return  # junk transcript or junk reply never poisons the cache
        with self._lock:
            self._keys.append(self._embed(text))
            self._replies.append(reply)
            self._langs.append(lang)
            self._append(text, reply, self._keys[-1], lang)
