import collections
import contextlib
import contextvars
import json
import logging
import os
import threading
import time
import uuid

_LOGGER_NAME = "rule_agent.debug"
_TRACE = contextvars.ContextVar("rule_agent_debug_trace", default=None)
_CONFIG_LOCK = threading.Lock()
_CONFIGURED = False


class TraceHandle:
    __slots__ = ("trace_id", "token", "started")

    def __init__(self, trace_id, token, started):
        self.trace_id = trace_id
        self.token = token
        self.started = started


def enabled():
    return os.environ.get("RULE_AGENT_DEBUG", "1") != "0"


def debug_log_path():
    path = os.environ.get("RULE_AGENT_DEBUG_LOG")
    if path is None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(root, "logs", "rule_agent_debug.log")
    return (path or "").strip()


def _configure():
    global _CONFIGURED
    if _CONFIGURED:
        return
    with _CONFIG_LOCK:
        if _CONFIGURED:
            return
        logger = logging.getLogger(_LOGGER_NAME)
        logger.setLevel(logging.INFO)
        logger.propagate = False
        if not logger.handlers:
            formatter = logging.Formatter(
                "%(asctime)s [RULE-DEBUG] %(message)s")
            if os.environ.get("RULE_AGENT_DEBUG_STDOUT", "1") != "0":
                stream_handler = logging.StreamHandler()
                stream_handler.setFormatter(formatter)
                logger.addHandler(stream_handler)
            path = debug_log_path()
            if path:
                try:
                    os.makedirs(
                        os.path.dirname(path) or ".", exist_ok=True)
                    file_handler = logging.FileHandler(
                        path, encoding="utf-8")
                    file_handler.setFormatter(formatter)
                    logger.addHandler(file_handler)
                except Exception as exc:
                    print(
                        f"[rule-debug] file handler unavailable: {exc}",
                        flush=True)
        _CONFIGURED = True


def _sanitize(value, depth=0):
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        if len(value) <= 2000:
            return value
        return value[:2000] + "...<truncated>"
    if depth >= 5:
        return repr(value)[:500]
    if isinstance(value, dict):
        return {
            str(key): _sanitize(item, depth + 1)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize(item, depth + 1) for item in list(value)[:100]]
    if isinstance(value, (set, frozenset)):
        return [
            _sanitize(item, depth + 1)
            for item in sorted(value, key=str)[:100]
        ]
    if hasattr(value, "item"):
        try:
            return _sanitize(value.item(), depth + 1)
        except Exception:
            pass
    if hasattr(value, "intent") and hasattr(value, "responses"):
        return {
            "rule_intent": getattr(value, "intent", None),
            "category": getattr(value, "category", None),
        }
    return repr(value)[:500]


def _emit(ctx, stage, fields):
    if not enabled():
        return
    _configure()
    ctx["seq"] = int(ctx.get("seq", 0)) + 1
    record = {
        "trace_id": ctx.get("id"),
        "seq": ctx["seq"],
        "stage": stage,
    }
    record.update(_sanitize(fields or {}))
    started = ctx.get("started")
    if started is not None:
        record["t_ms"] = round((time.perf_counter() - started) * 1000, 1)
    try:
        message = json.dumps(record, ensure_ascii=False, default=str)
    except Exception:
        message = str(record)
    logging.getLogger(_LOGGER_NAME).info(message)


def has_trace():
    return _TRACE.get() is not None


def current_trace_id():
    ctx = _TRACE.get()
    return ctx.get("id") if ctx else None


def begin_trace(label, **fields):
    trace_id = uuid.uuid4().hex[:8]
    started = time.perf_counter()
    ctx = {
        "id": trace_id,
        "label": label,
        "seq": 0,
        "started": started,
    }
    token = _TRACE.set(ctx)
    handle = TraceHandle(trace_id, token, started)
    _emit(ctx, "trace.start", {"label": label, "fn": label, **fields})
    return handle


def end_trace(handle, **fields):
    if handle is None:
        return
    ctx = _TRACE.get()
    if ctx is None or ctx.get("id") != handle.trace_id:
        return
    elapsed_ms = round((time.perf_counter() - handle.started) * 1000, 1)
    _emit(ctx, "trace.end", {"elapsed_ms": elapsed_ms, **fields})
    try:
        _TRACE.reset(handle.token)
    except ValueError:
        pass


@contextlib.contextmanager
def trace_context(label, **fields):
    handle = begin_trace(label, **fields)
    try:
        yield handle
    except Exception as exc:
        _emit(
            _TRACE.get() or {"id": handle.trace_id, "seq": 0},
            "trace.exception",
            {
                "fn": label,
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
        )
        raise
    finally:
        end_trace(handle)


def trace_event(stage, **fields):
    if not enabled():
        return
    ctx = _TRACE.get()
    if ctx is None:
        ctx = {
            "id": None,
            "label": "event",
            "seq": 0,
            "started": None,
        }
    _emit(ctx, stage, fields)


def tail_log(limit=200):
    path = debug_log_path()
    if not path or not os.path.exists(path):
        return []
    try:
        limit = max(1, min(int(limit), 2000))
    except (TypeError, ValueError):
        limit = 200
    with open(path, encoding="utf-8", errors="replace") as handle:
        return [
            line.rstrip("\n")
            for line in collections.deque(handle, maxlen=limit)
        ]
