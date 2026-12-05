"""Metadata-only MLflow tracing. Off by default; never raises into the app.

Spans carry only numbers, bools, enum values and short names (see ALLOWED).
Question, prompt and answer text must never be passed here.
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import logging
import os
import threading

log = logging.getLogger(__name__)

# --- SDK settings (mlflow 3.17 names); change only here -------------------
ENV_FILE = os.path.join(os.path.expanduser("~"), ".config", "mlflow", "client.env")
EXPERIMENT = "papermill"
CRED_KEYS = ("MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD")
SDK_SETTINGS = {
    "MLFLOW_ENABLE_ASYNC_TRACE_LOGGING": "true",
    "MLFLOW_ASYNC_TRACE_LOGGING_MAX_QUEUE_SIZE": "50",
    "MLFLOW_HTTP_REQUEST_TIMEOUT": "2",  # also bounds exit (in-flight export)
    "MLFLOW_HTTP_REQUEST_MAX_RETRIES": "0",
    "MLFLOW_ASYNC_TRACE_LOGGING_RETRY_TIMEOUT": "3",  # default 500 s of export retries
}
# ---------------------------------------------------------------------------

MAX_STR = 128
_ENTRIES = {"spa_chat", "cli_chat", "draft_section", "rewrite_section"}
_MODES = {"vector", "tree", "wiki"}
_KINDS = {"vector", "tree", "wiki", "image"}
_BILLING = {"local", "api", "unknown"}

_GENERATE = {"provider", "model", "backend_url_host", "prompt_tokens", "completion_tokens",
             "tokens_exact", "ttft_ms", "tokens_per_sec", "max_tokens", "billing"}
ALLOWED = {
    "answer": {"entry", "mode", "section_id", "prompt_template", "prompt_hash",
               "history_turns", "input_warnings"},
    "retrieve": {"top_k", "n_chunks", "chunks", "source_filter_count"},
    "build_prompt": {"context_chars", "context_truncated", "est_prompt_tokens"},
    "generate": _GENERATE,
    "llm_call": _GENERATE,
}
# String-valued keys and their enum (None = free but <=128 chars).
STRING_KEYS = {"entry": _ENTRIES, "mode": _MODES, "billing": _BILLING, "section_id": None,
               "prompt_template": None, "prompt_hash": None, "provider": None,
               "model": None, "backend_url_host": None, "error_class": None}
_CHUNK_KEYS = ("kind", "source_pdf", "page_start", "chunk_index", "distance")

_lock = threading.Lock()
_state = {"sdk": None, "ready": False, "warned": False}
_current = contextvars.ContextVar("papermill_trace_current", default=None)


def _reset_for_tests():
    _state.update(sdk=None, ready=False, warned=False)
    _current.set(None)


def _set_sdk(obj):
    _state.update(sdk=obj, ready=True)


def _warn_once(msg):
    if not _state["warned"]:
        _state["warned"] = True
        log.warning(msg)


def _load_env_file():
    with open(ENV_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            if k in CRED_KEYS and k not in os.environ:
                os.environ[k] = v.strip().strip('"').strip("'")


class _MlflowAdapter:
    """mlflow behind a gate: no spans until import + experiment are done.

    Both are slow (import ~0.35 s; set_experiment is a network call), so they
    run in a daemon thread; answers before it finishes are not traced.
    """

    def __init__(self, importer=None):
        self._importer = importer or (lambda: __import__("mlflow"))
        self._m = None
        self.ready = threading.Event()
        self.failed = False

    def resolve(self):
        try:
            m = self._importer()
            _bound_exit_flush()
            m.set_experiment(EXPERIMENT)
            self._m = m
            self.ready.set()
        except Exception as e:
            self.failed = True
            _warn_once(f"tracing disabled: {type(e).__name__}")

    def start(self):
        threading.Thread(target=self.resolve, name="papermill-tracing-init", daemon=True).start()
        return self

    def start_span(self, name, parent=None, attributes=None):
        if not self.ready.is_set():
            raise RuntimeError("experiment not ready")
        if parent is None and name != "answer":
            raise RuntimeError("no stray roots")
        return self._m.start_span_no_context(name, parent_span=parent, attributes=attributes)


def _drop_queue_at_exit(q):
    """Exit hook for mlflow's export queue: drop queued traces, do not wait.

    mlflow's own hook joins the queue; with the server blackholed that hung
    the CLI ~49 s at exit. In-flight exports still end within the HTTP timeout.
    """
    import queue as _queue
    try:
        with q._lock:
            q._is_active = False
            q._stop_event.set()
        while True:
            q._queue.get_nowait()
            q._queue.task_done()
    except _queue.Empty:
        pass
    except Exception:
        pass


def _bound_exit_flush():
    try:
        from mlflow.tracing.export.async_export_queue import AsyncTraceExportQueue
        # Patched before any queue exists, so its atexit bound method picks this up.
        AsyncTraceExportQueue._at_exit_callback = _drop_queue_at_exit
    except Exception:
        pass


def _load_sdk():
    """Configure env and start the background resolver; never blocks."""
    try:
        _load_env_file()
        os.environ.update(SDK_SETTINGS)  # forced: async export must not be turned off
        return _MlflowAdapter().start()
    except Exception as e:
        _warn_once(f"tracing disabled: {type(e).__name__}")
        return None


def _sdk():
    if _state["ready"]:
        return _state["sdk"]
    with _lock:
        if not _state["ready"]:
            _state["sdk"] = _load_sdk()
            _state["ready"] = True
            if _state["sdk"] is None:
                _warn_once("tracing enabled but SDK unavailable; tracing is off")
    return _state["sdk"]


def enabled() -> bool:
    if os.environ.get("PAPERMILL_TRACING") != "1":
        return False
    sdk = _sdk()
    return sdk is not None and not getattr(sdk, "failed", False)


def _clean_value(key, v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) or v is None:
        return v
    if isinstance(v, str):
        if key not in STRING_KEYS or len(v) > MAX_STR:
            raise ValueError
        enum = STRING_KEYS[key]
        if enum is not None and v not in enum:
            raise ValueError
        return v
    raise ValueError


def _clean_chunks(chunks):
    out = []
    for c in chunks or []:
        d = {}
        for k in _CHUNK_KEYS:
            if k not in c:
                continue
            v = c[k]
            if k == "kind":
                if v in _KINDS:
                    d[k] = v
            elif k == "source_pdf":
                if v is None or (isinstance(v, str) and len(v) <= MAX_STR):
                    d[k] = v
            elif v is None or (isinstance(v, (int, float)) and not isinstance(v, str)):
                d[k] = v
        out.append(d)
    return out


def _known_section(v):
    """True only for ids in the outline: client-supplied ids can carry free text."""
    try:
        from core import paper_structure
        return isinstance(v, str) and v in paper_structure._OUTLINE_INDEX
    except Exception:
        return False


def set_meta(span, **kv) -> None:
    try:
        name = getattr(span, "name", None)
        allowed = ALLOWED.get(name, set()) | {"error_class"}
        for k, v in kv.items():
            if k not in allowed:
                continue
            try:
                if k == "section_id" and not _known_section(v):
                    continue
                if k == "chunks":
                    if not isinstance(v, list):
                        continue
                    v = _clean_chunks(v)
                else:
                    v = _clean_value(k, v)
            except ValueError:
                continue
            span.set_attribute(k, v)
    except Exception:
        pass


def chunk_meta(chunks, kind):
    out = []
    for c in chunks or []:
        dist = c.get("_distance", c.get("distance"))
        src = c.get("source_pdf")
        if isinstance(src, str):
            src = os.path.basename(src.replace("\\", "/"))
        hint = c.get("section_hint")
        k = "image" if isinstance(hint, str) and hint.startswith("image:") else kind
        out.append({"kind": k, "source_pdf": src,
                    "page_start": c.get("page_start"),
                    "chunk_index": c.get("chunk_index"), "distance": dist})
    return out


def prompt_hash(template_name):
    try:
        from core import prompts
        text = getattr(prompts, template_name)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    except Exception:
        return ""


class _Handle:
    """Span wrapper; a no-op when span is None."""

    def __init__(self, name, span=None):
        self.name = name
        self.span = span

    def set(self, **kv):
        if self.span is not None:
            set_meta(self, **kv)

    def set_attribute(self, k, v):
        self.span.set_attribute(k, v)


@contextlib.contextmanager
def _span(name, parent, meta):
    handle = _Handle(name)
    sdk = _sdk() if enabled() else None
    if sdk is not None:
        try:
            if parent is None:
                parent = _current.get()
            handle.span = sdk.start_span(name, parent=getattr(parent, "span", None))
            handle.set(**meta)
        except Exception:
            handle.span = None
    token = _current.set(handle if handle.span is not None else _current.get())
    try:
        yield handle
    except BaseException as e:
        _finish(handle, e)
        raise
    else:
        _finish(handle, None)
    finally:
        try:
            _current.reset(token)
        except ValueError:
            pass


def _finish(handle, exc):
    sp = handle.span
    if sp is None:
        return
    try:
        if exc is not None:
            sp.set_attribute("error_class", type(exc).__name__[:MAX_STR])
            sp.set_status("ERROR")
    except Exception:
        pass
    try:
        sp.end()
    except Exception:
        pass


def current():
    """The innermost live span handle, or None (also None when tracing is off)."""
    return _current.get()


def answer_trace(entry, **meta):
    return _span("answer", None, {"entry": entry, **meta})


def step(name, parent=None, **meta):
    return _span(name, parent, meta)


# --- Explicit handles: for spans that outlive one thread (SPA streaming) ---

def open_span(name, parent=None, **meta):
    """Start a span not tied to a with-block; None when tracing is off or fails.

    The caller must end it with close_span(), possibly from another thread.
    """
    if not enabled():
        return None
    try:
        handle = _Handle(name, _sdk().start_span(name, parent=getattr(parent, "span", None)))
        handle.set(**meta)
        return handle
    except Exception:
        return None


def close_span(handle, exc=None):
    if handle is not None:
        _finish(handle, exc)


@contextlib.contextmanager
def activate(handle):
    """Make handle the context parent for this block (same thread only)."""
    if handle is None:
        yield
        return
    token = _current.set(handle)
    try:
        yield
    finally:
        _current.reset(token)
