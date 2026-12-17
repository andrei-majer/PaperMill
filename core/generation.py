"""LLM generation with RAG context — supports Ollama, Claude, OpenAI, and OpenRouter."""

import contextlib
import json
import logging
import re
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass, field

import config
from core import tracing
from config import (
    SCANNER_SCAN_CHAT_INPUT,
)
from core.prompts import (
    get_prompt,
    format_chunks_as_context,
)
from core.paper_structure import (
    get_section_title,
    get_section_target_words,
    save_section,
    load_section,
)
from core.bibliography import format_refs_for_prompt

logger = logging.getLogger(__name__)


def _get_model(role: str) -> str:
    """Return the model name for *role* ('draft' or 'polish') based on the
    current config.LLM_PROVIDER at call time, so runtime provider switches
    are respected.
    """
    provider = config.LLM_PROVIDER
    is_polish = role == "polish"
    if provider == "ollama":
        return config.OLLAMA_POLISH_MODEL if is_polish else config.OLLAMA_DRAFT_MODEL
    if provider == "claude":
        return config.CLAUDE_POLISH_MODEL if is_polish else config.CLAUDE_DRAFT_MODEL
    if provider == "openai":
        return config.OPENAI_POLISH_MODEL if is_polish else config.OPENAI_DRAFT_MODEL
    if provider == "lmstudio":
        return config.LMSTUDIO_POLISH_MODEL if is_polish else config.LMSTUDIO_DRAFT_MODEL
    if provider == "openrouter":
        return config.OPENROUTER_POLISH_MODEL if is_polish else config.OPENROUTER_DRAFT_MODEL
    return config.OLLAMA_POLISH_MODEL if is_polish else config.OLLAMA_DRAFT_MODEL


@dataclass
class GenerationStats:
    """Performance stats from an LLM generation call."""
    provider: str = ""
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    elapsed_sec: float = 0.0
    tokens_per_sec: float = 0.0


# ── Provider dispatch ─────────────────────────────────────────────────────

def output_budget(preferred: int, minimum: int = 2048) -> int:
    """Clamp a call's max_tokens to the live context size.

    Thinking-on calls want a big output budget (the reasoning trace counts against
    it), but _generate's guard subtracts max_tokens from the context before fitting
    the prompt — on a small local server an 8192 reserve would leave no room for the
    prompt at all. Cap at a quarter of the context, never below `minimum`.
    """
    return max(minimum, min(preferred, _context_limit_tokens() // 4))


def _context_limit_tokens() -> int:
    """Effective context budget for the current provider.

    MAX_CONTEXT_TOKENS (180k) is sized for cloud models. A local llama-server/LM
    Studio instance runs with whatever -c it was started with — usually far less —
    so honor LMSTUDIO_CONTEXT_TOKENS when it's set and the provider is lmstudio.
    Ollama gets OLLAMA_CONTEXT_TOKENS, the same value ollama_options() sends it.
    """
    if config.LLM_PROVIDER == "lmstudio" and config.LMSTUDIO_CONTEXT_TOKENS:
        return config.LMSTUDIO_CONTEXT_TOKENS
    if config.LLM_PROVIDER == "ollama" and config.OLLAMA_CONTEXT_TOKENS:
        return config.OLLAMA_CONTEXT_TOKENS
    return config.MAX_CONTEXT_TOKENS


_BILLING = {"ollama": "local", "lmstudio": "local",
            "claude": "api", "openai": "api", "openrouter": "api"}


def _context_check(system: str, messages: list[dict], max_tokens: int) -> tuple[int, bool]:
    """(estimated prompt tokens, would-be-truncated) using the ~4 chars/token guard."""
    est = (len(system) + sum(len(m.get("content", "")) for m in messages)) // 4
    return est, est + max_tokens > _context_limit_tokens()


def _root_meta(**kv) -> None:
    root = tracing.current()
    if root is not None and root.name == "answer":
        root.set(**kv)


def _set_build_prompt(span, context: str, system: str, messages: list[dict], max_tokens: int) -> None:
    est, truncated = _context_check(system, messages, max_tokens)
    span.set(context_chars=len(context), est_prompt_tokens=est, context_truncated=truncated)


def _generate(
    model: str, system: str, messages: list[dict], max_tokens: int = 4096, disable_thinking: bool = False
) -> tuple[str, GenerationStats]:
    """Generate text via _generate_impl, inside a metadata-only span when a trace is live.

    The span is `llm_call` under a retrieve step (tree/wiki sub-calls), else `generate`.
    Calls outside any trace (ingestion, tree building) are never traced.
    """
    parent = tracing.current()
    if parent is None:
        return _generate_impl(model, system, messages, max_tokens, disable_thinking)
    name = "llm_call" if parent.name == "retrieve" else "generate"
    with tracing.step(name, model=model, max_tokens=max_tokens,
                      billing=_BILLING.get(config.LLM_PROVIDER, "unknown")) as sp:
        text, stats = _generate_impl(model, system, messages, max_tokens, disable_thinking)
        exact = stats.total_tokens > 0
        sp.set(provider=stats.provider, model=stats.model, tokens_exact=exact,
               tokens_per_sec=stats.tokens_per_sec)
        if exact:
            sp.set(prompt_tokens=stats.prompt_tokens, completion_tokens=stats.completion_tokens)
        return text, stats


def traced_stream(root, pieces: Iterator[str], model: str, max_tokens: int, stats: dict) -> Iterator[str]:
    """Wrap a streaming iterator in a `generate` span under ``root``, then end both.

    The SPA builds the root in a threadpool and iterates the stream in another
    thread, so parents are explicit handles. Spans end in ``finally``: a client
    disconnect (GeneratorExit) closes them with status ERROR.
    """
    gen = tracing.open_span("generate", parent=root, provider=config.LLM_PROVIDER, model=model,
                            max_tokens=max_tokens, billing=_BILLING.get(config.LLM_PROVIDER, "unknown"))
    t0 = time.monotonic()
    first = None
    has_text = False
    exc = None
    try:
        for piece in pieces:
            if first is None:
                first = time.monotonic()
            has_text = has_text or bool(piece.strip())
            yield piece
    except BaseException as e:
        exc = e
        raise
    finally:
        end = time.monotonic()
        tokens = stats.get("tokens")
        exact = tokens is not None
        meta = {"tokens_exact": exact}
        if first is not None:
            meta["ttft_ms"] = round((first - t0) * 1000)
        if exact:
            meta["completion_tokens"] = tokens
            secs = stats["eval_ns"] / 1e9 if stats.get("eval_ns") else (end - first if first else 0)
            if secs > 0:
                meta["tokens_per_sec"] = round(tokens / secs)
        if gen is not None:
            gen.set(**meta)
        tracing.close_span(gen, exc)
        # Mirrors the router's done(): no answer text is a failed request.
        tracing.close_span(root, exc if exc is not None or has_text else RuntimeError())


def _generate_impl(
    model: str, system: str, messages: list[dict], max_tokens: int = 4096, disable_thinking: bool = False
) -> tuple[str, GenerationStats]:
    """Generate text using the configured LLM provider. Returns (text, stats).

    disable_thinking: skip a "thinking" model's reasoning trace for tasks that
    don't need it (structured JSON extraction, section-level summarization).
    Which endpoints honor it — and why the others don't — is decided in the
    `if disable_thinking:` branches of _generate_openai_compat and _generate_ollama.
    """
    # ── Fix 3: rough token guard ───────────────────────────────────────────
    # Estimate ~4 chars per token as a conservative heuristic.
    context_limit = _context_limit_tokens()
    estimated_prompt_tokens = (
        len(system) + sum(len(m.get("content", "")) for m in messages)
    ) // 4
    estimated_total = estimated_prompt_tokens + max_tokens
    if estimated_total > context_limit:
        logger.warning(
            "Estimated context (%d tokens) exceeds the %d-token limit for provider %r. "
            "Truncating message content to fit.",
            estimated_total,
            context_limit,
            config.LLM_PROVIDER,
        )
        # How many chars are available for message content after system + max_tokens headroom.
        available_tokens = context_limit - max_tokens - len(system) // 4
        available_chars = max(available_tokens * 4, 0)
        truncated: list[dict] = []
        remaining = available_chars
        # Walk messages in reverse so the most-recent context is kept.
        for msg in reversed(messages):
            content = msg.get("content", "")
            if remaining <= 0:
                truncated.insert(0, {**msg, "content": ""})
            elif len(content) <= remaining:
                truncated.insert(0, msg)
                remaining -= len(content)
            else:
                truncated.insert(0, {**msg, "content": content[:remaining]})
                remaining = 0
        messages = truncated

    text, stats = _dispatch(model, system, messages, max_tokens, disable_thinking)

    if not text.strip() and stats.completion_tokens >= max_tokens > 0:
        # A thinking model can burn the entire output budget on its reasoning trace
        # and return nothing. Callers (tree structure, wiki dedupe/pages) tend to
        # fall back quietly on "", so name the cause here, for every provider.
        logger.warning(
            "%s/%s returned no content after using the whole max_tokens=%d budget — "
            "likely a thinking model's reasoning trace. Pass disable_thinking=True "
            "for this call or raise its max_tokens.",
            stats.provider, model, max_tokens,
        )
    return text, stats


def _dispatch(
    model: str, system: str, messages: list[dict], max_tokens: int, disable_thinking: bool
) -> tuple[str, GenerationStats]:
    provider = config.LLM_PROVIDER
    if provider == "ollama":
        return _generate_ollama(model, system, messages, max_tokens, disable_thinking=disable_thinking)
    if provider == "claude":
        return _generate_claude(model, system, messages, max_tokens)
    if provider == "lmstudio":
        return _generate_openai_compat(
            model, system, messages, max_tokens,
            api_key="lm-studio",
            base_url=config.LMSTUDIO_URL,
            provider_name="lmstudio",
            disable_thinking=disable_thinking,
        )
    if provider == "openai":
        return _generate_openai_compat(
            model, system, messages, max_tokens,
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL or None,
            provider_name="openai",
            disable_thinking=disable_thinking,
        )
    if provider == "openrouter":
        return _generate_openai_compat(
            model, system, messages, max_tokens,
            api_key=config.OPENROUTER_API_KEY,
            base_url=config.OPENROUTER_BASE_URL,
            provider_name="openrouter",
        )
    return _generate_ollama(model, system, messages, max_tokens, disable_thinking=disable_thinking)


def _generate_claude(model: str, system: str, messages: list[dict], max_tokens: int) -> tuple[str, GenerationStats]:
    import anthropic
    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)

    t0 = time.perf_counter()
    with client.messages.stream(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=messages,
    ) as stream:
        response = stream.get_final_message()
    elapsed = time.perf_counter() - t0

    text = next((b.text for b in response.content if b.type == "text"), "")
    usage = response.usage
    prompt_tokens = getattr(usage, "input_tokens", 0)
    completion_tokens = getattr(usage, "output_tokens", 0)
    total = prompt_tokens + completion_tokens
    tps = completion_tokens / elapsed if elapsed > 0 else 0

    stats = GenerationStats(
        provider="claude",
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total,
        elapsed_sec=round(elapsed, 2),
        tokens_per_sec=round(tps, 1),
    )
    return text, stats


def ollama_options(max_tokens: int) -> dict:
    """Request options shared by every Ollama chat call.

    Keep num_ctx identical across calls: Ollama reloads the model when it changes.
    """
    options = {"num_predict": max_tokens}
    if config.OLLAMA_CONTEXT_TOKENS:
        options["num_ctx"] = config.OLLAMA_CONTEXT_TOKENS
    return options


def _generate_ollama(
    model: str, system: str, messages: list[dict], max_tokens: int, *, disable_thinking: bool = False
) -> tuple[str, GenerationStats]:
    ollama_messages = [{"role": "system", "content": system}]
    ollama_messages.extend(messages)

    body = {
        "model": model,
        "messages": ollama_messages,
        "stream": False,
        "options": ollama_options(max_tokens),
    }
    if disable_thinking or not config.OLLAMA_THINKING:
        # Safe for every model: llama3.1, which cannot think, accepts it (verified).
        body["think"] = False
    payload = json.dumps(body).encode("utf-8")

    url = f"{config.OLLAMA_URL}/api/chat"
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Ollama returned HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Ollama unreachable at {url} — is it running? ({exc.reason})"
        ) from exc
    elapsed = time.perf_counter() - t0

    text = data.get("message", {}).get("content", "")

    # Ollama returns timing/token stats in response
    prompt_tokens = data.get("prompt_eval_count", 0)
    completion_tokens = data.get("eval_count", 0)
    total = prompt_tokens + completion_tokens

    # Ollama provides eval_duration in nanoseconds
    eval_ns = data.get("eval_duration", 0)
    if eval_ns > 0 and completion_tokens > 0:
        tps = completion_tokens / (eval_ns / 1e9)
    elif elapsed > 0 and completion_tokens > 0:
        tps = completion_tokens / elapsed
    else:
        tps = 0

    total_ns = data.get("total_duration", 0)
    total_elapsed = total_ns / 1e9 if total_ns > 0 else elapsed

    stats = GenerationStats(
        provider="ollama",
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total,
        elapsed_sec=round(total_elapsed, 2),
        tokens_per_sec=round(tps, 1),
    )
    return text, stats


def _is_deepseek(base_url: str | None) -> bool:
    """True when the OpenAI-compatible endpoint is DeepSeek's own API."""
    return bool(base_url) and "deepseek.com" in base_url.lower()


def _generate_openai_compat(
    model: str,
    system: str,
    messages: list[dict],
    max_tokens: int,
    *,
    api_key: str,
    base_url: str | None,
    provider_name: str,
    disable_thinking: bool = False,
) -> tuple[str, GenerationStats]:
    """Generate via the OpenAI-compatible API (works for OpenAI, OpenRouter, etc.)."""
    from openai import OpenAI

    client_kwargs: dict = {"api_key": api_key}
    if base_url:
        client_kwargs["base_url"] = base_url
    client = OpenAI(**client_kwargs)

    oai_messages = [{"role": "system", "content": system}]
    oai_messages.extend(messages)

    create_kwargs = dict(model=model, messages=oai_messages, max_tokens=max_tokens)
    if disable_thinking:
        # Neither flag is a standard OpenAI field, so each is scoped to the endpoint
        # where it was verified; real api.openai.com rejects unknown arguments, and
        # OpenRouter's `reasoning` control is unverified here (so: no mapping, no-op).
        if provider_name == "lmstudio":
            # llama.cpp/vLLM chat-template extension for Qwen3-family "thinking" models.
            # A plain "/no_think" instruction in the prompt does NOT work — the model
            # reasons about the instruction instead of skipping reasoning (verified).
            create_kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        elif _is_deepseek(base_url):
            # DeepSeek's own API. Verified on deepseek-v4-flash: without this the model
            # spent the whole max_tokens budget on reasoning_content and returned an
            # EMPTY answer (finish_reason=length), which tree building silently turned
            # into a one-node "Full Document" tree. chat_template_kwargs is ignored there.
            create_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}

    t0 = time.perf_counter()
    response = client.chat.completions.create(**create_kwargs)
    elapsed = time.perf_counter() - t0

    text = response.choices[0].message.content or ""
    usage = response.usage
    prompt_tokens = usage.prompt_tokens if usage else 0
    completion_tokens = usage.completion_tokens if usage else 0
    total = prompt_tokens + completion_tokens
    tps = completion_tokens / elapsed if elapsed > 0 else 0

    stats = GenerationStats(
        provider=provider_name,
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total,
        elapsed_sec=round(elapsed, 2),
        tokens_per_sec=round(tps, 1),
    )
    return text, stats


# ── Public API ────────────────────────────────────────────────────────────

def scan_chat_input(message: str) -> list:
    """Scan a chat input message for prompt injection attempts.

    Returns a list of warning strings (empty if safe).
    """
    if not SCANNER_SCAN_CHAT_INPUT:
        return []
    try:
        from core.scanner import scan_text
        result = scan_text(message, source="chat_input", location="chat:input", regex_only=True, scope="chat")
        return [f"[{t.pattern_name}] {t.matched_text}" for t in result.threats]
    except Exception:
        return []


def chat(
    message: str,
    chunks: list[dict],
    history: list[dict] | None = None,
    strip_citations: bool = True,
) -> tuple[str, GenerationStats, list]:
    """RAG-powered chat: answer a question using retrieved chunks.

    Returns a 3-tuple: (response_text, stats, input_warnings).
    input_warnings is a list of warning strings from the chat input scanner (empty if safe).
    """
    input_warnings = scan_chat_input(message)
    _root_meta(prompt_template="chat_context_template",
               prompt_hash=tracing.prompt_hash("CHAT_CONTEXT_TEMPLATE"),
               history_turns=len(history or []) // 2, input_warnings=len(input_warnings))

    with tracing.step("build_prompt") as bp:
        context = format_chunks_as_context(chunks, for_chat=strip_citations) if chunks else "No reference material available."

        user_content = get_prompt("chat_context_template", context=context, question=message)

        messages = []
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_content})

        system = get_prompt("chat_system_prompt") if strip_citations else get_prompt("system_prompt")
        _set_build_prompt(bp, context, system, messages, 4096)
    text, stats = _generate(_get_model("draft"), system, messages, max_tokens=4096)

    if strip_citations:
        # Post-process: strip inline [Source: ...] citations from the response body
        text = re.sub(r'\s*\[Source:\s*[^\]]*\]', '', text)
        # Also strip (Source: ...) variant
        text = re.sub(r'\s*\(Source:\s*[^\)]*\)', '', text)

    return text, stats, input_warnings


@contextlib.contextmanager
def _section_root(entry: str, section_id: str, template_const: str, template_name: str):
    """Reuse a live answer root, else open one (draft/rewrite are entry points themselves)."""
    cur = tracing.current()
    if cur is not None and cur.name == "answer":
        cur.set(section_id=section_id, prompt_template=template_name,
                prompt_hash=tracing.prompt_hash(template_const))
        yield cur
        return
    with tracing.answer_trace(entry, section_id=section_id, prompt_template=template_name,
                              prompt_hash=tracing.prompt_hash(template_const)) as root:
        yield root


def draft_section(
    section_id: str,
    chunks: list[dict],
    instructions: str = "",
) -> tuple[str, GenerationStats]:
    """Draft a paper section using RAG context."""
    with _section_root("draft_section", section_id, "SECTION_DRAFT_TEMPLATE", "section_draft_template"):
        title = get_section_title(section_id)
        target_words = get_section_target_words(section_id)
        with tracing.step("build_prompt") as bp:
            context = format_chunks_as_context(chunks) if chunks else "No reference material available."

            bib = format_refs_for_prompt() or "No bibliography entries yet."
            prompt = get_prompt(
                "section_draft_template",
                section_name=title,
                section_id=section_id,
                instructions=instructions or "Write a comprehensive, well-structured section.",
                context=context,
                bibliography=bib,
                target_length=target_words,
            )
            system = get_prompt("system_prompt")
            messages = [{"role": "user", "content": prompt}]
            _set_build_prompt(bp, context, system, messages, 8192)

        text, stats = _generate(_get_model("draft"), system, messages, max_tokens=8192)

        save_section(section_id, title, text, status="draft")
        return text, stats


def rewrite_section(
    section_id: str,
    instructions: str = "",
    chunks: list[dict] | None = None,
) -> tuple[str, GenerationStats]:
    """Rewrite an existing section using the polish model."""
    with _section_root("rewrite_section", section_id, "REWRITE_TEMPLATE", "rewrite_template"):
        section = load_section(section_id)
        if not section:
            raise ValueError(f"Section '{section_id}' has no draft to rewrite.")

        title = get_section_title(section_id)
        with tracing.step("build_prompt") as bp:
            context = format_chunks_as_context(chunks) if chunks else "No additional reference material."

            bib = format_refs_for_prompt() or "No bibliography entries yet."
            prompt = get_prompt(
                "rewrite_template",
                section_name=title,
                section_id=section_id,
                instructions=instructions or "Improve clarity, flow, and academic rigour.",
                current_text=section["text"],
                context=context,
                bibliography=bib,
            )
            system = get_prompt("system_prompt")
            messages = [{"role": "user", "content": prompt}]
            _set_build_prompt(bp, context, system, messages, 8192)

        text, stats = _generate(_get_model("polish"), system, messages, max_tokens=8192)

        save_section(section_id, title, text, status="review")
        return text, stats


# ── Streaming generation ──────────────────────────────────────────────────

def _generate_stream(model: str, system: str, messages: list[dict], max_tokens: int = 4096,
                     stats: dict | None = None, on_activity=None) -> Iterator[str]:
    """Yield text deltas from the configured provider. Additive; does not touch _generate.

    If ``stats`` is provided, the streamer fills it with inference telemetry where
    the provider exposes it: ``tokens`` (completion token count), for Ollama
    ``eval_ns`` (generation duration in nanoseconds, for exact tok/s), and
    ``reasoning_chars`` (size of a thinking model's reasoning trace, if any).

    ``on_activity(payload)`` is called while nothing visible is happening: a thinking
    model streams its reasoning trace first (``reasoning_content`` on OpenAI-compatible
    servers, ``message.thinking`` on Ollama), which is not part of the answer and is
    never yielded — without this hook the UI shows "generating…" with no movement for
    minutes. Payloads: ``{"phase": "thinking", "reasoning_chars": n}`` (throttled) and
    ``{"phase": "writing"}`` once the first answer token arrives.
    """
    provider = config.LLM_PROVIDER
    if provider == "ollama":
        return _stream_ollama(model, system, messages, max_tokens, stats, on_activity)
    if provider == "claude":
        return _stream_claude(model, system, messages, max_tokens, stats)
    # openai, openrouter, lmstudio are OpenAI-compatible
    return _stream_openai_compat(model, system, messages, max_tokens, stats, on_activity)


class _ActivityReporter:
    """Turns raw reasoning/content deltas into throttled on_activity calls."""

    _INTERVAL = 0.5  # seconds between "thinking" updates

    def __init__(self, on_activity, stats):
        self._cb = on_activity
        self._stats = stats
        self.reasoning_chars = 0
        self._last = 0.0
        self._writing = False

    def reasoning(self, text: str) -> None:
        self.reasoning_chars += len(text)
        if self._stats is not None:
            self._stats["reasoning_chars"] = self.reasoning_chars
        now = time.monotonic()
        if self._cb and not self._writing and now - self._last >= self._INTERVAL:
            self._last = now
            self._cb({"phase": "thinking", "reasoning_chars": self.reasoning_chars})

    def content(self) -> None:
        if self._cb and not self._writing:
            self._writing = True
            self._cb({"phase": "writing", "reasoning_chars": self.reasoning_chars})


def _stream_ollama(model, system, messages, max_tokens, stats=None, on_activity=None) -> Iterator[str]:
    body = {
        "model": model, "stream": True,
        "messages": [{"role": "system", "content": system}] + messages,
        "options": ollama_options(max_tokens),
    }
    if not config.OLLAMA_THINKING:
        body["think"] = False
    payload = json.dumps(body).encode()
    url = config.OLLAMA_URL.rstrip("/") + "/api/chat"
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    activity = _ActivityReporter(on_activity, stats)
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line:
                continue
            obj = json.loads(line)
            msg = obj.get("message") or {}
            thinking = msg.get("thinking")
            if thinking:
                activity.reasoning(thinking)
            piece = msg.get("content", "")
            if piece:
                activity.content()
                yield piece
            if obj.get("done"):
                if stats is not None:
                    stats["tokens"] = obj.get("eval_count")
                    stats["eval_ns"] = obj.get("eval_duration")
                break


def _openai_client():
    from openai import OpenAI
    if config.LLM_PROVIDER == "openrouter":
        return OpenAI(api_key=config.OPENROUTER_API_KEY, base_url=config.OPENROUTER_BASE_URL)
    if config.LLM_PROVIDER == "lmstudio":
        return OpenAI(api_key="lm-studio", base_url=config.LMSTUDIO_URL)
    return OpenAI(api_key=config.OPENAI_API_KEY, base_url=(config.OPENAI_BASE_URL or None))


def _stream_openai_compat(model, system, messages, max_tokens, stats=None, on_activity=None) -> Iterator[str]:
    client = _openai_client()
    stream = client.chat.completions.create(
        model=model, max_tokens=max_tokens, stream=True,
        messages=[{"role": "system", "content": system}] + messages,
    )
    activity = _ActivityReporter(on_activity, stats)
    for chunk in stream:
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        delta = choice.delta
        # DeepSeek and llama.cpp put the thinking trace in a non-standard delta field.
        reasoning = getattr(delta, "reasoning_content", None)
        if reasoning is None:
            reasoning = (getattr(delta, "model_extra", None) or {}).get("reasoning_content")
        if reasoning:
            activity.reasoning(reasoning)
        piece = delta.content
        if piece:
            activity.content()
            yield piece
        if getattr(choice, "finish_reason", None) and stats is not None:
            stats["finish_reason"] = choice.finish_reason


def _stream_claude(model, system, messages, max_tokens, stats=None) -> Iterator[str]:
    import anthropic
    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
    with client.messages.stream(model=model, max_tokens=max_tokens, system=system, messages=messages) as stream:
        for text in stream.text_stream:
            if text:
                yield text
        if stats is not None:
            try:
                stats["tokens"] = stream.get_final_message().usage.output_tokens
            except Exception:
                pass
