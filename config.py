"""Configuration constants for PaperMill — AI-Powered Academic Writing Assistant."""

import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
PDF_DIR = DATA_DIR / "pdfs"
IMAGE_DIR = DATA_DIR / "images"
LANCEDB_DIR = Path.home() / ".claude" / "lancedb" / "paper-assistant"
VERSIONS_DIR = PROJECT_ROOT / "versions"
SECTIONS_DIR = PROJECT_ROOT / "paper_sections"
MANIFEST_PATH = VERSIONS_DIR / "manifest.json"
CHAT_HISTORY_PATH = DATA_DIR / "chat_history.json"
TREE_INDEX_DIR = DATA_DIR / "tree_indexes"
WIKI_DIR = DATA_DIR / "wiki"
WIKI_EXTRACTIONS_DIR = WIKI_DIR / "_extractions"
WIKI_CONCEPTS_DIR = WIKI_DIR / "concepts"
WIKI_ENTITIES_DIR = WIKI_DIR / "entities"
WIKI_DOCS_DIR = WIKI_DIR / "docs"
WIKI_MANIFEST_PATH = WIKI_DIR / "manifest.json"
WIKI_CONTRADICTIONS_PATH = WIKI_DIR / "contradictions.md"

# ── User Settings (persisted) ─────────────────────────────────────────────
SETTINGS_PATH = DATA_DIR / "settings.json"


def _load_settings() -> dict:
    """Load user-overridden settings from settings.json."""
    try:
        if SETTINGS_PATH.exists():
            import json
            return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


def save_settings(updates: dict) -> None:
    """Merge *updates* into the persisted settings file and refresh in-memory values.

    An empty string removes the key, so clearing a field on the Settings page falls
    back to the env var / built-in default instead of persisting "" (which would
    e.g. make every Ollama URL "/api/chat").
    """
    import json
    current = _load_settings()
    for k, v in updates.items():
        if v == "":
            current.pop(k, None)
        else:
            current[k] = v
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_PATH.write_text(json.dumps(current, indent=2, ensure_ascii=False), encoding="utf-8")
    _reload_settings()


_user_settings = _load_settings()


def _reload_settings() -> None:
    """Refresh module-level config values from the settings file."""
    global _user_settings, PAPER_TITLE, DOCX_FONT, DOCX_FONT_SIZE_PT
    global DOCX_LINE_SPACING, DOCX_MARGIN_INCHES
    global EMBEDDING_PROVIDER, EMBEDDING_MODEL, EMBEDDING_DIM, EMBEDDING_API_KEY, LAST_EMBEDDING_MODEL
    global LLM_PROVIDER, ANTHROPIC_API_KEY, OPENAI_API_KEY, OPENROUTER_API_KEY
    global OPENAI_BASE_URL, OPENAI_DRAFT_MODEL, OPENAI_POLISH_MODEL
    global LMSTUDIO_URL, LMSTUDIO_DRAFT_MODEL, LMSTUDIO_POLISH_MODEL, LMSTUDIO_CONTEXT_TOKENS
    global OLLAMA_URL, OLLAMA_DRAFT_MODEL, OLLAMA_POLISH_MODEL, OLLAMA_CONTEXT_TOKENS, OLLAMA_THINKING
    global OPENROUTER_DRAFT_MODEL, OPENROUTER_POLISH_MODEL
    global WIKI_AUTO_COMPILE, WIKI_COMPILE_MODEL_ROLE, WIKI_MIN_SOURCES, WIKI_FOCUS
    global API_HOST, API_PORT, API_TOKEN
    global PAPER_SOURCES
    _user_settings = _load_settings()
    PAPER_TITLE = _user_settings.get(
        "paper_title",
        os.environ.get(
            "PAPER_TITLE",
            "Developing a Cyber Resilience Act compliance toolkit for SMEs",
        ),
    )
    DOCX_FONT = _user_settings.get("docx_font", "Times New Roman")
    DOCX_FONT_SIZE_PT = _user_settings.get("docx_font_size", 12)
    DOCX_LINE_SPACING = _user_settings.get("docx_line_spacing", 1.5)
    DOCX_MARGIN_INCHES = _user_settings.get("docx_margin_inches", 1.0)
    EMBEDDING_PROVIDER = _user_settings.get("embedding_provider", "local")
    EMBEDDING_MODEL = _user_settings.get("embedding_model", "jinaai/jina-embeddings-v3")
    EMBEDDING_DIM = _user_settings.get("embedding_dim", 1024)
    EMBEDDING_API_KEY = _user_settings.get("embedding_api_key", "")
    LAST_EMBEDDING_MODEL = _user_settings.get("last_embedding_model", "")
    LLM_PROVIDER = _user_settings.get("llm_provider", os.environ.get("LLM_PROVIDER", "ollama"))
    ANTHROPIC_API_KEY = _user_settings.get("anthropic_api_key", os.environ.get("ANTHROPIC_API_KEY", ""))
    OPENAI_API_KEY = _user_settings.get("openai_api_key", os.environ.get("OPENAI_API_KEY", ""))
    OPENROUTER_API_KEY = _user_settings.get("openrouter_api_key", os.environ.get("OPENROUTER_API_KEY", ""))
    OPENAI_BASE_URL = _user_settings.get("openai_base_url", os.environ.get("OPENAI_BASE_URL", ""))
    OPENAI_DRAFT_MODEL = _user_settings.get("openai_draft_model", os.environ.get("OPENAI_DRAFT_MODEL", "gpt-5.4-mini"))
    OPENAI_POLISH_MODEL = _user_settings.get("openai_polish_model", os.environ.get("OPENAI_POLISH_MODEL", "gpt-5.5"))
    LMSTUDIO_URL = _user_settings.get("lmstudio_url", os.environ.get("LMSTUDIO_URL", "http://localhost:1234/v1"))
    LMSTUDIO_DRAFT_MODEL = _user_settings.get("lmstudio_draft_model", os.environ.get("LMSTUDIO_DRAFT_MODEL", ""))
    LMSTUDIO_POLISH_MODEL = _user_settings.get("lmstudio_polish_model", os.environ.get("LMSTUDIO_POLISH_MODEL", ""))
    LMSTUDIO_CONTEXT_TOKENS = int(_user_settings.get("lmstudio_context_tokens", os.environ.get("LMSTUDIO_CONTEXT_TOKENS", 0)) or 0)
    OLLAMA_URL = _user_settings.get("ollama_url", os.environ.get("OLLAMA_URL", "http://localhost:11434"))
    OLLAMA_DRAFT_MODEL = _user_settings.get("ollama_draft_model", os.environ.get("OLLAMA_DRAFT_MODEL", "llama3.1:latest"))
    OLLAMA_POLISH_MODEL = _user_settings.get("ollama_polish_model", os.environ.get("OLLAMA_POLISH_MODEL", "gemma4:12b"))
    OLLAMA_CONTEXT_TOKENS = int(_user_settings.get("ollama_context_tokens", os.environ.get("OLLAMA_CONTEXT_TOKENS", 32768)) or 0)
    OLLAMA_THINKING = _user_settings.get("ollama_thinking", os.environ.get("OLLAMA_THINKING", "1").lower() not in ("0", "false", "no"))
    OPENROUTER_DRAFT_MODEL = _user_settings.get("openrouter_draft_model", os.environ.get("OPENROUTER_DRAFT_MODEL", "google/gemini-2.5-flash-preview"))
    OPENROUTER_POLISH_MODEL = _user_settings.get("openrouter_polish_model", os.environ.get("OPENROUTER_POLISH_MODEL", "google/gemini-2.5-pro-preview"))
    WIKI_AUTO_COMPILE = _user_settings.get("wiki_auto_compile", False)
    WIKI_COMPILE_MODEL_ROLE = _user_settings.get("wiki_compile_model_role", "polish")
    WIKI_MIN_SOURCES = _user_settings.get("wiki_min_sources", 2)
    WIKI_FOCUS = _user_settings.get("wiki_focus", "")
    API_HOST = _user_settings.get("api_host", "127.0.0.1")
    API_PORT = _user_settings.get("api_port", 8000)
    API_TOKEN = _user_settings.get("api_token", os.environ.get("API_TOKEN", ""))
    PAPER_SOURCES = _user_settings.get("paper_sources", [])


# ── Paper ─────────────────────────────────────────────────────────────────
PAPER_TITLE = _user_settings.get(
    "paper_title",
    os.environ.get(
        "PAPER_TITLE",
        "Developing a Cyber Resilience Act compliance toolkit for SMEs",
    ),
)

# ── API (SPA backend) ──────────────────────────────────────────────────────
API_HOST = _user_settings.get("api_host", "127.0.0.1")
API_PORT = _user_settings.get("api_port", 8000)
API_TOKEN = _user_settings.get("api_token", os.environ.get("API_TOKEN", ""))

# Ensure directories exist
for d in (PDF_DIR, IMAGE_DIR, LANCEDB_DIR, VERSIONS_DIR, SECTIONS_DIR, TREE_INDEX_DIR,
          WIKI_DIR, WIKI_EXTRACTIONS_DIR, WIKI_CONCEPTS_DIR, WIKI_ENTITIES_DIR, WIKI_DOCS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ── LanceDB ────────────────────────────────────────────────────────────────
LANCE_TABLE_NAME = "chunks"

PAPER_SOURCES = _user_settings.get("paper_sources", [])

# ── Embeddings ─────────────────────────────────────────────────────────────
EMBEDDING_PROVIDER = _user_settings.get("embedding_provider", "local")
EMBEDDING_MODEL = _user_settings.get("embedding_model", "jinaai/jina-embeddings-v3")
EMBEDDING_DIM = _user_settings.get("embedding_dim", 1024)
EMBEDDING_API_KEY = _user_settings.get("embedding_api_key", "")
LAST_EMBEDDING_MODEL = _user_settings.get("last_embedding_model", "")
MAX_TOKEN_CTX = 8192

# ── Chunking ──────────────────────────────────────────────────────────────
CHUNK_SIZE_TOKENS = 800
CHUNK_OVERLAP_TOKENS = 200

# ── Retrieval ─────────────────────────────────────────────────────────────
DEFAULT_TOP_K = 8

# ── Compiled Wiki ─────────────────────────────────────────────────────────
WIKI_AUTO_COMPILE = _user_settings.get("wiki_auto_compile", False)
WIKI_COMPILE_MODEL_ROLE = _user_settings.get("wiki_compile_model_role", "polish")
WIKI_MIN_SOURCES = _user_settings.get("wiki_min_sources", 2)
WIKI_FOCUS = _user_settings.get("wiki_focus", "")

# ── LLM Provider ─────────────────────────────────────────────────────────
# "ollama", "lmstudio", "claude", "openai", or "openrouter"
LLM_PROVIDER = _user_settings.get("llm_provider", os.environ.get("LLM_PROVIDER", "ollama"))

# ── Claude API ────────────────────────────────────────────────────────────
ANTHROPIC_API_KEY = _user_settings.get("anthropic_api_key", os.environ.get("ANTHROPIC_API_KEY", ""))
CLAUDE_DRAFT_MODEL = "claude-sonnet-4-6"
CLAUDE_POLISH_MODEL = "claude-opus-4-7"

# ── Ollama ────────────────────────────────────────────────────────────────
OLLAMA_URL = _user_settings.get("ollama_url", os.environ.get("OLLAMA_URL", "http://localhost:11434"))
OLLAMA_DRAFT_MODEL = _user_settings.get("ollama_draft_model", os.environ.get("OLLAMA_DRAFT_MODEL", "llama3.1:latest"))
OLLAMA_POLISH_MODEL = _user_settings.get("ollama_polish_model", os.environ.get("OLLAMA_POLISH_MODEL", "gemma4:12b"))
# Sent to Ollama as num_ctx, and the limit prompts are fitted to. Without num_ctx the
# server picks a size from its VRAM and silently cuts longer prompts. 0 = don't send it.
OLLAMA_CONTEXT_TOKENS = int(_user_settings.get("ollama_context_tokens", os.environ.get("OLLAMA_CONTEXT_TOKENS", 32768)) or 0)
# False = never think on Ollama. True = thinking models decide, except in calls that disable it.
OLLAMA_THINKING = _user_settings.get("ollama_thinking", os.environ.get("OLLAMA_THINKING", "1").lower() not in ("0", "false", "no"))

# ── LM Studio (any OpenAI-compatible local server, e.g. llama-server) ─────
LMSTUDIO_URL = _user_settings.get("lmstudio_url", os.environ.get("LMSTUDIO_URL", "http://localhost:1234/v1"))
LMSTUDIO_DRAFT_MODEL = _user_settings.get("lmstudio_draft_model", os.environ.get("LMSTUDIO_DRAFT_MODEL", ""))
LMSTUDIO_POLISH_MODEL = _user_settings.get("lmstudio_polish_model", os.environ.get("LMSTUDIO_POLISH_MODEL", ""))
# The context size (tokens) the local server was actually started with, e.g. llama-server's
# -c flag. 0 means "unknown" -> generation.py falls back to MAX_CONTEXT_TOKENS, which is
# sized for cloud models and can silently exceed what a local server can hold.
LMSTUDIO_CONTEXT_TOKENS = int(_user_settings.get("lmstudio_context_tokens", os.environ.get("LMSTUDIO_CONTEXT_TOKENS", 0)) or 0)

# ── OpenAI (also works with HuggingFace Inference Endpoints) ─────────────
OPENAI_API_KEY = _user_settings.get("openai_api_key", os.environ.get("OPENAI_API_KEY", ""))
# e.g. https://api.deepseek.com/v1 — any OpenAI-compatible endpoint
OPENAI_BASE_URL = _user_settings.get("openai_base_url", os.environ.get("OPENAI_BASE_URL", ""))
OPENAI_DRAFT_MODEL = _user_settings.get("openai_draft_model", os.environ.get("OPENAI_DRAFT_MODEL", "gpt-5.4-mini"))
OPENAI_POLISH_MODEL = _user_settings.get("openai_polish_model", os.environ.get("OPENAI_POLISH_MODEL", "gpt-5.5"))

# ── OpenRouter ────────────────────────────────────────────────────────────
OPENROUTER_API_KEY = _user_settings.get("openrouter_api_key", os.environ.get("OPENROUTER_API_KEY", ""))
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_DRAFT_MODEL = _user_settings.get("openrouter_draft_model", os.environ.get("OPENROUTER_DRAFT_MODEL", "google/gemini-2.5-flash-preview"))
OPENROUTER_POLISH_MODEL = _user_settings.get("openrouter_polish_model", os.environ.get("OPENROUTER_POLISH_MODEL", "google/gemini-2.5-pro-preview"))

MAX_CONTEXT_TOKENS = 180_000  # leave headroom below 200k

# ── Document Export ───────────────────────────────────────────────────────
DOCX_FONT = _user_settings.get("docx_font", "Times New Roman")
DOCX_FONT_SIZE_PT = _user_settings.get("docx_font_size", 12)
DOCX_LINE_SPACING = _user_settings.get("docx_line_spacing", 1.5)
DOCX_MARGIN_INCHES = _user_settings.get("docx_margin_inches", 1.0)

# ── Content Scanner ──────────────────────────────────────────────────────
REPORTS_DIR = PROJECT_ROOT / "reports"
QUARANTINE_DIR = PROJECT_ROOT / "quarantine"
SCAN_HISTORY_PATH = REPORTS_DIR / "scan_history.json"
SCANNER_RULES_PATH = DATA_DIR / "scanner_rules.json"
SCANNER_ALLOWLIST_PATH = DATA_DIR / "scanner_allowlist.json"
SCANNER_BACKENDS = ["regex", "ollama"]        # future: "nemo", "llama_guard"
SCANNER_LLM_ESCALATION = True
SCANNER_SUSPICION_THRESHOLD = 0.6
SCANNER_MAX_LLM_ESCALATIONS = 10
SCANNER_DRY_RUN = False
SCANNER_SCAN_CHAT_INPUT = True
SCANNER_OCR_DIVERGENCE_RATIO = 5.0
SCANNER_OCR_DIVERGENCE_MIN_CHARS = 100

# Ensure scanner directories exist
for d in (REPORTS_DIR, QUARANTINE_DIR):
    d.mkdir(parents=True, exist_ok=True)


# ── Startup Validation ────────────────────────────────────────────────────

def validate_config() -> None:
    """Check key config values at startup and log warnings for problems.

    Never raises — safe to call unconditionally from any entry point.
    """
    import logging
    import tempfile
    import urllib.request
    import urllib.error

    log = logging.getLogger(__name__)

    # 1. Directory writability
    _writable_dirs = {
        "LANCEDB_DIR": LANCEDB_DIR,
        "REPORTS_DIR": REPORTS_DIR,
        "QUARANTINE_DIR": QUARANTINE_DIR,
        "SECTIONS_DIR": SECTIONS_DIR,
        "VERSIONS_DIR": VERSIONS_DIR,
    }
    for name, directory in _writable_dirs.items():
        try:
            directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=directory, delete=True):
                pass
        except Exception as exc:
            log.warning("%s (%s) is not writable: %s", name, directory, exc)

    # 2. API key warnings
    if LLM_PROVIDER == "claude" and not ANTHROPIC_API_KEY:
        log.warning("LLM_PROVIDER is 'claude' but ANTHROPIC_API_KEY is not set")
    if LLM_PROVIDER == "openai" and not OPENAI_API_KEY:
        log.warning("LLM_PROVIDER is 'openai' but OPENAI_API_KEY is not set")
    if LLM_PROVIDER == "openrouter" and not OPENROUTER_API_KEY:
        log.warning("LLM_PROVIDER is 'openrouter' but OPENROUTER_API_KEY is not set")

    # 3. Ollama reachability
    if LLM_PROVIDER == "ollama":
        try:
            url = OLLAMA_URL.rstrip("/") + "/api/tags"
            urllib.request.urlopen(url, timeout=3)
        except Exception:
            log.warning(
                "Ollama not reachable at %s — is it running?", OLLAMA_URL
            )

        # 4. Model name sanity
        if not OLLAMA_DRAFT_MODEL:
            log.warning("OLLAMA_DRAFT_MODEL is empty")
        if not OLLAMA_POLISH_MODEL:
            log.warning("OLLAMA_POLISH_MODEL is empty")


def ensure_api_token() -> str:
    """Return the API token, generating + persisting one if unset."""
    global API_TOKEN
    if API_TOKEN:
        return API_TOKEN
    import secrets, logging
    token = secrets.token_urlsafe(32)
    save_settings({"api_token": token})
    API_TOKEN = token
    logging.getLogger(__name__).warning(
        "Generated new API token and persisted it to %s (key 'api_token'). "
        "Read it from that file to authenticate.", SETTINGS_PATH)
    return token
