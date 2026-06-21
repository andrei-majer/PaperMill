"""Complete content reset.

Wipes all user-generated content back to a fresh state while preserving
configuration: provider/model settings, API keys, the API token, and the
scanner rule set. Used by the Settings "Danger zone".
"""
import shutil
from pathlib import Path

import config
from core import db
from core.paper_structure import reset_outline

# The phrase a caller must supply to authorise the reset (also enforced in the UI).
CONFIRM_PHRASE = "Reset Confirm"


def _empty_dir(path: Path) -> None:
    """Delete a directory's contents, leaving an empty directory in its place."""
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)


def reset_content() -> dict:
    """Clear all user content; preserve providers/models, API keys, token, rules.

    Returns a summary dict listing what was cleared.
    """
    cleared: list[str] = []

    # Vector store (LanceDB chunks)
    try:
        db.wipe_table()
        cleared.append("vector chunks")
    except Exception:  # noqa: BLE001 — best-effort; continue clearing the rest
        pass

    # Directory-backed stores
    for label, directory in (
        ("sources", config.PDF_DIR),
        ("images", config.DATA_DIR / "images"),
        ("tree indexes", config.TREE_INDEX_DIR),
        ("section drafts", config.SECTIONS_DIR),
        ("wiki", config.WIKI_DIR),
        ("export versions", config.VERSIONS_DIR),
        ("quarantine", config.QUARANTINE_DIR),
    ):
        _empty_dir(directory)
        cleared.append(label)

    # Single-file stores
    (config.DATA_DIR / "references.json").write_text("[]\n", encoding="utf-8")
    cleared.append("bibliography")

    if config.CHAT_HISTORY_PATH.exists():
        config.CHAT_HISTORY_PATH.unlink()
    cleared.append("chat history")

    # Scanner history + markdown reports (rules + allowlist are config — kept)
    config.SCAN_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.SCAN_HISTORY_PATH.write_text("{}\n", encoding="utf-8")
    for report in config.REPORTS_DIR.glob("*.md"):
        report.unlink(missing_ok=True)
    cleared.append("scan history & reports")

    # Content kept in settings.json → defaults (save_settings merges, so
    # providers/models/keys/token are preserved).
    reset_outline()
    config.save_settings({"paper_sources": []})
    cleared.append("outline & source scope")

    return {"cleared": cleared}
