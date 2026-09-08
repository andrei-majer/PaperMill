"""Version management — timestamped .docx exports with manifest tracking."""

import json
import os
import difflib
from datetime import datetime, timezone
from pathlib import Path

from filelock import FileLock

from config import VERSIONS_DIR, MANIFEST_PATH
from core.docexport import export_full_paper
from core.paper_structure import list_sections_status


def _load_manifest() -> list[dict]:
    """Load the version manifest."""
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return []


def _manifest_lock() -> FileLock:
    """Serialize read-modify-write of the manifest.

    The API server and the CLI are separate processes that both save and delete
    versions, so an in-process lock is not enough.
    """
    return FileLock(str(MANIFEST_PATH) + ".lock")


def _save_manifest(manifest: list[dict]) -> None:
    """Save the version manifest atomically — a crash mid-write must not leave
    truncated JSON behind, which _load_manifest would then raise on."""
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, MANIFEST_PATH)


def _next_version(manifest: list[dict]) -> int:
    """One past the highest version currently recorded.

    len(manifest) + 1 handed out a number that was already taken: delete v2 of
    three versions and the next save is numbered 3 as well, after which
    _find/compare_versions/delete_version all act on whichever duplicate they
    meet first.
    """
    return max((e.get("version", 0) for e in manifest), default=0) + 1


def save_version(label: str = "") -> dict:
    """Export the current paper state as a versioned .docx and record in manifest."""
    now = datetime.now(timezone.utc)
    timestamp = now.strftime("%Y%m%d_%H%M%S")
    import re as _re
    label_slug = label.replace(" ", "-").lower() if label else "snapshot"
    # Strip unsafe chars from label to prevent path traversal / injection
    label_slug = _re.sub(r'[^a-z0-9._-]', '', label_slug)[:60]
    if not label_slug:
        label_slug = "snapshot"
    filename = f"paper_{timestamp}_{label_slug}.docx"
    output_path = VERSIONS_DIR / filename

    export_full_paper(output_path)

    # Collect section statuses
    statuses = list_sections_status()
    drafted = sum(1 for s in statuses if s["status"] != "empty")

    # Number and append under one lock: the old code loaded the manifest twice,
    # so a concurrent save could read the same count and reuse its number.
    with _manifest_lock():
        manifest = _load_manifest()
        entry = {
            "version": _next_version(manifest),
            "label": label or "snapshot",
            "filename": filename,
            "timestamp": now.isoformat(),
            "sections_drafted": drafted,
            "total_sections": len(statuses),
        }
        manifest.append(entry)
        _save_manifest(manifest)

    return entry


def delete_version(version_num: int) -> None:
    """Delete a version by number: remove the .docx file and manifest entry."""
    with _manifest_lock():
        manifest = _load_manifest()
        entry = next((e for e in manifest if e["version"] == version_num), None)
        if entry is None:
            raise ValueError(f"Version {version_num} not found in manifest.")
        # Delete the file
        fpath = VERSIONS_DIR / entry["filename"]
        if fpath.exists():
            fpath.unlink()
        # Remove from manifest
        manifest = [e for e in manifest if e["version"] != version_num]
        _save_manifest(manifest)


def list_versions() -> list[dict]:
    """Return all version entries from the manifest."""
    return _load_manifest()


def compare_versions(v1: int, v2: int) -> str:
    """Compare two versions by reading their .docx files and diffing the text.

    v1, v2 are 1-based version numbers from the manifest.
    Returns a unified diff string.
    """
    manifest = _load_manifest()

    def _find(num: int) -> Path:
        for entry in manifest:
            if entry["version"] == num:
                return VERSIONS_DIR / entry["filename"]
        raise ValueError(f"Version {num} not found in manifest.")

    from docx import Document

    def _extract_text(path: Path) -> list[str]:
        doc = Document(str(path))
        return [p.text for p in doc.paragraphs if p.text.strip()]

    text1 = _extract_text(_find(v1))
    text2 = _extract_text(_find(v2))

    diff = difflib.unified_diff(
        text1, text2,
        fromfile=f"v{v1}", tofile=f"v{v2}",
        lineterm="",
    )
    return "\n".join(diff)
