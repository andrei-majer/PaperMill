"""Path-safety helpers for the API layer.

User-supplied names (upload filenames, source names, wiki slugs) must never
escape their intended directory. These helpers reduce a value to a single
safe path component and confirm the resolved path stays under its base.
"""

import re
from pathlib import Path

from fastapi import HTTPException

_SLUG_RE = re.compile(r"^[a-z0-9-]+$")


def safe_name(name: str, base: Path) -> str:
    """Return ``name`` if it is a single safe component under ``base``.

    Rejects path separators, traversal (``.``/``..``), leading dots, null
    bytes, and anything that resolves outside ``base``. Raises HTTP 400.
    """
    raw = name or ""
    candidate = Path(raw).name
    if not candidate or candidate != raw or candidate.startswith(".") or "\x00" in candidate:
        raise HTTPException(status_code=400, detail=f"invalid name: {name!r}")
    if not (base / candidate).resolve().is_relative_to(base.resolve()):
        raise HTTPException(status_code=400, detail=f"invalid name: {name!r}")
    return candidate


def safe_page_path(kind: str, slug: str, *, concepts_dir: Path, entities_dir: Path,
                   docs_dir: Path | None = None) -> Path:
    """Validate a wiki ``kind``/``slug`` pair and return the resolved page path.

    ``concepts``/``entities`` slugs use a strict charset; ``docs`` slugs are
    raw PDF filenames validated via ``safe_name``. The resolved path must stay
    under its base. Raises HTTP 400.
    """
    if kind == "docs":
        if docs_dir is None:
            raise HTTPException(status_code=400, detail=f"invalid kind: {kind!r}")
        name = safe_name(slug, docs_dir)
        path = (docs_dir / f"{name}.md").resolve()
        if not path.is_relative_to(docs_dir.resolve()):
            raise HTTPException(status_code=400, detail=f"invalid slug: {slug!r}")
        return path
    if kind not in ("concepts", "entities"):
        raise HTTPException(status_code=400, detail=f"invalid kind: {kind!r}")
    if not _SLUG_RE.match(slug or ""):
        raise HTTPException(status_code=400, detail=f"invalid slug: {slug!r}")
    base = concepts_dir if kind == "concepts" else entities_dir
    path = (base / f"{slug}.md").resolve()
    if not path.is_relative_to(base.resolve()):
        raise HTTPException(status_code=400, detail=f"invalid slug: {slug!r}")
    return path
