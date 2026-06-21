import config
from pathlib import Path
from docx import Document
from core import docexport
from core import paper_structure as ps


def test_export_subset_includes_only_selected(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(config, "SECTIONS_DIR", tmp_path / "sections")
    (tmp_path / "sections").mkdir()
    monkeypatch.setattr(ps, "SECTIONS_DIR", tmp_path / "sections")
    ps.save_outline([("intro", "Introduction", 100), ("methods", "Methods", 100)])
    ps.save_section("intro", "Introduction", "Intro body text.", "draft")
    ps.save_section("methods", "Methods", "Methods body text.", "draft")
    out = tmp_path / "p.docx"
    docexport.export_full_paper(out, section_ids=["intro"])
    text = "\n".join(p.text for p in Document(str(out)).paragraphs)
    assert "Introduction" in text and "Intro body text." in text
    assert "Methods body text." not in text
