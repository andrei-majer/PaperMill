"""Version manifest numbering and atomic writes."""
import json

import pytest

from core import versioning


@pytest.fixture
def vdir(tmp_path, monkeypatch):
    """Point versioning at a temp dir with the export and status calls stubbed."""
    monkeypatch.setattr(versioning, "VERSIONS_DIR", tmp_path)
    monkeypatch.setattr(versioning, "MANIFEST_PATH", tmp_path / "manifest.json")
    monkeypatch.setattr(versioning, "export_full_paper",
                        lambda out, section_ids=None: out.write_bytes(b"PK\x03\x04"))
    monkeypatch.setattr(versioning, "list_sections_status",
                        lambda: [{"status": "done"}, {"status": "empty"}])
    return tmp_path


def test_version_numbers_are_unique_after_a_delete(vdir):
    """len(manifest) + 1 reused a live number: drop v2 of three and the next
    save was numbered 3, colliding with the existing v3."""
    for label in ("one", "two", "three"):
        versioning.save_version(label)
    assert [e["version"] for e in versioning.list_versions()] == [1, 2, 3]

    versioning.delete_version(2)
    versioning.save_version("four")

    versions = [e["version"] for e in versioning.list_versions()]
    assert len(versions) == len(set(versions)), f"duplicate version numbers: {versions}"
    assert versions == [1, 3, 4]


def test_delete_removes_the_docx_and_the_entry(vdir):
    entry = versioning.save_version("one")
    assert (vdir / entry["filename"]).exists()
    versioning.delete_version(entry["version"])
    assert not (vdir / entry["filename"]).exists()
    assert versioning.list_versions() == []


def test_delete_unknown_version_raises(vdir):
    versioning.save_version("one")
    with pytest.raises(ValueError):
        versioning.delete_version(99)


def test_manifest_write_leaves_no_temp_file(vdir):
    versioning.save_version("one")
    assert json.loads((vdir / "manifest.json").read_text(encoding="utf-8"))
    assert not (vdir / "manifest.json.tmp").exists()
