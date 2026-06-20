import config
from core import paper_structure as ps


def test_save_outline_rebuilds_index(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    ps.save_outline([("xsec", "X Section", 123)])
    assert ps.get_section_title("xsec") == "X Section"
    assert ps.get_section_target_words("xsec") == 123
