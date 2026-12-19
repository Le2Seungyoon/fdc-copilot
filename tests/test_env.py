from fdc_copilot.config import load_env


def test_load_env_sets_missing_only(tmp_path, monkeypatch):
    p = tmp_path / ".env"
    p.write_text("# comment\nA_KEY=from-file\nB_KEY = 'quoted'\nC_KEY=from-file\nEMPTY=\n", encoding="utf-8")
    monkeypatch.delenv("A_KEY", raising=False)
    monkeypatch.delenv("B_KEY", raising=False)
    monkeypatch.delenv("EMPTY", raising=False)
    monkeypatch.setenv("C_KEY", "from-shell")
    load_env(p)
    import os

    assert os.environ["A_KEY"] == "from-file"
    assert os.environ["B_KEY"] == "quoted"
    assert os.environ["C_KEY"] == "from-shell"
    assert "EMPTY" not in os.environ


def test_load_env_missing_file_is_fine(tmp_path):
    load_env(tmp_path / "nope.env")
