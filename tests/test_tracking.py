from fdc_copilot.data.lam import load_lam
from fdc_copilot.data.split import dev_folds, fold_data
from fdc_copilot.tracking import build_run_card, log_run


def test_log_run_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    monkeypatch.setenv("WANDB_SILENT", "true")
    log_run(
        "pca-recenter", "detect|dev-loro-v1|lam-test", {"q": 0.99}, {"total/fa_rate": 0.5},
        {"declared": {}, "measured": {}}, hypothesis="H01",
    )
    assert list(tmp_path.rglob("*.wandb"))


def test_run_card_measures_folds(lam_path):
    ws = load_lam(lam_path)
    card = build_run_card({"q": 0.99}, [fold_data(ws, f) for f in dev_folds()], lam_path)
    assert card["measured"]["folds"]["31->29"] == {
        "n_reference": 36, "n_calib": 5, "n_eval_normal": 29, "n_eval_fault": 9,
    }
    assert card["measured"]["excluded_wafers"] == ["l3125"] and len(card["measured"]["data_sha256"]) == 64
