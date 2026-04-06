import shutil
from pathlib import Path

from asev_memory import add_condition, add_medical_data, get_medical_info, load_conditions


TMP_DIR = Path("tests/.tmp_memory")


def _reset_tmp_dir():
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
    TMP_DIR.mkdir(parents=True, exist_ok=True)


def test_add_condition_and_load_conditions(monkeypatch):
    _reset_tmp_dir()
    monkeypatch.chdir(TMP_DIR)

    add_condition("  Rare Syndrome ")
    add_condition("rare syndrome")

    conditions = load_conditions()
    assert conditions == ["rare syndrome"]


def test_add_and_get_medical_data(monkeypatch):
    _reset_tmp_dir()
    monkeypatch.chdir(TMP_DIR)

    add_medical_data(
        "Rare Syndrome",
        "Example description",
        "High",
        "Example treatment",
    )

    info = get_medical_info("rare syndrome")
    assert info is not None
    assert info["description"] == "Example description"
    assert info["severity"] == "High"
    assert info["treatment"] == "Example treatment"
