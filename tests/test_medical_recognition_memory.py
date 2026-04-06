import medical_recognition


def test_get_image_memory_overview_sorts_by_samples(monkeypatch):
    monkeypatch.setattr(
        medical_recognition,
        "_PROTOTYPE_STORE",
        type("StubStore", (), {"load": lambda _self: {
            "a": {"count": 2, "updated_at": "2026-01-01"},
            "b": {"count": 5, "updated_at": "2026-01-02"},
        }})(),
    )

    rows = medical_recognition.get_image_memory_overview()
    assert rows[0]["condition"] == "b"
    assert rows[0]["samples"] == 5


def test_load_conditions_includes_prototype_conditions(monkeypatch):
    monkeypatch.setattr(medical_recognition, "BASE_CONDITIONS", ["pneumonia xray"])
    monkeypatch.setattr(medical_recognition, "get_learned_conditions", lambda: ["brain tumor mri"])
    monkeypatch.setattr(
        medical_recognition,
        "_PROTOTYPE_STORE",
        type("StubStore", (), {"load": lambda _self: {"new rare disease": {"count": 3}}})(),
    )

    conditions = medical_recognition.load_conditions()
    assert "pneumonia xray" in conditions
    assert "brain tumor mri" in conditions
    assert "new rare disease" in conditions
