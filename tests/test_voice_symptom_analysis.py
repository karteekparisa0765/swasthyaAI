from voice_symptom_analysis import (
    add_symptom_feedback,
    analyze_voice_symptoms,
    extract_symptoms,
    list_symptom_feedback,
    match_conditions,
)


def test_extract_symptoms_tokenizes_input():
    symptoms = extract_symptoms("I have fever and headaches")
    assert "fever" in symptoms
    assert "headache" in symptoms


def test_match_conditions_returns_likely_diseases_for_single_symptom():
    matches = match_conditions(["calf", "pain"])
    assert len(matches) >= 1
    assert matches[0]["condition"] == "Varicose Veins"


def test_analyze_voice_symptoms_rashes_finds_skin_diseases():
    output = analyze_voice_symptoms("rashes")
    assert output["likely_diseases"]
    labels = {item["condition"].lower() for item in output["likely_diseases"]}
    assert "psoriasis" in labels


def test_analyze_voice_symptoms_includes_treatment():
    output = analyze_voice_symptoms("calf pains")
    assert output["likely_diseases"]
    assert output["likely_diseases"][0].get("treatment")


def test_unknown_symptom_requests_feedback():
    output = analyze_voice_symptoms("xyzabcqwerty symptom")
    assert output["needs_feedback"] is True


def test_feedback_saved_and_reused_for_matching():
    add_symptom_feedback("ankle numbness", "Peripheral Neuropathy", "Neurology consult and glucose control.")
    output = analyze_voice_symptoms("ankle numbness")
    assert output["likely_diseases"]
    assert output["likely_diseases"][0]["condition"] == "Peripheral Neuropathy"


def test_analyze_voice_symptoms_direct_disease_name_match():
    output = analyze_voice_symptoms("psoriasis")
    assert output["likely_diseases"]
    assert output["likely_diseases"][0]["condition"].lower() == "psoriasis"


def test_list_symptom_feedback_contains_saved_entry():
    add_symptom_feedback("temporary tingling hand", "TemporaryCondition", "Observe and consult physician")
    rows = list_symptom_feedback()
    assert any((r.get("symptom") == "temporary tingling hand" and r.get("disease") == "TemporaryCondition") for r in rows)
