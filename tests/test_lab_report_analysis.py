from lab_report_analysis import analyze_lab_report, evaluate_parameter


def test_evaluate_parameter_high_blood_sugar():
    result = evaluate_parameter("blood_sugar_fasting", 160)
    assert result["status"] == "High"
    assert "Diabetes" in result["warning"]


def test_analyze_lab_report_detects_abnormalities():
    values = {
        "hemoglobin": 10.0,
        "wbc_count": 16000,
        "platelet_count": 200000,
        "blood_sugar_fasting": 170,
        "creatinine": 1.8,
        "urine_protein": 0.4,
        "urine_sugar": 1,
    }
    report = analyze_lab_report(values)
    assert len(report["abnormalities"]) >= 1
    assert "Diabetes risk" in report["possible_conditions"]
