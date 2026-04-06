from medical_report import generate_medical_report


def test_generate_medical_report_with_info():
    info = {
        "description": "Desc",
        "severity": "Moderate",
        "treatment": "Treatment",
    }

    report = generate_medical_report("pneumonia xray", 0.91, info)

    assert report["detected_condition"] == "pneumonia xray"
    assert report["model_confidence"] == 0.91
    assert report["description"] == "Desc"


def test_generate_medical_report_without_info():
    report = generate_medical_report("Unknown Condition", 0.42, None)
    assert report["status"] == "Medical knowledge not available"
