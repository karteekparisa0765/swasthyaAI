def generate_medical_report(condition, confidence, info):
    report = {
        "detected_condition": condition,
        "model_confidence": confidence,
    }

    if info:
        report.update(
            {
                "description": info.get("description"),
                "severity": info.get("severity"),
                "treatment": info.get("treatment"),
            }
        )
    else:
        report["status"] = "Medical knowledge not available"

    return report
