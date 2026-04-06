from medical_db import get_medical_info


def test_get_medical_info_from_builtin_db():
    info = get_medical_info("PNEUMONIA XRAY")
    assert info is not None
    assert info["severity"] == "Moderate"
