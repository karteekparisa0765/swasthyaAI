import io
from types import SimpleNamespace

from PIL import Image

import lab_report_parser
from lab_report_parser import extract_lab_values, parse_uploaded_report


def test_extract_lab_values_from_plain_text():
    text = """
    Hemoglobin: 11.2 g/dL
    WBC Count: 14,500 cells/uL
    Platelet Count: 240000
    Fasting Blood Sugar: 164 mg/dL
    Creatinine: 1.7 mg/dL
    Urine Protein: 0.3 g/day
    Urine Sugar: Positive
    """

    values = extract_lab_values(text)

    assert values["hemoglobin"] == 11.2
    assert values["wbc_count"] == 14500.0
    assert values["blood_sugar_fasting"] == 164.0
    assert values["creatinine"] == 1.7
    assert values["urine_sugar"] == 1.0


def test_extract_lab_values_supports_negative_urine_sugar():
    text = "Urine Glucose: Negative"
    values = extract_lab_values(text)
    assert values["urine_sugar"] == 0.0


def test_extract_lab_values_from_noisy_ocr_text():
    text = """
    HemogIobin 13.8 g/dL
    W8C C0unt 11,200
    Piatelet Count 245000
    FBS 126
    Creatinlne 1.4
    Urine Glucose Positive
    """
    values = extract_lab_values(text)
    assert values["hemoglobin"] == 13.8
    assert values["wbc_count"] == 11200.0
    assert values["platelet_count"] == 245000.0
    assert values["blood_sugar_fasting"] == 126.0
    assert values["creatinine"] == 1.4
    assert values["urine_sugar"] == 1.0


def test_extract_lab_values_from_hospital_cbc_dump():
    text = """
    GNU Solidarlo Hospltal
    COMPLETE BLOOD COUNT
    Hemoglobln
    11.0 _
    16.0
    g/L
    WBC
    4.5-11
    10^ 3uL
    256
    150.450
    10^ 3uL
    """
    values = extract_lab_values(text)
    assert values["hemoglobin"] == 11.0
    assert values["wbc_count"] == 4.5
    assert values["platelet_count"] == 256.0


def test_parse_uploaded_image_report_uses_ocr(monkeypatch):
    fake_text = "Hemoglobin: 12.4\nWBC Count: 8000\nUrine Sugar: Negative"
    monkeypatch.setattr(
        lab_report_parser,
        "pytesseract",
        SimpleNamespace(image_to_string=lambda _img: fake_text),
    )

    image = Image.new("RGB", (50, 50), color="white")
    buf = io.BytesIO()
    image.save(buf, format="PNG")

    text, values, error = parse_uploaded_report("sample.png", buf.getvalue())

    assert error is None
    assert "Hemoglobin" in text
    assert values["hemoglobin"] == 12.4
    assert values["wbc_count"] == 8000.0
    assert values["urine_sugar"] == 0.0


def test_parse_uploaded_image_report_falls_back_to_easyocr(monkeypatch):
    monkeypatch.setattr(lab_report_parser, "pytesseract", None)

    class FakeReader:
        def __init__(self, *_args, **_kwargs):
            pass

        def readtext(self, _array, detail=0):
            _ = detail
            return ["Hemoglobin: 13.1", "WBC Count: 7600", "Urine Sugar: Positive"]

    monkeypatch.setattr(lab_report_parser, "_EASYOCR_READER", None)
    monkeypatch.setattr(
        lab_report_parser,
        "easyocr",
        SimpleNamespace(Reader=FakeReader),
    )

    image = Image.new("RGB", (40, 40), color="white")
    buf = io.BytesIO()
    image.save(buf, format="PNG")

    text, values, error = parse_uploaded_report("fallback.png", buf.getvalue())

    assert error is None
    assert "Hemoglobin" in text
    assert values["hemoglobin"] == 13.1
    assert values["wbc_count"] == 7600.0
    assert values["urine_sugar"] == 1.0
