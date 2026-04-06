import io
import importlib
import re
from typing import Any

import numpy as np
from PIL import Image, ImageOps

try:
    from pypdf import PdfReader
except Exception:  # pragma: no cover
    PdfReader = None

try:
    import pytesseract
except Exception:  # pragma: no cover
    pytesseract = None

try:
    import easyocr
except Exception:  # pragma: no cover
    easyocr = None


VALUE_PATTERN = re.compile(r"([0-9][0-9,]*(?:\.[0-9]+)?)")
RANGE_SPAN_PATTERN = re.compile(r"[0-9]+(?:\.[0-9]+)?\s*-\s*[0-9]+(?:\.[0-9]+)?")

FIELD_ALIASES = {
    "hemoglobin": [r"hemoglobin", r"haemoglobin", r"hemoglobln", r"hgb", r"hb"],
    "wbc_count": [r"wbc\s*count", r"total\s*wbc", r"white\s*blood\s*cell", r"wbc"],
    "rbc_count": [r"rbc\s*count", r"red\s*blood\s*cell", r"rbc"],
    "hct": [r"hematocrit", r"haematocrit", r"hct"],
    "mcv": [r"mcv", r"mean\s*corpuscular\s*volume"],
    "mch": [r"mch", r"mean\s*corpuscular\s*hemoglobin"],
    "mchc": [r"mchc", r"mean\s*corpuscular\s*hemoglobin\s*concentration"],
    "platelet_count": [r"platelet\s*count", r"platelets?", r"plt"],
    "rdw_sd": [r"rdw[-\s]*sd"],
    "rdw_cv": [r"rdw[-\s]*cv"],
    "pdw": [r"pdw", r"platelet\s*distribution\s*width"],
    "mpv": [r"mpv", r"mean\s*platelet\s*volume"],
    "p_lcr": [r"p[-\s]*lcr", r"platelet\s*large\s*cell\s*ratio"],
    "pct": [r"pct", r"procalcitonin"],
    "neut": [r"neut", r"neutrophils?", r"neu%"],
    "lymph": [r"lymph", r"lymphocytes?", r"lym%", r"lym#"],
    "mono": [r"mono", r"monocytes?"],
    "eo": [r"eo", r"eosinophils?", r"eos%"],
    "baso": [r"baso", r"basophils?", r"bas%"],
    "ig": [r"\big\b", r"intravenous\s*immunoglobulin"],
    "nrbc": [r"nrbc", r"nucleated\s*red\s*blood\s*cells?"],
    "ret": [r"ret", r"reticulocytes?"],
    "irf": [r"irf", r"immature\s*reticulocyte\s*fraction"],
    "lfr": [r"lfr", r"low\s*fluorescence\s*ratio"],
    "mfr": [r"mfr", r"medium\s*fluorescence\s*ratio"],
    "hfr": [r"hfr", r"high\s*fluorescence\s*ratio"],
    "blood_sugar_fasting": [r"blood\s*sugar\s*fasting", r"fasting\s*blood\s*sugar", r"fbs"],
    "creatinine": [r"creatinine", r"creatinlne", r"serum\s*creatinine"],
    "urine_protein": [r"urine\s*protein", r"protein\s*urine", r"albumin"],
    "urine_sugar": [r"urine\s*sugar", r"sugar\s*urine", r"glucose\s*urine", r"urine\s*glucose"],
}

FIELD_KEYWORDS = {
    "hemoglobin": [("hemoglobin",), ("haemoglobin",), ("hemoglobln",), ("hgb",), ("hb",)],
    "wbc_count": [("wbc",), ("white", "blood", "cell")],
    "rbc_count": [("rbc",), ("red", "blood", "cell")],
    "hct": [("hematocrit",), ("hct",)],
    "mcv": [("mcv",)],
    "mch": [("mch",)],
    "mchc": [("mchc",)],
    "platelet_count": [("platelet",), ("plt",)],
    "rdw_sd": [("rdw", "sd")],
    "rdw_cv": [("rdw", "cv")],
    "pdw": [("pdw",)],
    "mpv": [("mpv",)],
    "p_lcr": [("p", "lcr"), ("platelet", "ratio")],
    "pct": [("pct",), ("procalcitonin",)],
    "neut": [("neut",), ("neutrophil",)],
    "lymph": [("lymph",), ("lymphocyte",), ("lym",)],
    "mono": [("mono",), ("monocyte",)],
    "eo": [("eo",), ("eosinophil",), ("eos",)],
    "baso": [("baso",), ("basophil",), ("bas",)],
    "ig": [("ig",), ("immunoglobulin",)],
    "nrbc": [("nrbc",), ("nucleated", "red", "blood")],
    "ret": [("ret",), ("reticulocyte",)],
    "irf": [("irf",), ("immature", "reticulocyte")],
    "lfr": [("lfr",), ("low", "fluorescence")],
    "mfr": [("mfr",), ("medium", "fluorescence")],
    "hfr": [("hfr",), ("high", "fluorescence")],
    "blood_sugar_fasting": [("blood", "sugar", "fasting"), ("fasting", "blood", "sugar"), ("fbs",)],
    "creatinine": [("creatinine",), ("creatinlne",)],
    "urine_protein": [("urine", "protein"), ("albumin",)],
    "urine_sugar": [("urine", "sugar"), ("urine", "glucose")],
}

_OCR_SUBS = {
    "w8c": "wbc",
    "c0unt": "count",
    "hemogiobin": "hemoglobin",
    "heamoglobin": "hemoglobin",
    "piatelet": "platelet",
    "creatinlne": "creatinine",
    "urin": "urine",
    "lym#": "lym",
    "rdw-sd": "rdw sd",
    "rdw-cv": "rdw cv",
    "p-lcr": "p lcr",
}

_EASYOCR_READER = None


def _ensure_ocr_backends() -> None:
    global pytesseract, easyocr

    if pytesseract is None:
        try:
            pytesseract = importlib.import_module("pytesseract")
        except Exception:
            pytesseract = None

    if easyocr is None:
        try:
            easyocr = importlib.import_module("easyocr")
        except Exception:
            easyocr = None


def _to_float(raw: str) -> float:
    return float(raw.replace(",", ""))


def _normalize_ocr_text(text: str) -> str:
    lines = []
    for raw_line in (text or "").lower().splitlines():
        line = raw_line.replace("|", " ").replace("/", " ")
        line = re.sub(r"\s+", " ", line).strip()
        for bad, good in _OCR_SUBS.items():
            line = line.replace(bad, good)
        lines.append(line)
    return "\n".join(lines)


def get_ocr_backend_status() -> dict[str, bool]:
    _ensure_ocr_backends()
    return {
        "pytesseract": pytesseract is not None,
        "easyocr": easyocr is not None,
    }


def _extract_value_from_line(line: str) -> float | None:
    cleaned = re.sub(r"10\s*\^\s*\d+", " ", line)
    ranges = [m.span() for m in RANGE_SPAN_PATTERN.finditer(cleaned)]

    number_matches = list(VALUE_PATTERN.finditer(cleaned))
    candidates = []

    for match in number_matches:
        span = match.span()
        in_range = any(span[0] >= lo and span[1] <= hi for lo, hi in ranges)
        if not in_range:
            candidates.append(match.group(1))

    if candidates:
        return _to_float(candidates[0])

    if number_matches:
        return _to_float(number_matches[0].group(1))

    return None


def _extract_numeric_near_alias(text: str, alias_pattern: str) -> float | None:
    pattern = re.compile(rf"(?:{alias_pattern})\s*[:=\-]?\s*([^\n\r]*)", re.IGNORECASE)
    for match in pattern.finditer(text):
        tail = match.group(1)
        detected = _extract_value_from_line(tail)
        if detected is not None:
            return detected

    reverse_pattern = re.compile(rf"([^\n\r]*?)\s*(?:{alias_pattern})", re.IGNORECASE)
    for match in reverse_pattern.finditer(text):
        head = match.group(1)
        detected = _extract_value_from_line(head)
        if detected is not None:
            return detected

    return None


def _line_contains_keyword_group(line: str, groups: list[tuple[str, ...]]) -> bool:
    compact = _normalize_ocr_text(line)
    return any(all(token in compact for token in group) for group in groups)


def _extract_from_line_fallback(text: str, field: str) -> float | None:
    groups = FIELD_KEYWORDS.get(field, [])
    lines = text.splitlines()

    for idx, line in enumerate(lines):
        if not _line_contains_keyword_group(line, groups):
            continue

        detected = _extract_value_from_line(line)
        if detected is not None:
            return detected

        for offset in (1, 2):
            next_idx = idx + offset
            if next_idx < len(lines):
                detected = _extract_value_from_line(lines[next_idx])
                if detected is not None:
                    return detected

    return None


def _extract_urine_sugar(text: str) -> float | None:
    lines = text.splitlines()

    for line in lines:
        if not _line_contains_keyword_group(line, FIELD_KEYWORDS["urine_sugar"]):
            continue

        lower_line = _normalize_ocr_text(line)
        if "negative" in lower_line or "nil" in lower_line or "absent" in lower_line:
            return 0.0
        if "positive" in lower_line or "present" in lower_line:
            return 1.0

        detected = _extract_value_from_line(line)
        if detected is not None:
            return detected

    return None


def _apply_table_heuristics(text: str, values: dict[str, float]) -> None:
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    if "platelet_count" not in values:
        for idx, line in enumerate(lines):
            normalized = _normalize_ocr_text(line)
            has_platelet_range = re.search(r"\b150\b", normalized) and re.search(
                r"\b450\b", normalized
            )
            if not has_platelet_range:
                continue

            detected = None
            if idx > 0:
                detected = _extract_value_from_line(lines[idx - 1])

            if detected is None:
                detected = _extract_value_from_line(line)

            if detected is not None and 20 <= detected <= 1000:
                values["platelet_count"] = detected
                break

    if "hemoglobin" not in values:
        for line in lines:
            normalized = _normalize_ocr_text(line)
            if "hemoglob" not in normalized:
                continue

            detected = _extract_value_from_line(line)
            if detected is not None and 3 <= detected <= 25:
                values["hemoglobin"] = detected
                break


def extract_lab_values(report_text: str) -> dict[str, float]:
    text = report_text or ""
    normalized_text = _normalize_ocr_text(text)
    values: dict[str, float] = {}

    for field, aliases in FIELD_ALIASES.items():
        if field == "urine_sugar":
            detected = _extract_urine_sugar(normalized_text)
        else:
            detected = None
            for alias in aliases:
                detected = _extract_numeric_near_alias(normalized_text, alias)
                if detected is not None:
                    break
            if detected is None:
                detected = _extract_from_line_fallback(normalized_text, field)

        if detected is not None:
            values[field] = detected

    _apply_table_heuristics(normalized_text, values)
    return values


def _read_text_from_pdf(file_bytes: bytes) -> tuple[str, str | None]:
    if PdfReader is None:
        return "", "PDF parsing requires pypdf. Install dependencies and retry."

    reader = PdfReader(io.BytesIO(file_bytes))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    return text, None


def _preprocess_image(file_bytes: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(file_bytes)).convert("L")
    image = ImageOps.autocontrast(image)
    image = image.point(lambda x: 0 if x < 155 else 255)
    return image


def _ocr_with_pytesseract(image: Image.Image) -> tuple[str, str | None]:
    _ensure_ocr_backends()
    if pytesseract is None:
        return "", "pytesseract not available"

    try:
        text = pytesseract.image_to_string(image)
        return text, None
    except Exception as exc:
        return "", f"pytesseract OCR failed: {exc}"


def _ocr_with_easyocr(image: Image.Image) -> tuple[str, str | None]:
    global _EASYOCR_READER
    _ensure_ocr_backends()

    if easyocr is None:
        return "", "easyocr not available"

    try:
        if _EASYOCR_READER is None:
            _EASYOCR_READER = easyocr.Reader(["en"], gpu=False)

        results = _EASYOCR_READER.readtext(np.array(image), detail=0)
        text = "\n".join(results)
        return text, None
    except Exception as exc:
        return "", f"easyocr OCR failed: {exc}"


def _read_text_from_image(file_bytes: bytes) -> tuple[str, str | None]:
    image = _preprocess_image(file_bytes)

    text, err = _ocr_with_pytesseract(image)
    if text.strip():
        return text, None

    text, err2 = _ocr_with_easyocr(image)
    if text.strip():
        return text, None

    return "", (
        "Image OCR failed. Install either: "
        "1) pytesseract + system Tesseract OCR, or "
        "2) easyocr package."
        f" Details: {err or 'pytesseract unavailable'}; {err2 or 'easyocr unavailable'}"
    )


def parse_uploaded_report(file_name: str, file_bytes: bytes) -> tuple[str, dict[str, float], str | None]:
    extension = file_name.lower().rsplit(".", maxsplit=1)[-1] if "." in file_name else ""

    try:
        if extension in {"txt", "csv"}:
            text = file_bytes.decode("utf-8", errors="ignore")
            error = None
        elif extension == "pdf":
            text, error = _read_text_from_pdf(file_bytes)
        elif extension in {"png", "jpg", "jpeg", "bmp", "tif", "tiff"}:
            text, error = _read_text_from_image(file_bytes)
        else:
            text = file_bytes.decode("utf-8", errors="ignore")
            error = None
    except Exception as exc:
        return "", {}, f"Could not read report: {exc}"

    if error:
        return text, {}, error

    values = extract_lab_values(text)
    if not values:
        return text, {}, "No known lab parameters were extracted from the uploaded report."

    return text, values, None


def missing_parameters(extracted_values: dict[str, Any], required_fields: list[str]) -> list[str]:
    return [field for field in required_fields if field not in extracted_values]

