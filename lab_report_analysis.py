from typing import Any

LAB_REFERENCE_RANGES = {
    "wbc_count": {
        "min": 4.5,
        "max": 10.0,
        "unit": "x10^3/uL",
        "label": "WBC",
        "low_risk": "Leukopenia risk (reduced infection defense)",
        "high_risk": "Infection or inflammation risk",
    },
    "rbc_count": {
        "min": 4.2,
        "max": 5.4,
        "unit": "x10^6/uL",
        "label": "RBC",
        "low_risk": "Anemia risk",
        "high_risk": "Possible polycythemia or dehydration",
    },
    "hemoglobin": {
        "min": 12.0,
        "max": 17.5,
        "unit": "g/dL",
        "label": "Hgb",
        "low_risk": "Anemia risk",
        "high_risk": "Possible dehydration or blood disorder",
    },
    "hct": {
        "min": 36.1,
        "max": 44.3,
        "unit": "%",
        "label": "HCT",
        "low_risk": "Anemia or blood loss concern",
        "high_risk": "Dehydration/polycythemia concern",
    },
    "mcv": {
        "min": 27.0,
        "max": 31.0,
        "unit": "pg (project-specific)",
        "label": "MCV",
        "low_risk": "Microcytic pattern (iron deficiency consideration)",
        "high_risk": "Macrocytic pattern (B12/folate consideration)",
    },
    "mch": {
        "min": 30.0,
        "max": 37.0,
        "unit": "g/dL (project-specific)",
        "label": "MCH",
        "low_risk": "Hypochromic anemia pattern",
        "high_risk": "Macrocytic/hyperchromic trend",
    },
    "mchc": {
        "min": 33.0,
        "max": 36.0,
        "unit": "g/dL",
        "label": "MCHC",
        "low_risk": "Hypochromic anemia trend",
        "high_risk": "Hyperchromic cell trend",
    },
    "platelet_count": {
        "min": 150000.0,
        "max": 400000.0,
        "unit": "cells/uL",
        "label": "PLT",
        "low_risk": "Bleeding risk (thrombocytopenia)",
        "high_risk": "Clotting/inflammation risk",
    },
    "rdw_sd": {
        "min": 29.0,
        "max": 46.0,
        "unit": "fL",
        "label": "RDW-SD",
        "low_risk": "Possible uniform RBC size pattern",
        "high_risk": "RBC size variation (anemia workup suggested)",
    },
    "rdw_cv": {
        "min": 11.6,
        "max": 14.6,
        "unit": "%",
        "label": "RDW-CV",
        "low_risk": "Possible uniform RBC size pattern",
        "high_risk": "RBC size variation (anemia workup suggested)",
    },
    "mpv": {
        "min": 7.5,
        "max": 11.5,
        "unit": "fL",
        "label": "MPV",
        "low_risk": "Reduced platelet production trend",
        "high_risk": "Platelet activation/turnover trend",
    },
    "pct": {
        "min": 0.1,
        "max": 0.5,
        "unit": "ng/mL",
        "label": "PCT",
        "low_risk": "Low procalcitonin (usually reassuring)",
        "high_risk": "Bacterial infection/sepsis risk",
    },
    "neut": {
        "min": 1500.0,
        "max": 8000.0,
        "unit": "cells/uL",
        "label": "NEUT",
        "low_risk": "Neutropenia risk",
        "high_risk": "Acute infection/inflammation risk",
    },
    "lymph": {
        "min": 1000.0,
        "max": 4000.0,
        "unit": "cells/uL",
        "label": "LYMPH",
        "low_risk": "Lymphopenia concern",
        "high_risk": "Viral/immune activation trend",
    },
    "eo": {
        "min": 1.0,
        "max": 6.0,
        "unit": "%",
        "label": "EO",
        "low_risk": "Lower eosinophil proportion",
        "high_risk": "Allergy/parasitic inflammation risk",
    },
    "baso": {
        "min": 0.0,
        "max": 2.0,
        "unit": "%",
        "label": "BASO",
        "low_risk": "Low basophil proportion",
        "high_risk": "Allergic/inflammatory activity",
    },
    "ig": {
        "min": 1.0,
        "max": 2.0,
        "unit": "g",
        "label": "IG",
        "low_risk": "Below expected immunoglobulin support",
        "high_risk": "Elevated immunoglobulin exposure/use",
    },
    "nrbc": {
        "min": 0.0,
        "max": 0.0,
        "unit": "count",
        "label": "NRBC",
        "low_risk": "Normal",
        "high_risk": "Bone marrow stress/hypoxia concern",
    },
    "ret": {
        "min": 0.5,
        "max": 2.5,
        "unit": "%",
        "label": "RET",
        "low_risk": "Reduced marrow response",
        "high_risk": "Compensatory erythropoiesis (hemolysis/bleeding trend)",
    },
    "irf": {
        "min": 0.8,
        "max": 4.7,
        "unit": "%",
        "label": "IRF",
        "low_risk": "Low immature reticulocyte fraction",
        "high_risk": "Heightened marrow activity",
    },
    "lfr": {
        "min": 87.9,
        "max": 98.4,
        "unit": "%",
        "label": "LFR",
        "low_risk": "Reticulocyte maturity shift",
        "high_risk": "Reticulocyte maturity shift",
    },
    "mfr": {
        "min": 1.6,
        "max": 11.0,
        "unit": "%",
        "label": "MFR",
        "low_risk": "Reticulocyte maturity shift",
        "high_risk": "Reticulocyte maturity shift",
    },
    "hfr": {
        "min": 0.0,
        "max": 1.7,
        "unit": "%",
        "label": "HFR",
        "low_risk": "Reticulocyte maturity shift",
        "high_risk": "Reticulocyte maturity shift",
    },
    "blood_sugar_fasting": {
        "min": 70.0,
        "max": 99.0,
        "unit": "mg/dL",
        "label": "Blood Sugar Fasting",
        "low_risk": "Hypoglycemia risk",
        "high_risk": "Diabetes risk",
    },
    "creatinine": {
        "min": 0.6,
        "max": 1.3,
        "unit": "mg/dL",
        "label": "Creatinine",
        "low_risk": "Low muscle mass or nutritional concern",
        "high_risk": "Kidney dysfunction risk",
    },
    "urine_protein": {
        "min": 0.0,
        "max": 0.15,
        "unit": "g/day",
        "label": "Urine Protein",
        "low_risk": "Normal",
        "high_risk": "Kidney disease risk",
    },
    "urine_sugar": {
        "min": 0.0,
        "max": 0.0,
        "unit": "qualitative",
        "label": "Urine Sugar",
        "low_risk": "Normal",
        "high_risk": "Possible uncontrolled blood sugar",
    },
}

LAB_OPTIONAL_PARAMS = {
    "pdw": {"unit": "fL", "label": "PDW"},
    "p_lcr": {"unit": "%", "label": "P-LCR"},
    "mono": {"unit": "%", "label": "MONO"},
}


def evaluate_parameter(parameter: str, value: float) -> dict[str, Any]:
    key = parameter.strip().lower()
    if key not in LAB_REFERENCE_RANGES:
        return {
            "parameter": key,
            "value": value,
            "status": "Unknown",
            "warning": "No reference range available",
        }

    rule = LAB_REFERENCE_RANGES[key]
    minimum = rule["min"]
    maximum = rule["max"]

    if value < minimum:
        status = "Low"
        warning = rule["low_risk"]
    elif value > maximum:
        status = "High"
        warning = rule["high_risk"]
    else:
        status = "Normal"
        warning = "Within reference range"

    return {
        "parameter": key,
        "label": rule.get("label", key),
        "value": value,
        "status": status,
        "warning": warning,
        "unit": rule["unit"],
        "normal_range": f"{minimum} - {maximum}",
    }


def _derive_possible_conditions(abnormalities: list[dict[str, Any]]) -> set[str]:
    possible_conditions: set[str] = set()

    for item in abnormalities:
        key = item.get("parameter", "")
        status = item.get("status", "")
        warning = (item.get("warning") or "").lower()

        if key == "blood_sugar_fasting" and status == "High":
            possible_conditions.add("Diabetes risk")
        if key in {"creatinine", "urine_protein"} and status == "High":
            possible_conditions.add("Kidney function concern")
        if key in {"hemoglobin", "rbc_count", "hct", "mch", "mchc", "mcv", "rdw_cv", "rdw_sd"} and status in {"Low", "High"}:
            possible_conditions.add("Anemia / RBC disorder pattern")
        if key in {"wbc_count", "neut", "lymph", "pct"} and status == "High":
            possible_conditions.add("Infection / inflammatory process")
        if key in {"wbc_count", "neut", "lymph"} and status == "Low":
            possible_conditions.add("Immune suppression / marrow concern")
        if key in {"eo", "baso"} and status == "High":
            possible_conditions.add("Allergic / eosinophilic pattern")
        if key in {"platelet_count", "mpv"} and status == "Low":
            possible_conditions.add("Bleeding tendency / platelet deficiency")
        if key in {"platelet_count", "mpv"} and status == "High":
            possible_conditions.add("Platelet activation / thrombotic tendency")
        if key in {"ret", "irf", "lfr", "mfr", "hfr"} and status in {"Low", "High"}:
            possible_conditions.add("Reticulocyte maturation / marrow response change")
        if key == "nrbc" and status == "High":
            possible_conditions.add("Marrow stress / severe systemic illness concern")

        if "diabetes" in warning or "blood sugar" in warning:
            possible_conditions.add("Diabetes risk")
        if "kidney" in warning:
            possible_conditions.add("Kidney function concern")
        if "anemia" in warning:
            possible_conditions.add("Anemia / RBC disorder pattern")

    return possible_conditions


def analyze_lab_report(values: dict[str, float]) -> dict[str, Any]:
    findings = [evaluate_parameter(name, val) for name, val in values.items()]
    abnormalities = [f for f in findings if f.get("status") in {"Low", "High"}]

    possible_conditions = _derive_possible_conditions(abnormalities)
    recommendations = set()

    for item in abnormalities:
        recommendations.add(f"Follow-up for {item.get('label', item.get('parameter', 'parameter'))} abnormality")

    recommendations.add("Consult a physician for clinical correlation")

    if not abnormalities:
        possible_conditions.add("No major abnormalities detected")
        recommendations.add("Continue routine monitoring")

    return {
        "findings": findings,
        "abnormalities": abnormalities,
        "possible_conditions": sorted(possible_conditions),
        "recommendations": sorted(recommendations),
    }
