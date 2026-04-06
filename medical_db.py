from learned_medical_data import get_learned_medical_data
from utils import normalize_condition

MEDICAL_DB = {
    "pneumonia xray": {
        "description": "Lung infection causing inflammation",
        "severity": "Moderate",
        "treatment": "Antibiotics and oxygen therapy",
    },
    "brain tumor mri": {
        "description": "Abnormal brain cell growth",
        "severity": "High",
        "treatment": "Surgery or radiation therapy",
    },
    "bone fracture xray": {
        "description": "Break in bone structure",
        "severity": "Moderate",
        "treatment": "Casting or surgery",
    },
}


def get_medical_info(condition):
    normalized = normalize_condition(condition)

    if normalized in MEDICAL_DB:
        return MEDICAL_DB[normalized]

    return get_learned_medical_data(normalized)
