from storage import JsonStore
from utils import normalize_condition

FILE = "learned_medical_data.json"
_store = JsonStore(FILE, {})


def load_data():
    return _store.load()


def add_medical_data(condition, description, severity, treatment):
    normalized = normalize_condition(condition)
    if not normalized:
        return

    data = load_data()
    data[normalized] = {
        "description": (description or "").strip(),
        "severity": (severity or "").strip(),
        "treatment": (treatment or "").strip(),
    }
    _store.save(data)


def get_learned_medical_data(condition):
    normalized = normalize_condition(condition)
    return load_data().get(normalized)
