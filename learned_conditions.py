from storage import JsonStore
from utils import normalize_condition

FILE = "learned_conditions.json"
_store = JsonStore(FILE, [])


def add_condition(condition):
    normalized = normalize_condition(condition)
    if not normalized:
        return

    data = _store.load()
    if normalized not in data:
        data.append(normalized)
        data.sort()
        _store.save(data)


def get_learned_conditions():
    return _store.load()
