from datetime import datetime, timezone
from typing import Any

from storage import JsonStore
from utils import normalize_condition

_ANALYSIS_STORE = JsonStore("analysis_events.json", [])
_LEARNING_STORE = JsonStore("learning_events.json", [])


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def log_analysis(condition: str, confidence: float, known: bool) -> None:
    events = _ANALYSIS_STORE.load()
    events.append(
        {
            "timestamp": _utc_now_iso(),
            "condition": normalize_condition(condition),
            "confidence": float(confidence),
            "known": bool(known),
        }
    )
    _ANALYSIS_STORE.save(events)


def get_analysis_events() -> list[dict[str, Any]]:
    return _ANALYSIS_STORE.load()


def log_learning(condition: str, severity: str) -> None:
    events = _LEARNING_STORE.load()
    events.append(
        {
            "timestamp": _utc_now_iso(),
            "condition": normalize_condition(condition),
            "severity": (severity or "").strip(),
        }
    )
    _LEARNING_STORE.save(events)


def get_learning_events() -> list[dict[str, Any]]:
    return _LEARNING_STORE.load()
