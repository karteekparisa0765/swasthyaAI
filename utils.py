from typing import Optional


def normalize_condition(value: Optional[str]) -> str:
    if not value:
        return ""
    return " ".join(value.lower().strip().split())


def is_blank(value: Optional[str]) -> bool:
    return not value or not value.strip()
