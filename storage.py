import json
from pathlib import Path
from typing import Any


class JsonStore:
    """Small JSON file helper with safe defaults for missing/corrupt files."""

    def __init__(self, file_path: str, default: Any):
        self.path = Path(file_path)
        self.default = default

    def load(self) -> Any:
        if not self.path.exists():
            return self.default.copy() if hasattr(self.default, "copy") else self.default

        try:
            with self.path.open("r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return self.default.copy() if hasattr(self.default, "copy") else self.default

    def save(self, value: Any) -> None:
        with self.path.open("w", encoding="utf-8") as f:
            json.dump(value, f, indent=2, ensure_ascii=False)
