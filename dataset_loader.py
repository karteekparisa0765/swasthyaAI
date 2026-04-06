from pathlib import Path
from collections import defaultdict
from typing import Iterable
import random

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def _label_from_path(path: Path, root: Path) -> str:
    rel = path.relative_to(root)
    parts = rel.parts
    if len(parts) >= 3:
        return f"{parts[0]}__{parts[1]}".lower().strip()
    if len(parts) >= 2:
        return parts[0].lower().strip()
    return "unknown"


def collect_samples(data_dir: str) -> list[tuple[str, str]]:
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    samples: list[tuple[str, str]] = []
    for path in root.rglob("*"):
        if not path.is_file() or not is_image_file(path):
            continue
        label = _label_from_path(path, root)
        samples.append((str(path), label))

    if not samples:
        raise ValueError(f"No image files found in dataset path: {data_dir}")

    return samples


def build_class_index(samples: Iterable[tuple[str, str]]) -> dict[str, int]:
    labels = sorted({label for _, label in samples})
    return {label: idx for idx, label in enumerate(labels)}


def stratified_split(
    samples: list[tuple[str, str]],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    if val_ratio < 0 or test_ratio < 0 or val_ratio + test_ratio >= 1:
        raise ValueError("Invalid split ratios. Need val>=0, test>=0, and val+test<1.")

    buckets: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for sample in samples:
        buckets[sample[1]].append(sample)

    rng = random.Random(seed)
    train, val, test = [], [], []

    for label, items in buckets.items():
        _ = label
        items = items[:]
        rng.shuffle(items)

        n = len(items)
        n_test = max(1, int(round(n * test_ratio))) if n >= 3 and test_ratio > 0 else 0
        n_val = max(1, int(round(n * val_ratio))) if n >= 3 and val_ratio > 0 else 0

        if n_test + n_val >= n:
            n_test = max(0, min(n - 2, n_test))
            n_val = max(0, min(n - 1 - n_test, n_val))

        test.extend(items[:n_test])
        val.extend(items[n_test : n_test + n_val])
        train.extend(items[n_test + n_val :])

    if not train:
        raise ValueError("Train split is empty. Add more data or reduce val/test ratios.")

    return train, val, test