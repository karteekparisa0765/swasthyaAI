import io
from functools import lru_cache
from pathlib import Path
from typing import BinaryIO, Union

import torch
from PIL import Image

from imaging_model import build_backbone, build_transforms

ImageInput = Union[str, bytes, BinaryIO]
DEFAULT_CHECKPOINT = Path("models/imaging/best_model.pt")
TRAINED_CONFIDENCE_THRESHOLD = 0.9
TRAINED_MARGIN_THRESHOLD = 0.25


@lru_cache(maxsize=2)
def load_trained_classifier(checkpoint_path: str = str(DEFAULT_CHECKPOINT)):
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        return None

    checkpoint = torch.load(ckpt_path, map_location="cpu")
    num_classes = int(checkpoint["num_classes"])
    backbone = checkpoint.get("backbone", "resnet18")
    image_size = int(checkpoint.get("image_size", 224))

    model = build_backbone(backbone=backbone, num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    _, eval_tf = build_transforms(image_size=image_size)
    idx_to_class = {int(v): k for k, v in checkpoint["class_to_idx"].items()}

    return {
        "model": model,
        "transform": eval_tf,
        "idx_to_class": idx_to_class,
        "checkpoint": checkpoint,
    }


def _read_image(image_input: ImageInput) -> Image.Image:
    if isinstance(image_input, bytes):
        return Image.open(io.BytesIO(image_input)).convert("RGB")
    if hasattr(image_input, "read"):
        return Image.open(io.BytesIO(image_input.read())).convert("RGB")
    return Image.open(image_input).convert("RGB")


def predict_with_trained_model(
    image_input: ImageInput,
    checkpoint_path: str = str(DEFAULT_CHECKPOINT),
    top_k: int = 5,
):
    loaded = load_trained_classifier(checkpoint_path)
    if loaded is None:
        return None

    model = loaded["model"]
    transform = loaded["transform"]
    idx_to_class = loaded["idx_to_class"]

    image = _read_image(image_input)
    image_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        logits = model(image_tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0)

    values, indices = torch.topk(probs, k=min(top_k, probs.numel()))
    top_matches = []

    for score, idx in zip(values.tolist(), indices.tolist()):
        top_matches.append(
            {
                "condition": idx_to_class[int(idx)],
                "score": round(float(score), 4),
                "source": "trained_model",
            }
        )

    best = top_matches[0]
    second_score = top_matches[1]["score"] if len(top_matches) > 1 else 0.0
    margin = float(best["score"] - second_score)

    unaware = bool(
        best["score"] < TRAINED_CONFIDENCE_THRESHOLD or margin < TRAINED_MARGIN_THRESHOLD
    )

    if unaware:
        return {
            "condition": "Unknown Condition",
            "confidence": round(float(best["score"]), 2),
            "source": "trained_model",
            "top_matches": top_matches,
            "unaware": True,
            "uncertainty_reason": "low_confidence_or_margin",
            "top_margin": round(margin, 4),
        }

    return {
        "condition": best["condition"],
        "confidence": round(float(best["score"]), 2),
        "source": "trained_model",
        "top_matches": top_matches,
        "unaware": False,
        "top_margin": round(margin, 4),
    }