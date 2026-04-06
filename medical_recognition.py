import io
from datetime import datetime, timezone
from functools import lru_cache
from typing import BinaryIO, Iterable, Union

import clip
import torch
from PIL import Image

from inference_model import predict_with_trained_model
from learned_conditions import add_condition as add_learned_condition
from learned_conditions import get_learned_conditions
from storage import JsonStore
from utils import normalize_condition

ImageInput = Union[str, bytes, BinaryIO]

BASE_CONDITIONS = [
    "normal chest xray",
    "pneumonia xray",
    "pulmonary edema xray",
    "tuberculosis chest xray",
    "covid pneumonia xray",
    "pleural effusion xray",
    "cardiomegaly xray",
    "brain tumor mri",
    "brain hemorrhage ct",
    "ischemic stroke mri",
    "bone fracture xray",
    "osteoarthritis knee xray",
]

CONFIDENCE_THRESHOLD = 0.50
HYBRID_MARGIN_THRESHOLD = 0.08
TRAINED_MODEL_CONFIDENCE_THRESHOLD = 0.9
TRAINED_STRICT_CONFIDENCE_OVERRIDE = 0.97
PROTOTYPE_WEIGHT = 0.45
TEXT_WEIGHT = 0.55
PROTOTYPE_OVERRIDE_THRESHOLD = 0.90
PROTOTYPE_MIN_SAMPLES_FOR_OVERRIDE = 1

_PROTOTYPE_STORE = JsonStore("learned_image_prototypes.json", {})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def _load_model():
    return clip.load("ViT-B/32", device=_device())


def _to_image_bytes(image_input: ImageInput) -> bytes:
    if isinstance(image_input, bytes):
        return image_input

    if hasattr(image_input, "read"):
        return image_input.read()

    with open(image_input, "rb") as f:
        return f.read()


def _read_image(image_input: ImageInput) -> Image.Image:
    if isinstance(image_input, bytes):
        return Image.open(io.BytesIO(image_input)).convert("RGB")

    if hasattr(image_input, "read"):
        image_bytes = image_input.read()
        return Image.open(io.BytesIO(image_bytes)).convert("RGB")

    return Image.open(image_input).convert("RGB")


def _l2_normalize(tensor: torch.Tensor) -> torch.Tensor:
    return tensor / tensor.norm(dim=-1, keepdim=True)


def _encode_image_features(image_input: ImageInput) -> torch.Tensor:
    model, preprocess = _load_model()
    image = _read_image(image_input)
    image_tensor = preprocess(image).unsqueeze(0).to(_device())

    with torch.no_grad():
        image_features = model.encode_image(image_tensor)

    return _l2_normalize(image_features)


def _condition_prompts(condition: str) -> list[str]:
    return [
        f"a radiology scan showing {condition}",
        f"a medical image consistent with {condition}",
        f"diagnostic xray or mri finding of {condition}",
    ]


def load_conditions() -> list[str]:
    learned = get_learned_conditions()
    prototypes = _PROTOTYPE_STORE.load()
    prototype_conditions = list(prototypes.keys())

    all_conditions: Iterable[str] = [*BASE_CONDITIONS, *learned, *prototype_conditions]
    return sorted(set(normalize_condition(c) for c in all_conditions if c and c.strip()))


def _text_condition_scores(image_features: torch.Tensor, conditions: list[str]) -> dict[str, float]:
    model, _ = _load_model()

    prompts: list[str] = []
    spans: list[tuple[str, int, int]] = []

    for condition in conditions:
        condition_prompts = _condition_prompts(condition)
        start = len(prompts)
        prompts.extend(condition_prompts)
        end = len(prompts)
        spans.append((condition, start, end))

    text_tokens = clip.tokenize(prompts).to(_device())

    with torch.no_grad():
        text_features = model.encode_text(text_tokens)

    text_features = _l2_normalize(text_features)
    similarities = (image_features @ text_features.T).squeeze(0)

    condition_logits = []
    for _, start, end in spans:
        condition_logits.append(similarities[start:end].max())

    probs = torch.softmax(torch.stack(condition_logits), dim=0).detach().cpu().tolist()
    return {condition: float(prob) for (condition, _, _), prob in zip(spans, probs)}


def _prototype_condition_scores(image_features: torch.Tensor, conditions: list[str]) -> dict[str, float]:
    prototypes = _PROTOTYPE_STORE.load()
    available = []

    for condition in conditions:
        centroid = prototypes.get(condition, {}).get("centroid")
        if centroid:
            available.append((condition, centroid))

    if not available:
        return {condition: 0.0 for condition in conditions}

    cond_names = []
    proto_vectors = []

    for condition, centroid in available:
        cond_names.append(condition)
        proto_vectors.append(centroid)

    proto_tensor = torch.tensor(proto_vectors, dtype=torch.float32, device=_device())
    proto_tensor = _l2_normalize(proto_tensor)

    sims = (image_features @ proto_tensor.T).squeeze(0)
    probs = torch.softmax(sims, dim=0).detach().cpu().tolist()

    scores = {condition: 0.0 for condition in conditions}
    for condition, prob in zip(cond_names, probs):
        scores[condition] = float(prob)

    return scores


def _hybrid_clip_prediction(image_bytes: bytes, top_k: int = 3) -> dict:
    conditions = load_conditions()
    if not conditions:
        return {
            "condition": "Unknown Condition",
            "confidence": 0.0,
            "source": "none",
            "top_matches": [],
            "unaware": True,
        }

    image_features = _encode_image_features(image_bytes)
    text_scores = _text_condition_scores(image_features, conditions)
    prototype_scores = _prototype_condition_scores(image_features, conditions)

    combined = {}
    for condition in conditions:
        combined[condition] = (text_scores.get(condition, 0.0) * TEXT_WEIGHT) + (
            prototype_scores.get(condition, 0.0) * PROTOTYPE_WEIGHT
        )

    ranked = sorted(combined.items(), key=lambda item: item[1], reverse=True)
    best_condition, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = float(best_score - second_score)

    top_matches = []
    for condition, score in ranked[: max(1, top_k)]:
        source = "hybrid"
        if prototype_scores.get(condition, 0.0) == 0.0:
            source = "text"
        top_matches.append(
            {
                "condition": condition,
                "score": round(float(score), 4),
                "text_score": round(float(text_scores.get(condition, 0.0)), 4),
                "prototype_score": round(float(prototype_scores.get(condition, 0.0)), 4),
                "source": source,
            }
        )

    prototype_store = _PROTOTYPE_STORE.load()
    best_prototype_score = float(prototype_scores.get(best_condition, 0.0))
    best_prototype_count = int(prototype_store.get(best_condition, {}).get("count", 0))

    strong_prototype_override = (
        best_prototype_score >= PROTOTYPE_OVERRIDE_THRESHOLD
        and best_prototype_count >= PROTOTYPE_MIN_SAMPLES_FOR_OVERRIDE
    )

    if (best_score < CONFIDENCE_THRESHOLD or margin < HYBRID_MARGIN_THRESHOLD) and not strong_prototype_override:
        return {
            "condition": "Unknown Condition",
            "confidence": round(float(best_score), 2),
            "source": "hybrid",
            "top_matches": top_matches,
            "unaware": True,
            "uncertainty_reason": "low_confidence_or_margin",
            "top_margin": round(margin, 4),
        }

    source = "hybrid"
    if prototype_scores.get(best_condition, 0.0) == 0.0:
        source = "text"
    elif strong_prototype_override and best_score < CONFIDENCE_THRESHOLD:
        source = "prototype_override"

    return {
        "condition": best_condition,
        "confidence": round(float(best_score), 2),
        "source": source,
        "top_matches": top_matches,
        "unaware": False,
        "top_margin": round(margin, 4),
    }


def predict_condition_details(image_input: ImageInput, top_k: int = 3) -> dict:
    image_bytes = _to_image_bytes(image_input)

    trained = predict_with_trained_model(image_bytes, top_k=top_k)
    hybrid = _hybrid_clip_prediction(image_bytes, top_k=top_k)

    if trained and not trained.get("unaware"):
        trained_conf = float(trained.get("confidence", 0.0))
        trained_label = normalize_condition(trained.get("condition", ""))
        hybrid_label = normalize_condition(hybrid.get("condition", ""))

        # Accept trained output only when very confident and aligned with hybrid signal.
        if trained_conf >= TRAINED_STRICT_CONFIDENCE_OVERRIDE:
            return trained

        if (
            trained_conf >= TRAINED_MODEL_CONFIDENCE_THRESHOLD
            and hybrid_label
            and hybrid_label != "unknown condition"
            and hybrid_label == trained_label
        ):
            return trained

    if trained:
        hybrid["trained_model_fallback"] = trained

    return hybrid


def predict_condition(image_input: ImageInput):
    details = predict_condition_details(image_input)
    return details["condition"], details["confidence"]


def _update_condition_prototype(condition: str, new_vectors: list[list[float]]) -> dict:
    store = _PROTOTYPE_STORE.load()
    current = store.get(condition, {})

    old_count = int(current.get("count", 0))
    old_centroid = current.get("centroid")

    new_tensor = torch.tensor(new_vectors, dtype=torch.float32)
    new_mean = _l2_normalize(new_tensor).mean(dim=0)

    if old_centroid:
        old_tensor = torch.tensor(old_centroid, dtype=torch.float32)
        old_tensor = _l2_normalize(old_tensor.unsqueeze(0)).squeeze(0)
        merged = ((old_tensor * old_count) + (new_mean * len(new_vectors))) / (old_count + len(new_vectors))
    else:
        merged = new_mean

    merged = _l2_normalize(merged.unsqueeze(0)).squeeze(0)

    store[condition] = {
        "count": old_count + len(new_vectors),
        "centroid": merged.detach().cpu().tolist(),
        "updated_at": _utc_now_iso(),
    }
    _PROTOTYPE_STORE.save(store)
    return store[condition]


def teach_condition_images(condition: str, image_samples: list[bytes]) -> dict:
    normalized = normalize_condition(condition)
    if not normalized:
        raise ValueError("Condition name is required.")

    if not image_samples:
        raise ValueError("At least one image sample is required.")

    embeddings = []
    for image_bytes in image_samples:
        features = _encode_image_features(image_bytes)
        embeddings.append(features.squeeze(0).detach().cpu().tolist())

    updated = _update_condition_prototype(normalized, embeddings)
    add_learned_condition(normalized)

    return {
        "condition": normalized,
        "samples_added": len(image_samples),
        "total_samples": updated["count"],
        "updated_at": updated["updated_at"],
    }


def get_image_memory_overview() -> list[dict]:
    store = _PROTOTYPE_STORE.load()
    rows = []
    for condition, item in store.items():
        rows.append(
            {
                "condition": condition,
                "samples": int(item.get("count", 0)),
                "updated_at": item.get("updated_at", ""),
            }
        )

    return sorted(rows, key=lambda x: x["samples"], reverse=True)