import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

MODEL_DIR = Path("models/symptom_disease")
MODEL_PATH = MODEL_DIR / "model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

_MODEL_CACHE: dict[str, Pipeline] = {}


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x)


def train_symptom_classifier(
    csv_path: str,
    model_path: str = str(MODEL_PATH),
    test_size: float = 0.2,
    random_state: int = 42,
    min_df: int = 2,
    max_features: int = 50000,
) -> dict[str, Any]:
    df = pd.read_csv(csv_path)
    if "label" not in df.columns or "text" not in df.columns:
        raise ValueError("CSV must contain 'label' and 'text' columns.")

    df = df[["label", "text"]].dropna()
    if len(df) < 20:
        raise ValueError("Dataset too small for training. Provide at least 20 rows.")

    x = df["text"].astype(str).tolist()
    y = df["label"].astype(str).tolist()

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    min_df=min_df,
                    max_features=max_features,
                ),
            ),
            ("clf", LinearSVC()),
        ]
    )

    pipeline.fit(x_train, y_train)
    y_pred = pipeline.predict(x_test)
    acc = float(accuracy_score(y_test, y_pred))

    report = classification_report(y_test, y_pred, output_dict=True)

    model_out = Path(model_path)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_out)

    metrics = {
        "rows": int(len(df)),
        "train_size": int(len(x_train)),
        "test_size": int(len(x_test)),
        "accuracy": round(acc, 4),
        "classes": sorted(set(y)),
        "classification_report": report,
    }

    metrics_out = model_out.parent / "metrics.json"
    with metrics_out.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    _MODEL_CACHE[str(model_out.resolve())] = pipeline

    return metrics


def load_symptom_model(model_path: str = str(MODEL_PATH)) -> Pipeline | None:
    path = Path(model_path)
    resolved = str(path.resolve())

    if resolved in _MODEL_CACHE:
        return _MODEL_CACHE[resolved]

    if not path.exists():
        return None

    model = joblib.load(path)
    _MODEL_CACHE[resolved] = model
    return model


def model_available(model_path: str = str(MODEL_PATH)) -> bool:
    return Path(model_path).exists()


def predict_disease_from_text(
    text: str,
    top_k: int = 5,
    model_path: str = str(MODEL_PATH),
) -> list[dict[str, Any]]:
    model = load_symptom_model(model_path)
    if model is None:
        return []

    content = (text or "").strip()
    if not content:
        return []

    clf = model.named_steps["clf"]
    labels = list(clf.classes_)

    decision = clf.decision_function(model.named_steps["tfidf"].transform([content]))
    decision = np.array(decision).reshape(-1)
    probs = _softmax(decision)

    pairs = sorted(zip(labels, probs), key=lambda t: t[1], reverse=True)[: max(1, top_k)]
    return [
        {
            "condition": label,
            "match_score": round(float(score), 4),
            "source": "symptom_model",
        }
        for label, score in pairs
    ]