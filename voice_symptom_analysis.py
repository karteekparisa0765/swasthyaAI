import importlib
import os
import re
import tempfile
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from medical_db import get_medical_info
from storage import JsonStore
from symptom_disease_model import model_available, predict_disease_from_text

try:
    import speech_recognition as sr
except Exception:  # pragma: no cover - graceful runtime fallback
    sr = None


BASE_DIR = Path(__file__).resolve().parent
SYMPTOM_DATASET_PATH = BASE_DIR / "Symptom2Disease.csv"
FEEDBACK_STORE = JsonStore(str(BASE_DIR / "symptom_feedback.json"), {"entries": []})

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "for", "from", "had", "has", "have",
    "he", "her", "hers", "him", "his", "i", "if", "in", "into", "is", "it", "its", "me", "my", "of", "on",
    "or", "our", "ours", "she", "that", "the", "their", "them", "they", "this", "to", "was", "we", "were", "with",
    "you", "your", "yours", "im", "ive", "past", "few", "weeks", "often", "get", "gets", "feel", "feeling",
    "experiencing", "experience", "suffering", "suffer", "having", "symptom", "symptoms",
}

_DATASET_INDEX: dict[str, Any] | None = None

STRICT_BASE_THRESHOLD = 0.6
STRICT_RELATIVE_GAP = 0.12
STRICT_MIN_TERM_OVERLAP = 1
STRICT_MAX_RESULTS = 3


DEFAULT_TREATMENTS = {
    "varicose veins": "Compression stockings, leg elevation, exercise, and vascular consultation.",
    "psoriasis": "Moisturizers, topical steroids, and dermatologist review.",
    "arthritis": "Pain control, physiotherapy, and rheumatology consultation.",
    "migraine": "Hydration, trigger control, and migraine-specific medication via physician.",
    "flu": "Rest, hydration, fever control, and doctor review if worsening.",
}


def _normalize_word(word: str) -> str:
    w = re.sub(r"[^a-z]", "", (word or "").lower())
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
    if len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
    if len(w) > 4 and (w.endswith("shes") or w.endswith("xes") or w.endswith("zes") or w.endswith("sses")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _token_set(text: str) -> set[str]:
    raw = re.findall(r"[a-zA-Z]+", (text or "").lower())
    return {
        _normalize_word(t)
        for t in raw
        if _normalize_word(t) and _normalize_word(t) not in _STOPWORDS and len(_normalize_word(t)) >= 3
    }


def _ensure_sr() -> None:
    global sr
    if sr is None:
        try:
            sr = importlib.import_module("speech_recognition")
        except Exception:
            sr = None


def _contains_term(text: str, term: str) -> bool:
    content = (text or "").lower()
    t = (term or "").lower().strip()
    if not t:
        return False

    if t in content:
        return True

    content_tokens = _token_set(content)
    term_tokens = [_normalize_word(w) for w in re.findall(r"[a-zA-Z]+", t)]
    term_tokens = [w for w in term_tokens if w and w not in _STOPWORDS]
    if not term_tokens:
        return False

    return all(token in content_tokens for token in term_tokens)


def _normalize_condition_name(name: str) -> str:
    return " ".join((name or "").strip().split())


def _text_similarity(a: str, b: str) -> float:
    a_norm = " ".join((a or "").lower().split())
    b_norm = " ".join((b or "").lower().split())
    if not a_norm or not b_norm:
        return 0.0
    return SequenceMatcher(None, a_norm, b_norm).ratio()


def _load_feedback_entries() -> list[dict[str, str]]:
    payload = FEEDBACK_STORE.load()
    entries = payload.get("entries", []) if isinstance(payload, dict) else []
    return [
        {
            "symptom": (e.get("symptom") or "").strip(),
            "disease": _normalize_condition_name(e.get("disease") or ""),
            "treatment": (e.get("treatment") or "").strip(),
            "created_at": (e.get("created_at") or "").strip(),
            "updated_at": (e.get("updated_at") or "").strip(),
        }
        for e in entries
        if (e.get("symptom") or "").strip() and (e.get("disease") or "").strip()
    ]


def list_symptom_feedback() -> list[dict[str, str]]:
    """Return persisted ASEV symptom->disease feedback memory."""
    rows = _load_feedback_entries()
    rows.sort(key=lambda r: ((r.get("updated_at") or ""), r.get("disease", ""), r.get("symptom", "")), reverse=True)
    return rows


def add_symptom_feedback(symptom: str, disease: str, treatment: str = "") -> dict[str, Any]:
    symptom = (symptom or "").strip()
    disease = _normalize_condition_name(disease)
    treatment = (treatment or "").strip()

    if not symptom or not disease:
        return {"saved": False, "error": "Symptom and disease are required."}

    payload = FEEDBACK_STORE.load()
    if not isinstance(payload, dict):
        payload = {"entries": []}

    entries = payload.get("entries", [])
    norm_symptom = symptom.lower()
    norm_disease = disease.lower()

    now = datetime.now(timezone.utc).isoformat()

    for entry in entries:
        if (
            (entry.get("symptom") or "").strip().lower() == norm_symptom
            and (entry.get("disease") or "").strip().lower() == norm_disease
        ):
            if treatment:
                entry["treatment"] = treatment
            if not (entry.get("created_at") or "").strip():
                entry["created_at"] = now
            entry["updated_at"] = now
            payload["entries"] = entries
            FEEDBACK_STORE.save(payload)
            return {"saved": True, "updated": True, "symptom": symptom, "disease": disease}

    entries.append({
        "symptom": symptom,
        "disease": disease,
        "treatment": treatment,
        "created_at": now,
        "updated_at": now,
    })
    payload["entries"] = entries
    FEEDBACK_STORE.save(payload)
    return {"saved": True, "updated": False, "symptom": symptom, "disease": disease}


def _build_dataset_index() -> dict[str, Any]:
    if not SYMPTOM_DATASET_PATH.exists():
        return {"disease_tokens": {}, "disease_texts": {}, "all_diseases": []}

    df = pd.read_csv(SYMPTOM_DATASET_PATH)
    if "label" not in df.columns or "text" not in df.columns:
        return {"disease_tokens": {}, "disease_texts": {}, "all_diseases": []}

    df = df[["label", "text"]].dropna()

    disease_token_counts: dict[str, Counter] = defaultdict(Counter)
    disease_texts: dict[str, list[str]] = defaultdict(list)

    for _, row in df.iterrows():
        disease = _normalize_condition_name(str(row["label"]))
        text = str(row["text"]) if row["text"] is not None else ""
        tokens = _token_set(text)

        for token in tokens:
            disease_token_counts[disease][token] += 1
        disease_texts[disease].append(text.lower())

    token_document_frequency: Counter = Counter()
    for token_map in disease_token_counts.values():
        token_document_frequency.update(set(token_map.keys()))

    return {
        "disease_tokens": {k: dict(v) for k, v in disease_token_counts.items()},
        "disease_texts": dict(disease_texts),
        "all_diseases": sorted(disease_token_counts.keys()),
        "token_df": dict(token_document_frequency),
    }


def _dataset_index() -> dict[str, Any]:
    global _DATASET_INDEX
    if _DATASET_INDEX is None:
        _DATASET_INDEX = _build_dataset_index()
    return _DATASET_INDEX


def _treatment_for_disease(disease: str, feedback_entries: list[dict[str, str]]) -> str:
    norm_disease = disease.strip().lower()

    for entry in feedback_entries:
        if entry["disease"].lower() == norm_disease and entry.get("treatment"):
            return entry["treatment"]

    info = get_medical_info(disease)
    if info and info.get("treatment"):
        return info["treatment"]

    if norm_disease in DEFAULT_TREATMENTS:
        return DEFAULT_TREATMENTS[norm_disease]

    return "Consult a physician for condition-specific treatment and confirmation."


def _match_feedback(query: str, query_tokens: set[str], feedback_entries: list[dict[str, str]]) -> list[dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}

    for entry in feedback_entries:
        symptom = entry["symptom"]
        symptom_tokens = _token_set(symptom)
        overlap = sorted(query_tokens.intersection(symptom_tokens))
        sim_score = _text_similarity(query, symptom)
        phrase_hit = _contains_term(query, symptom) or _contains_term(symptom, query) or sim_score >= 0.72

        if phrase_hit or overlap:
            overlap_ratio = len(overlap) / max(1, len(query_tokens))
            base = 0.82 if phrase_hit else 0.5
            score = min(1.0, base + (0.2 * overlap_ratio) + (0.1 * sim_score))
            disease = entry["disease"]
            existing = results.get(disease)
            item = {
                "condition": disease,
                "match_score": round(score, 4),
                "matched_terms": sorted(set(overlap + ([symptom] if phrase_hit else []))),
                "treatment": entry.get("treatment") or "Consult a physician for treatment guidance.",
                "source": "user_feedback",
            }
            if not existing or item["match_score"] > existing["match_score"]:
                results[disease] = item

    return sorted(results.values(), key=lambda x: x["match_score"], reverse=True)


def _match_disease_name_query(query: str, query_tokens: set[str], feedback_entries: list[dict[str, str]], top_k: int = 5) -> list[dict[str, Any]]:
    if not query:
        return []

    candidates = set(_dataset_index().get("all_diseases", []))
    candidates.update({entry["disease"] for entry in feedback_entries if entry.get("disease")})

    ranked = []
    for disease in candidates:
        disease_name = _normalize_condition_name(disease)
        disease_lower = disease_name.lower()
        disease_tokens = _token_set(disease_lower)

        if not disease_tokens:
            continue

        overlap = sorted(query_tokens.intersection(disease_tokens))
        exact_phrase = query == disease_lower
        phrase_contains = query in disease_lower or disease_lower in query

        if not exact_phrase and not phrase_contains and not overlap:
            continue

        if exact_phrase:
            score = 1.0
        elif phrase_contains:
            score = 0.9
        else:
            coverage = len(overlap) / max(1, len(disease_tokens))
            score = 0.65 + (0.25 * coverage)

        ranked.append(
            {
                "condition": disease_name,
                "match_score": round(min(1.0, score), 4),
                "matched_terms": overlap or sorted(query_tokens),
                "source": "direct_disease_name",
            }
        )

    ranked.sort(key=lambda x: x["match_score"], reverse=True)
    return ranked[: max(1, top_k)]


def _match_dataset(query: str, query_tokens: set[str], top_k: int = 8) -> list[dict[str, Any]]:
    index = _dataset_index()
    disease_tokens = index.get("disease_tokens", {})
    disease_texts = index.get("disease_texts", {})
    token_df = index.get("token_df", {})
    total_diseases = max(1, len(disease_tokens))

    ranked = []

    for disease, token_count_map in disease_tokens.items():
        disease_token_set = set(token_count_map.keys())
        overlap = sorted(query_tokens.intersection(disease_token_set))

        phrase_hit = any(query in text for text in disease_texts.get(disease, [])) if query else False

        if not overlap and not phrase_hit:
            continue

        coverage = len(overlap) / max(1, len(query_tokens))
        freq_weight = 0.0
        if overlap:
            token_strength = sum(token_count_map[t] for t in overlap)
            freq_weight = min(0.15, token_strength / 80.0)

        rarity_mean = 0.0
        if overlap:
            rarity_scores = []
            for token in overlap:
                df_count = max(1, int(token_df.get(token, 1)))
                rarity_scores.append(1.0 - (df_count / total_diseases))
            rarity_mean = sum(rarity_scores) / len(rarity_scores)

        phrase_bonus = 0.15 if phrase_hit and len(query_tokens) >= 2 else 0.0
        score = (coverage * (0.35 + (0.45 * rarity_mean))) + freq_weight + phrase_bonus
        ranked.append(
            {
                "condition": disease,
                "match_score": round(min(1.0, score), 4),
                "matched_terms": overlap,
                "source": "dataset_token_match",
            }
        )

    ranked.sort(key=lambda x: x["match_score"], reverse=True)
    return ranked[: max(1, top_k)]


def _merge_condition_results(*result_lists: list[dict[str, Any]], feedback_entries: list[dict[str, str]]) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}

    for results in result_lists:
        for item in results:
            disease = _normalize_condition_name(item.get("condition", ""))
            if not disease:
                continue

            existing = merged.get(disease)
            incoming_terms = set(item.get("matched_terms", []))

            if existing is None:
                merged[disease] = {
                    "condition": disease,
                    "match_score": float(item.get("match_score", 0.0)),
                    "matched_terms": sorted(incoming_terms),
                    "source": item.get("source", "unknown"),
                }
            else:
                existing["match_score"] = max(existing["match_score"], float(item.get("match_score", 0.0)))
                existing["matched_terms"] = sorted(set(existing.get("matched_terms", [])).union(incoming_terms))
                if existing.get("source") != item.get("source"):
                    existing["source"] = "hybrid"

    out = []
    for disease, item in merged.items():
        item["match_score"] = round(float(item["match_score"]), 4)
        item["treatment"] = _treatment_for_disease(disease, feedback_entries)
        out.append(item)

    out.sort(key=lambda x: x["match_score"], reverse=True)
    return out


def _is_new_symptom(result: dict[str, Any]) -> bool:
    return not bool(result.get("likely_diseases"))


def extract_symptoms(text: str) -> list[str]:
    return sorted(_token_set(text))


def match_conditions(symptoms: list[str]) -> list[dict[str, Any]]:
    query = " ".join(symptoms or [])
    return analyze_voice_symptoms(query).get("likely_diseases", [])


def transcribe_audio(audio_bytes: bytes, suffix: str = ".wav") -> tuple[str, str | None]:
    _ensure_sr()
    if sr is None:
        return "", "SpeechRecognition package is not installed."

    recognizer = sr.Recognizer()
    tmp_path = None

    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp.flush()
            tmp_path = tmp.name

        with sr.AudioFile(tmp_path) as source:
            audio_data = recognizer.record(source)

        text = recognizer.recognize_google(audio_data)
        return text, None
    except sr.UnknownValueError:
        return "", "Speech transcription failed: audio not clear enough to understand."
    except sr.RequestError as exc:
        return "", (
            "Speech transcription failed: online recognition service unavailable. "
            f"Check internet connection. Details: {exc}"
        )
    except Exception as exc:
        return "", f"Speech transcription failed: {exc}"
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def analyze_voice_symptoms(text: str, top_k: int = 8) -> dict[str, Any]:
    query = (text or "").strip().lower()
    query_tokens = _token_set(query)
    feedback_entries = _load_feedback_entries()

    feedback_matches = _match_feedback(query, query_tokens, feedback_entries)
    dataset_matches = _match_dataset(query, query_tokens, top_k=top_k)

    model_matches = []
    if model_available() and query:
        model_raw = predict_disease_from_text(query, top_k=top_k)
        model_matches = [
            {
                "condition": _normalize_condition_name(item.get("condition", "")),
                "match_score": float(item.get("match_score", 0.0)) * 0.45,
                "matched_terms": sorted(query_tokens),
                "source": "symptom_model",
            }
            for item in model_raw
            if item.get("condition")
        ]

    direct_name_matches = _match_disease_name_query(query, query_tokens, feedback_entries, top_k=top_k)

    likely = _merge_condition_results(
        feedback_matches,
        dataset_matches,
        direct_name_matches,
        model_matches,
        feedback_entries=feedback_entries,
    )

    # If there is no dataset/feedback symptom evidence, force feedback flow instead of random model guesses.
    if not dataset_matches and not feedback_matches and not direct_name_matches:
        likely = []
    else:
        feedback_conditions = {
            _normalize_condition_name(item.get("condition", ""))
            for item in feedback_matches
            if item.get("condition")
        }
        top_score = float(likely[0].get("match_score", 0.0)) if likely else 0.0
        strict_cutoff = max(STRICT_BASE_THRESHOLD, top_score - STRICT_RELATIVE_GAP)
        likely = [
            item
            for item in likely
            if (
                _normalize_condition_name(item.get("condition", "")) in feedback_conditions
                or item.get("source") == "direct_disease_name"
                or (
                    float(item.get("match_score", 0.0)) >= strict_cutoff
                    and len(item.get("matched_terms", [])) >= STRICT_MIN_TERM_OVERLAP
                )
            )
        ][: min(max(1, top_k), STRICT_MAX_RESULTS)]

    detected_symptoms = sorted(query_tokens)

    output = {
        "transcript": text,
        "detected_symptoms": detected_symptoms,
        "likely_diseases": likely,
        "possible_conditions": likely,
        "needs_feedback": False,
        "feedback_prompt": "",
        "prediction_confidence": "high" if likely and likely[0]["match_score"] >= 0.7 else "moderate",
        "recommendations": ["Consult a physician for confirmation."],
    }

    if _is_new_symptom(output):
        output["needs_feedback"] = True
        output["feedback_prompt"] = "No disease found for this symptom. Please add feedback with symptom + disease + treatment."
        output["prediction_confidence"] = "low"

    return output

