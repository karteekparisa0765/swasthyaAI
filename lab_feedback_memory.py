from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from storage import JsonStore

_STORE = JsonStore("lab_feedback_memory.json", {"entries": []})


def _signature_from_findings(findings: list[dict[str, Any]]) -> list[str]:
    signature: list[str] = []
    for row in findings:
        status = (row.get("status") or "").strip()
        if status not in {"Low", "High"}:
            continue
        parameter = (row.get("parameter") or "").strip().lower()
        if not parameter:
            continue
        signature.append(f"{parameter}:{status.lower()}")
    return sorted(set(signature))


def list_lab_feedback() -> list[dict[str, Any]]:
    payload = _STORE.load()
    entries = payload.get("entries", []) if isinstance(payload, dict) else []
    out = []
    for row in entries:
        sig = row.get("signature", [])
        if not isinstance(sig, list):
            sig = []
        out.append(
            {
                "signature": sorted(set(str(x).strip().lower() for x in sig if str(x).strip())),
                "disease": (row.get("disease") or "").strip(),
                "treatment": (row.get("treatment") or "").strip(),
                "note": (row.get("note") or "").strip(),
                "created_at": (row.get("created_at") or "").strip(),
                "updated_at": (row.get("updated_at") or "").strip(),
            }
        )
    out = [x for x in out if x["signature"] and x["disease"]]
    out.sort(key=lambda r: (r.get("updated_at", ""), r.get("disease", "")), reverse=True)
    return out


def add_lab_feedback(
    findings: list[dict[str, Any]],
    disease: str,
    treatment: str,
    note: str = "",
) -> dict[str, Any]:
    disease = (disease or "").strip()
    treatment = (treatment or "").strip()
    note = (note or "").strip()
    signature = _signature_from_findings(findings)

    if not signature:
        return {"saved": False, "error": "No abnormal parameters found to build lab signature."}
    if not disease:
        return {"saved": False, "error": "Disease is required."}

    now = datetime.now(timezone.utc).isoformat()
    payload = _STORE.load()
    if not isinstance(payload, dict):
        payload = {"entries": []}

    entries = payload.get("entries", [])
    signature_key = "|".join(signature)

    for entry in entries:
        existing_sig = sorted(set(str(x).strip().lower() for x in entry.get("signature", []) if str(x).strip()))
        if "|".join(existing_sig) == signature_key and (entry.get("disease") or "").strip().lower() == disease.lower():
            if treatment:
                entry["treatment"] = treatment
            if note:
                entry["note"] = note
            if not (entry.get("created_at") or "").strip():
                entry["created_at"] = now
            entry["updated_at"] = now
            payload["entries"] = entries
            _STORE.save(payload)
            return {"saved": True, "updated": True, "signature": signature, "disease": disease}

    entries.append(
        {
            "signature": signature,
            "disease": disease,
            "treatment": treatment,
            "note": note,
            "created_at": now,
            "updated_at": now,
        }
    )
    payload["entries"] = entries
    _STORE.save(payload)
    return {"saved": True, "updated": False, "signature": signature, "disease": disease}


def predict_from_lab_feedback(findings: list[dict[str, Any]], top_k: int = 3) -> list[dict[str, Any]]:
    current_sig = _signature_from_findings(findings)
    if not current_sig:
        return []

    current_set = set(current_sig)
    results = []
    for entry in list_lab_feedback():
        stored = set(entry["signature"])
        overlap = sorted(current_set.intersection(stored))
        if not overlap:
            continue

        coverage = len(overlap) / max(1, len(current_set))
        precision = len(overlap) / max(1, len(stored))
        score = 0.6 * coverage + 0.4 * precision

        results.append(
            {
                "disease": entry["disease"],
                "treatment": entry.get("treatment") or "Consult physician.",
                "note": entry.get("note") or "",
                "match_score": round(score, 4),
                "matched_signature": overlap,
                "source": "lab_feedback_memory",
            }
        )

    results.sort(key=lambda r: r["match_score"], reverse=True)
    return results[: max(1, top_k)]
