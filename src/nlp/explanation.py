from __future__ import annotations

from typing import Any


def _confidence_bucket(probability: float) -> str:
    margin = abs(probability - 0.5)
    if margin >= 0.35:
        return "high"
    if margin >= 0.2:
        return "moderate"
    return "low"


def build_structured_explanation(
    probability: float,
    predicted_label: int,
    top_salient_region: list[float] | None,
    verification: dict[str, Any],
    gt_available: bool,
) -> dict[str, Any]:
    """Create deterministic, evidence-grounded explanation payload."""
    confidence = _confidence_bucket(probability)
    classification_text = "pneumonia likely" if predicted_label == 1 else "pneumonia unlikely"

    if top_salient_region is None:
        salient_text = "No salient CAM region crossed the threshold."
        top_region_payload = None
    else:
        x1, y1, x2, y2 = [round(float(v), 1) for v in top_salient_region[:4]]
        salient_text = f"Top salient region (x1,y1,x2,y2): ({x1}, {y1}, {x2}, {y2})."
        top_region_payload = {"x1": x1, "y1": y1, "x2": x2, "y2": y2}

    if gt_available:
        best_iou = verification.get("best_iou")
        if best_iou is None:
            alignment_text = "Ground-truth boxes were provided, but IoU could not be computed."
        else:
            alignment_text = f"Best overlap with ground truth: IoU={best_iou:.3f}."
    else:
        alignment_text = "No ground-truth bounding box is available for this image."

    summary = (
        f"Model prediction: {classification_text} (probability={probability:.3f}, confidence={confidence}). "
        f"{salient_text} {alignment_text}"
    )

    evidence = [
        {"name": "predicted_probability", "value": round(float(probability), 4)},
        {"name": "predicted_label", "value": int(predicted_label)},
        {"name": "top_salient_region", "value": top_region_payload},
        {"name": "ground_truth_available", "value": bool(gt_available)},
        {"name": "verification", "value": verification},
    ]

    return {
        "summary": summary,
        "classification": classification_text,
        "confidence": confidence,
        "salient_region_text": salient_text,
        "alignment_text": alignment_text,
        "evidence": evidence,
    }


def render_explanation_text(structured: dict[str, Any]) -> str:
    lines = [structured["summary"], "", "Evidence:"]
    for item in structured.get("evidence", []):
        lines.append(f"- {item['name']}: {item['value']}")
    return "\n".join(lines)
