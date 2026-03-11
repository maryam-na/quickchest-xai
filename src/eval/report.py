from __future__ import annotations

from pathlib import Path
from typing import Any


def generate_markdown_report(
    run_name: str,
    config: dict[str, Any],
    cls_metrics: dict[str, Any],
    loc_metrics: dict[str, Any],
    sample_rows: list[dict[str, Any]] | None = None,
    artifacts: dict[str, Any] | None = None,
) -> str:
    lines: list[str] = []
    lines.append(f"# QuickChest-XAI Evaluation Report: {run_name}")
    lines.append("")

    lines.append("## Configuration")
    lines.append("")
    for k, v in config.items():
        lines.append(f"- **{k}**: {v}")
    lines.append("")

    lines.append("## Classification Metrics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    for k, v in cls_metrics.items():
        if isinstance(v, float):
            lines.append(f"| {k} | {v:.4f} |")
        else:
            lines.append(f"| {k} | {v} |")
    lines.append("")

    lines.append("## Localization Metrics (CAM vs GT)")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    for k, v in loc_metrics.items():
        if isinstance(v, float):
            lines.append(f"| {k} | {v:.4f} |")
        else:
            lines.append(f"| {k} | {v} |")
    lines.append("")

    if artifacts:
        lines.append("## Generated Plots")
        lines.append("")
        for k, v in artifacts.items():
            lines.append(f"- **{k}**: `{v}`")
        lines.append("")

    if sample_rows:
        lines.append("## Sample-Level IoU")
        lines.append("")
        lines.append("| patient_id | probability | best_iou |")
        lines.append("|---|---:|---:|")
        for row in sample_rows:
            lines.append(
                f"| {row.get('patient_id')} | {row.get('probability', float('nan')):.4f} | {row.get('best_iou', float('nan')):.4f} |"
            )
        lines.append("")

    return "\n".join(lines)


def save_markdown_report(markdown_text: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown_text, encoding="utf-8")
    return path
