from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import streamlit as st


def resolve_project_path(path_str: str, project_root: Path) -> Path:
    raw = Path(path_str).expanduser()
    if not raw.is_absolute():
        raw = project_root / raw
    return raw.resolve()


def display_project_path(path: Path, project_root: Path) -> str:
    try:
        relative = path.resolve().relative_to(project_root.resolve())
        return "." if str(relative) == "." else str(relative)
    except ValueError:
        return str(path.resolve())


def _unique_paths(paths: Iterable[Path]) -> list[Path]:
    seen: set[Path] = set()
    ordered: list[Path] = []
    for path in paths:
        resolved = path.expanduser().resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        ordered.append(resolved)
    return ordered


def _sort_paths(paths: Iterable[Path]) -> list[Path]:
    def sort_key(path: Path) -> tuple[int, float, str]:
        if path.exists():
            return (0, -path.stat().st_mtime, str(path))
        return (1, float("inf"), str(path))

    return sorted(_unique_paths(paths), key=sort_key)


def _candidate_format(path: Path, project_root: Path) -> str:
    suffix = "" if path.exists() else " (missing)"
    return f"{display_project_path(path, project_root)}{suffix}"


def relative_path_input(
    label: str,
    default_path: Path,
    project_root: Path,
    *,
    key: str,
    sidebar: bool = False,
    container: Any | None = None,
    help: str | None = None,
) -> Path:
    container = container if container is not None else (st.sidebar if sidebar else st)
    default_display = display_project_path(default_path, project_root)
    raw = container.text_input(
        label,
        value=default_display,
        key=key,
        help=(help or "") + " Relative paths are resolved from the repository root.",
    )
    return resolve_project_path(raw, project_root)


def selectable_path_widget(
    label: str,
    default_path: Path,
    project_root: Path,
    candidates: Iterable[Path],
    *,
    key: str,
    sidebar: bool = False,
    container: Any | None = None,
    help: str | None = None,
    custom_label: str = "Custom path override (optional)",
) -> Path:
    container = container if container is not None else (st.sidebar if sidebar else st)
    options = _sort_paths([default_path, *candidates])
    option_ids = list(range(len(options)))
    default_resolved = default_path.expanduser().resolve()
    default_index = next((idx for idx, path in enumerate(options) if path == default_resolved), 0)

    selected_idx = container.selectbox(
        label,
        options=option_ids,
        index=default_index,
        format_func=lambda idx: _candidate_format(options[idx], project_root),
        key=f"{key}_select",
        help=help or "Select a discovered path from this repository, or override it below.",
    )

    selected_path = options[selected_idx]
    with container.expander("Custom Path", expanded=False):
        custom_raw = st.text_input(
            custom_label,
            value="",
            placeholder=display_project_path(selected_path, project_root),
            key=f"{key}_custom",
            help="Optional relative or absolute override.",
        ).strip()

    if custom_raw:
        return resolve_project_path(custom_raw, project_root)
    return selected_path


def multi_checkpoint_widget(
    label: str,
    default_paths: Iterable[Path],
    project_root: Path,
    artifacts_dir: Path,
    *,
    key: str,
    sidebar: bool = False,
    container: Any | None = None,
    exclude_paths: Iterable[Path] = (),
) -> list[Path]:
    container = container if container is not None else (st.sidebar if sidebar else st)
    excluded = {path.expanduser().resolve() for path in exclude_paths}
    discovered = [
        path
        for path in _sort_paths(artifacts_dir.rglob("*.pt"))
        if path.expanduser().resolve() not in excluded
    ]
    options = _sort_paths([*default_paths, *discovered])
    default_selection = {path.expanduser().resolve() for path in default_paths}
    default_indices = [idx for idx, path in enumerate(options) if path.expanduser().resolve() in default_selection]

    selected_indices = container.multiselect(
        label,
        options=list(range(len(options))),
        default=default_indices,
        format_func=lambda idx: _candidate_format(options[idx], project_root),
        key=f"{key}_multi",
        help="Select additional checkpoints for ensemble averaging.",
    )

    with container.expander("Custom Extra Checkpoints", expanded=False):
        custom_raw = st.text_area(
            "Optional manual checkpoint list",
            value="",
            key=f"{key}_custom_text",
            help="One relative or absolute path per line, or comma-separated.",
        ).strip()

    chosen = [options[idx] for idx in selected_indices]
    if custom_raw:
        for part in custom_raw.replace(",", "\n").splitlines():
            value = part.strip()
            if value:
                chosen.append(resolve_project_path(value, project_root))

    ordered = _sort_paths(chosen)
    return [path for path in ordered if path.expanduser().resolve() not in excluded]


def discover_dataset_roots(project_root: Path, default_path: Path) -> list[Path]:
    candidates = [default_path, project_root / "data", project_root / "data" / "rsna"]
    data_root = project_root / "data"
    if data_root.exists():
        for child in sorted(data_root.iterdir()):
            if child.is_dir():
                candidates.append(child)
    return _sort_paths(candidates)


def discover_checkpoint_paths(artifacts_dir: Path, default_path: Path | None = None) -> list[Path]:
    candidates: list[Path] = list(artifacts_dir.rglob("*.pt")) if artifacts_dir.exists() else []
    if default_path is not None:
        candidates.append(default_path)
    return _sort_paths(candidates)


def discover_train_history_paths(artifacts_dir: Path) -> list[Path]:
    if not artifacts_dir.exists():
        return []
    return _sort_paths(artifacts_dir.rglob("train_history.json"))


def discover_tuning_run_dirs(artifacts_dir: Path) -> list[Path]:
    if not artifacts_dir.exists():
        return []
    run_dirs = [path.parent for path in artifacts_dir.rglob("leaderboard.csv")]
    return _sort_paths(run_dirs)


def dataset_path_widget(default_path: Path, project_root: Path, *, key: str = "rsna_data_dir") -> Path:
    return selectable_path_widget(
        "RSNA data directory",
        default_path=default_path,
        project_root=project_root,
        candidates=discover_dataset_roots(project_root, default_path),
        key=key,
        sidebar=True,
        help="Pick the RSNA dataset root containing stage_2_train_images and stage_2_train_labels.csv.",
    )


def checkpoint_widget(
    default_path: Path,
    project_root: Path,
    artifacts_dir: Path,
    *,
    key: str = "model_checkpoint",
    sidebar: bool = True,
    label: str = "Model checkpoint",
) -> Path:
    return selectable_path_widget(
        label,
        default_path=default_path,
        project_root=project_root,
        candidates=discover_checkpoint_paths(artifacts_dir, default_path),
        key=key,
        sidebar=sidebar,
        help="Choose the primary checkpoint. Relative paths resolve from the repository root.",
    )


def render_prediction_header(probability: float, threshold: float = 0.5) -> None:
    pred = "Pneumonia" if probability >= threshold else "No Pneumonia"
    st.subheader(f"Prediction: {pred}")
    col1, col2 = st.columns(2)
    col1.metric("Pneumonia Probability", f"{probability:.3f}")
    col2.metric("Decision Threshold", f"{threshold:.2f}")


def render_metrics_table(title: str, metrics: dict[str, Any]) -> None:
    st.markdown(f"### {title}")
    st.dataframe({"metric": list(metrics.keys()), "value": list(metrics.values())}, use_container_width=True)


def render_trace(trace: list[dict[str, Any]]) -> None:
    st.markdown("### Agent Trace (predict -> explain -> verify -> summarize)")
    for step in trace:
        with st.expander(f"{step['step']} ({step['status']})"):
            for k, v in step.items():
                st.write(f"**{k}**: {v}")
