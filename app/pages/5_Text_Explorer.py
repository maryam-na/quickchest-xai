from __future__ import annotations

import html
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
ROOT_STR = str(ROOT)
if ROOT_STR in sys.path:
    sys.path.remove(ROOT_STR)
sys.path.insert(0, ROOT_STR)

existing_src = sys.modules.get("src")
if existing_src is not None:
    src_origins: list[str] = []
    src_file = getattr(existing_src, "__file__", None)
    if src_file:
        src_origins.append(src_file)
    src_path = getattr(existing_src, "__path__", None)
    if src_path is not None:
        src_origins.extend([str(p) for p in src_path])

    in_project = any(str(Path(p).resolve()).startswith(ROOT_STR) for p in src_origins if p)
    if not in_project:
        for mod_name in list(sys.modules.keys()):
            if mod_name == "src" or mod_name.startswith("src."):
                del sys.modules[mod_name]

from app.components.agent import AnalysisAgent
from src.utils.config import get_settings


def load_markdown_samples(path: Path) -> list[tuple[str, str]]:
    if not path.exists():
        return []

    text = path.read_text(encoding="utf-8")
    parts = text.split("### ")
    samples: list[tuple[str, str]] = []
    for part in parts[1:]:
        lines = part.strip().splitlines()
        if not lines:
            continue
        title = lines[0].strip()
        body = "\n".join(line.rstrip() for line in lines[1:]).strip()
        if body:
            samples.append((title, body))
    return samples


def render_token_badges(token_outputs: list[dict]) -> None:
    if not token_outputs:
        st.info("No tokens to display.")
        return

    badges: list[str] = []
    for item in token_outputs:
        token = html.escape(str(item.get("token", "")))
        label = html.escape(str(item.get("pred_label", "O")))
        conf = float(item.get("confidence", 0.0))
        is_phi = bool(item.get("is_phi", False))
        bg = "#ffd6d6" if is_phi else "#f2f2f2"
        border = "#d9534f" if is_phi else "#cccccc"
        badges.append(
            f'<span style="display:inline-block;margin:4px 6px 4px 0;padding:6px 8px;border:1px solid {border};'
            f'border-radius:8px;background:{bg};font-size:0.9rem;">{token} '
            f'<small style="opacity:0.7">({label}, {conf:.2f})</small></span>'
        )

    st.markdown(f"<div>{''.join(badges)}</div>", unsafe_allow_html=True)


def render_phi_lines(tokens: list[str], labels: list[str]) -> None:
    phi_rows = [(token, label) for token, label in zip(tokens, labels) if label != "O"]
    if not phi_rows:
        st.info("No PHI-tagged tokens in this dummy run.")
        return

    lines = [f"{token} -> {label}" for token, label in phi_rows]
    st.code("\n".join(lines), language="text")


st.set_page_config(page_title="Text Explorer", layout="wide")
st.title("Text Explorer")
st.caption(
    "Minimal scaffold for clinical text pseudonymization research: deterministic preprocessing, "
    "heuristic token-level PHI tagging, and structured agent artifacts."
)

sample_file = ROOT / "data" / "clinical_text_phi_test_samples.md"
sample_options = load_markdown_samples(sample_file)

default_text = (
    "Patient presented with productive cough and fever for three days. "
    "Call back number 555-123-4567. Follow-up recommended in one week."
)
if "text_input" not in st.session_state:
    st.session_state["text_input"] = default_text

if sample_options:
    labels = ["Custom / current text"] + [title for title, _ in sample_options]
    selected_sample = st.selectbox("Load a realistic synthetic sample", options=labels, index=0)
    if selected_sample != "Custom / current text":
        sample_map = {title: body for title, body in sample_options}
        if st.button("Load Sample", use_container_width=False):
            st.session_state["text_input"] = sample_map[selected_sample]
            st.rerun()

raw_text = st.text_area("Clinical text", key="text_input", height=220)

if st.button("Run Text Analysis", type="primary"):
    settings = get_settings()
    agent = AnalysisAgent(
        model=None,
        device=None,
        artifact_root=settings.artifacts_dir,
        threshold=0.5,
        enable_llm=False,
    )
    st.session_state["text_artifact"] = agent.analyze_text(raw_text=raw_text)

artifact = st.session_state.get("text_artifact")
if artifact:
    outputs = artifact.get("outputs", [])
    tokens = artifact.get("tokens", [])
    labels = artifact.get("labels", [])
    pseudonymized_text = artifact.get("pseudonymized_text", "")

    st.markdown("### Original Text")
    st.code(str(artifact.get("inputs", "")), language="text")

    st.markdown("### PHI Detection")
    render_token_badges(outputs)
    render_phi_lines(tokens, labels)

    if outputs:
        st.markdown("### Token Table")
        token_df = pd.DataFrame(outputs)
        st.dataframe(token_df, use_container_width=True)

    st.markdown("### Pseudonymized Text")
    st.code(pseudonymized_text, language="text")

    metrics = artifact.get("metrics", {})
    show_metrics = any(
        not (
            isinstance(value, (int, float))
            and abs(float(value)) < 1e-12
        )
        for value in metrics.values()
    )
    if show_metrics and metrics:
        st.markdown("### Metrics")
        st.table(pd.DataFrame([metrics]))

    with st.expander("Artifact Panel", expanded=False):
        st.json(artifact)
