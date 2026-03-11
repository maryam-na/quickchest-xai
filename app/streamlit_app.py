from __future__ import annotations

import base64
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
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

from app.components.ui import display_project_path
from src.utils.config import get_settings


st.set_page_config(page_title="QuickChest-XAI", layout="wide")
settings = get_settings()
hero_image_path = ROOT / "app" / "assets" / "home_hero.jpg"


def image_data_uri(path: Path) -> str:
    suffix = path.suffix.lower().lstrip(".") or "jpeg"
    mime = "jpeg" if suffix == "jpg" else suffix
    return f"data:image/{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"

hero_image_html = ""
if hero_image_path.exists():
    hero_image_html = (
        '<div class="qcxai-hero-media">'
        f'<img src="{image_data_uri(hero_image_path)}" alt="Stylized lungs illustration" />'
        "</div>"
    )

active_ensemble = ", ".join(display_project_path(path, settings.project_root) for path in settings.default_ensemble_checkpoints)
hero_html = f"""
<style>
.qcxai-hero {{
    display: grid;
    grid-template-columns: minmax(0, 1.2fr) minmax(260px, 0.8fr);
    gap: 1.5rem;
    align-items: stretch;
    padding: 1.75rem;
    border-radius: 28px;
    background:
        radial-gradient(circle at top left, rgba(67, 198, 255, 0.16), transparent 42%),
        linear-gradient(140deg, #f6fbff 0%, #eef7ff 52%, #ffffff 100%);
    border: 1px solid rgba(14, 95, 157, 0.12);
    box-shadow: 0 18px 40px rgba(15, 33, 52, 0.08);
    margin-bottom: 1.25rem;
}}
.qcxai-hero-copy {{
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: 1rem;
}}
.qcxai-kicker {{
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #0b6a9a;
}}
.qcxai-title {{
    margin: 0;
    font-size: clamp(2.2rem, 4vw, 3.4rem);
    line-height: 0.95;
    color: #0f2538;
}}
.qcxai-subtitle {{
    margin: 0;
    max-width: 42rem;
    font-size: 1.02rem;
    line-height: 1.6;
    color: #33556d;
}}
.qcxai-chip-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.55rem;
}}
.qcxai-chip {{
    padding: 0.45rem 0.8rem;
    border-radius: 999px;
    background: rgba(9, 89, 138, 0.08);
    border: 1px solid rgba(9, 89, 138, 0.12);
    color: #12496b;
    font-size: 0.88rem;
    font-weight: 600;
}}
.qcxai-hero-media {{
    position: relative;
    min-height: 320px;
    border-radius: 24px;
    overflow: hidden;
    background: linear-gradient(180deg, #05162a 0%, #02101d 100%);
    box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.06);
}}
.qcxai-hero-media::after {{
    content: "";
    position: absolute;
    inset: 0;
    background: linear-gradient(180deg, rgba(3, 18, 33, 0.12) 0%, rgba(3, 18, 33, 0.34) 100%);
}}
.qcxai-hero-media img {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: cover;
    filter: saturate(1.02) contrast(1.05);
}}
.qcxai-section-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 1rem;
    margin: 1rem 0 1.25rem;
}}
.qcxai-card {{
    padding: 1rem 1.05rem;
    border-radius: 20px;
    background: linear-gradient(180deg, rgba(255,255,255,0.98) 0%, rgba(246,250,255,0.96) 100%);
    border: 1px solid rgba(15, 52, 74, 0.08);
    box-shadow: 0 12px 28px rgba(15, 33, 52, 0.05);
}}
.qcxai-card h3 {{
    margin: 0 0 0.35rem 0;
    font-size: 1rem;
    color: #0f2538;
}}
.qcxai-card p {{
    margin: 0;
    color: #4a6579;
    line-height: 1.55;
}}
.qcxai-runtime {{
    padding: 1rem 1.05rem;
    border-radius: 20px;
    background: #0c1f30;
    color: #d7ecfb;
    border: 1px solid rgba(16, 152, 223, 0.16);
}}
.qcxai-runtime strong {{
    color: #ffffff;
}}
@media (max-width: 900px) {{
    .qcxai-hero {{
        grid-template-columns: 1fr;
    }}
    .qcxai-hero-media {{
        min-height: 260px;
    }}
    .qcxai-section-grid {{
        grid-template-columns: 1fr;
    }}
}}
</style>
<section class="qcxai-hero">
  <div class="qcxai-hero-copy">
    <div class="qcxai-kicker">Clinical AI Workbench</div>
    <h1 class="qcxai-title">QuickChest-XAI</h1>
    <p class="qcxai-subtitle">
      Explainable chest X-ray interpretation with transparent evaluation, CAM-based localization,
      and a lightweight privacy-aware clinical text scaffold in one Streamlit workspace.
    </p>
    <div class="qcxai-chip-row">
      <span class="qcxai-chip">RSNA DICOM pipeline</span>
      <span class="qcxai-chip">ResNet50 ensemble</span>
      <span class="qcxai-chip">Grad-CAM analysis</span>
      <span class="qcxai-chip">Evaluation + reports</span>
    </div>
  </div>
  {hero_image_html}
</section>
<section class="qcxai-section-grid">
  <div class="qcxai-card">
    <h3>Upload and Analyze</h3>
    <p>Run the agent-style pipeline: predict, explain, verify, and summarize on uploaded DICOM files or RSNA samples.</p>
  </div>
  <div class="qcxai-card">
    <h3>Dataset Explorer</h3>
    <p>Inspect RSNA labels, class balance, bounding boxes, and representative images directly from the local dataset root.</p>
  </div>
  <div class="qcxai-card">
    <h3>Model Training</h3>
    <p>Launch local training or hyperparameter search with reproducible configs, progress tracking, and saved artifacts.</p>
  </div>
  <div class="qcxai-card">
    <h3>Evaluation Report</h3>
    <p>Generate classification, calibration, threshold-tradeoff, and localization reports with presentation-ready plots.</p>
  </div>
</section>
<section class="qcxai-runtime">
  <div><strong>RSNA data</strong>: {display_project_path(settings.rsna_data_dir, settings.project_root)}</div>
  <div><strong>Artifacts</strong>: {display_project_path(settings.artifacts_dir, settings.project_root)}</div>
  <div><strong>Active checkpoint</strong>: {display_project_path(settings.default_checkpoint, settings.project_root)}</div>
  <div><strong>Active ensemble</strong>: {active_ensemble or 'none'}</div>
  <div><strong>Default inference</strong>: flip TTA {'on' if settings.default_tta_flip else 'off'} | threshold {settings.threshold:.4f}</div>
</section>
"""

st.markdown(hero_html, unsafe_allow_html=True)
