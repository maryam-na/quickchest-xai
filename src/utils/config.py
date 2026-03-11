from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(slots=True)
class Settings:
    project_root: Path
    rsna_data_dir: Path
    artifacts_dir: Path
    default_checkpoint: Path
    default_ensemble_checkpoints: tuple[Path, ...]
    image_size: int
    threshold: float
    default_tta_flip: bool
    default_cam_threshold: float
    default_cam_min_area: int
    seed: int


def get_settings() -> Settings:
    """Load environment-backed settings with safe local defaults."""
    load_dotenv()

    rsna_data_dir = Path(os.getenv("RSNA_DATA_DIR", str(PROJECT_ROOT / "data"))).expanduser().resolve()
    artifacts_dir = Path(os.getenv("ARTIFACTS_DIR", str(PROJECT_ROOT / "artifacts"))).expanduser().resolve()
    default_checkpoint = Path(
        os.getenv("MODEL_CHECKPOINT", str(artifacts_dir / "models_local_v2" / "best_model.pt"))
    ).expanduser().resolve()
    ensemble_raw = os.getenv(
        "MODEL_ENSEMBLE_CHECKPOINTS",
        str(artifacts_dir / "models_tuned_final" / "best_model.pt"),
    )
    default_ensemble_checkpoints = tuple(
        Path(item.strip()).expanduser().resolve()
        for item in ensemble_raw.split(",")
        if item.strip()
    )

    image_size = int(os.getenv("IMAGE_SIZE", "512"))
    threshold = float(os.getenv("PNEUMONIA_THRESHOLD", "0.6275"))
    default_tta_flip = os.getenv("DEFAULT_TTA_FLIP", "true").strip().lower() in {"1", "true", "yes", "on"}
    default_cam_threshold = float(os.getenv("DEFAULT_CAM_THRESHOLD", "0.35"))
    default_cam_min_area = int(os.getenv("DEFAULT_CAM_MIN_AREA", "64"))
    seed = int(os.getenv("SEED", "42"))

    settings = Settings(
        project_root=PROJECT_ROOT,
        rsna_data_dir=rsna_data_dir,
        artifacts_dir=artifacts_dir,
        default_checkpoint=default_checkpoint,
        default_ensemble_checkpoints=default_ensemble_checkpoints,
        image_size=image_size,
        threshold=threshold,
        default_tta_flip=default_tta_flip,
        default_cam_threshold=default_cam_threshold,
        default_cam_min_area=default_cam_min_area,
        seed=seed,
    )
    ensure_runtime_dirs(settings)
    return settings


def ensure_runtime_dirs(settings: Settings) -> None:
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    (settings.artifacts_dir / "models").mkdir(parents=True, exist_ok=True)
    (settings.artifacts_dir / "reports").mkdir(parents=True, exist_ok=True)
    (settings.artifacts_dir / "runs").mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def get_device(prefer_mps: bool = True) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_mps and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
