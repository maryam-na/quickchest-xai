from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np


def normalize_cam(cam: np.ndarray) -> np.ndarray:
    """Normalize a 2D CAM map to [0, 1]."""
    if cam.ndim != 2:
        raise ValueError(f"Expected CAM shape (H, W), got {cam.shape}")
    cam = np.asarray(cam, dtype=np.float32)
    cam_min = float(cam.min())
    cam_max = float(cam.max())
    if cam_max <= cam_min:
        return np.zeros_like(cam, dtype=np.float32)
    return (cam - cam_min) / (cam_max - cam_min)


def cam_to_bboxes(cam: np.ndarray, threshold: float = 0.5, min_area: int = 128) -> list[list[float]]:
    """
    Convert a 2D CAM map to a dominant connected-component box in xyxy format.

    Steps:
    1. normalize CAM to [0, 1]
    2. threshold
    3. discard small regions
    4. keep only the largest connected component
    5. compute a single bbox from that mask
    """
    cam_norm = normalize_cam(cam)
    mask = (cam_norm >= float(threshold)).astype(np.uint8)
    if int(mask.sum()) == 0:
        return []

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    best_label = None
    best_area = -1
    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area < int(min_area):
            continue
        if area > best_area:
            best_area = area
            best_label = label_idx

    if best_label is None:
        return []

    filtered_mask = (labels == best_label).astype(np.uint8)
    ys, xs = np.where(filtered_mask > 0)
    if ys.size == 0 or xs.size == 0:
        return []

    x1 = int(xs.min())
    y1 = int(ys.min())
    x2 = int(xs.max()) + 1
    y2 = int(ys.max()) + 1
    score = float(best_area) / float(cam_norm.shape[0] * cam_norm.shape[1])
    return [[x1, y1, x2, y2, score]]


def scale_boxes(
    boxes: Iterable[Iterable[float]],
    scale_x: float,
    scale_y: float,
) -> list[list[float]]:
    scaled: list[list[float]] = []
    for box in boxes:
        vals = list(box)
        x1, y1, x2, y2 = vals[:4]
        rest = vals[4:]
        scaled.append([
            float(x1) * scale_x,
            float(y1) * scale_y,
            float(x2) * scale_x,
            float(y2) * scale_y,
            *rest,
        ])
    return scaled


def top_salient_box(boxes: list[list[float]]) -> list[float] | None:
    return boxes[0] if boxes else None
