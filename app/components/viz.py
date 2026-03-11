from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def to_rgb_uint8(image: np.ndarray) -> np.ndarray:
    """Normalize grayscale or RGB image to RGB uint8."""
    if image.ndim == 2:
        img = image.astype(np.float32)
        img -= img.min()
        max_val = img.max()
        if max_val > 0:
            img /= max_val
        img = (img * 255.0).clip(0, 255).astype(np.uint8)
        return np.repeat(img[..., None], 3, axis=2)

    if image.ndim == 3 and image.shape[2] == 3:
        img = image.astype(np.float32)
        if img.max() <= 1.0:
            img *= 255.0
        return img.clip(0, 255).astype(np.uint8)

    raise ValueError(f"Unsupported image shape: {image.shape}")


def overlay_cam(image: np.ndarray, cam: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    """Overlay Grad-CAM heatmap onto image."""
    base = to_rgb_uint8(image)
    cam_resized = cv2.resize(cam.astype(np.float32), (base.shape[1], base.shape[0]), interpolation=cv2.INTER_LINEAR)
    cam_resized = np.clip(cam_resized, 0.0, 1.0)
    heatmap = cv2.applyColorMap((cam_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(base, 1.0 - alpha, heatmap, alpha, 0)
    return blended


def draw_boxes(
    image: np.ndarray,
    boxes: list[list[float]] | np.ndarray,
    color: tuple[int, int, int] = (0, 255, 0),
    label: str | None = None,
    thickness: int = 2,
) -> np.ndarray:
    canvas = to_rgb_uint8(image).copy()
    if isinstance(boxes, np.ndarray):
        iterable = boxes.tolist()
    else:
        iterable = boxes

    for i, box in enumerate(iterable):
        x1, y1, x2, y2 = [int(round(v)) for v in box[:4]]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        if label:
            txt = label if len(iterable) == 1 else f"{label}_{i+1}"
            cv2.putText(canvas, txt, (x1, max(y1 - 6, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return canvas


def feature_map_grid(feature_maps: np.ndarray, max_maps: int = 16) -> np.ndarray:
    """Render a grid preview of last-conv feature maps as RGB image."""
    if feature_maps.ndim != 3:
        raise ValueError(f"Expected feature_maps shape (C,H,W), got {feature_maps.shape}")

    c = feature_maps.shape[0]
    n = min(c, max_maps)
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
    axes = np.array(axes).reshape(rows, cols)

    for idx in range(rows * cols):
        ax = axes[idx // cols, idx % cols]
        ax.axis("off")
        if idx >= n:
            continue
        fmap = feature_maps[idx]
        fmap = fmap - fmap.min()
        if fmap.max() > 0:
            fmap = fmap / fmap.max()
        ax.imshow(fmap, cmap="magma")
        ax.set_title(f"ch{idx}", fontsize=8)

    fig.tight_layout(pad=0.5)
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    if hasattr(fig.canvas, "buffer_rgba"):
        rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
        img = rgba[:, :, :3].copy()
    else:
        buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        img = buf.reshape(h, w, 3)
    plt.close(fig)
    return img


def save_preview(path: Path, image: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(to_rgb_uint8(image), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)
    return path
