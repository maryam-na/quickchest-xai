from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch

from app.components.viz import draw_boxes, feature_map_grid, overlay_cam, save_preview, to_rgb_uint8
from src.data.clinical_text import tokenize_text
from src.eval.metrics import best_iou_between_sets, token_f1
from src.explain.cam_bbox import cam_to_bboxes, scale_boxes, top_salient_box
from src.explain.gradcam import GradCAM
from src.models.ner_model import DummyNER
from src.nlp.explanation import build_structured_explanation, render_explanation_text
from src.nlp.llm_hook import OptionalLLMHook
from src.privacy.pseudonymize import pseudonymize
from src.utils.io import ensure_dir, save_json, save_npy, timestamp_id


class AnalysisAgent:
    """Agent-style pipeline for image analysis plus optional text modality stage."""

    def __init__(
        self,
        model: torch.nn.Module | None,
        device: torch.device | None,
        artifact_root: Path,
        threshold: float = 0.5,
        enable_llm: bool = False,
        predict_proba_fn: Callable[[torch.Tensor], torch.Tensor | float] | None = None,
        predictor_label: str = "single_checkpoint",
    ) -> None:
        self.model = model
        self.device = device if device is not None else torch.device("cpu")
        self.threshold = threshold
        self.artifact_root = Path(artifact_root)
        self.gradcam = GradCAM(self.model, self.model.get_target_layer()) if self.model is not None else None
        self.llm_hook = OptionalLLMHook() if enable_llm else None
        self.predict_proba_fn = predict_proba_fn
        self.predictor_label = predictor_label

    def analyze(
        self,
        image_original: np.ndarray,
        image_tensor: torch.Tensor,
        patient_id: str,
        gt_boxes_original: list[list[float]] | np.ndarray | None = None,
        cam_threshold: float = 0.5,
        cam_min_area: int = 128,
    ) -> dict[str, Any]:
        if self.model is None or self.gradcam is None:
            raise ValueError("Image analysis requires a model. Initialize AnalysisAgent with a trained model first.")

        run_dir = ensure_dir(self.artifact_root / "runs" / timestamp_id("analysis"))

        if gt_boxes_original is None:
            gt_boxes_list: list[list[float]] = []
        elif isinstance(gt_boxes_original, np.ndarray):
            gt_boxes_list = gt_boxes_original.astype(float).tolist()
        else:
            gt_boxes_list = [list(map(float, b[:4])) for b in gt_boxes_original]

        image_rgb = to_rgb_uint8(image_original)
        h_orig, w_orig = image_rgb.shape[:2]

        trace: list[dict[str, Any]] = []

        # Step 1: predict
        self.model.eval()
        image_batch = image_tensor.unsqueeze(0).to(self.device)
        with torch.no_grad():
            if self.predict_proba_fn is not None:
                prob_out = self.predict_proba_fn(image_batch)
                if isinstance(prob_out, torch.Tensor):
                    prob = float(prob_out.reshape(-1)[0].item())
                else:
                    prob = float(prob_out)
            else:
                logits = self.model(image_batch)
                prob = float(torch.sigmoid(logits)[0].item())
        pred_label = int(prob >= self.threshold)

        predict_payload = {
            "patient_id": patient_id,
            "probability": prob,
            "predicted_label": pred_label,
            "threshold": self.threshold,
            "predictor": self.predictor_label,
        }
        predict_path = save_json(run_dir / "predict.json", predict_payload)
        trace.append({"step": "predict", "status": "ok", "artifact": str(predict_path)})

        # Step 2: explain
        cam_t, _, fmap_t = self.gradcam.generate(image_batch)
        cam_small = cam_t[0].detach().cpu().numpy()
        fmap = fmap_t[0].detach().cpu().numpy()
        cam_boxes_small = cam_to_bboxes(cam_small, threshold=cam_threshold, min_area=cam_min_area)

        scale_x = w_orig / float(cam_small.shape[1])
        scale_y = h_orig / float(cam_small.shape[0])
        cam_boxes_original = scale_boxes(cam_boxes_small, scale_x=scale_x, scale_y=scale_y)

        cam_orig = cv2.resize(cam_small, (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)
        overlay = overlay_cam(image_rgb, cam_orig)
        overlay_pred = draw_boxes(overlay, cam_boxes_original, color=(255, 0, 0), label="CAM")
        overlay_all = draw_boxes(overlay_pred, gt_boxes_list, color=(0, 255, 0), label="GT") if gt_boxes_list else overlay_pred
        fmap_grid = feature_map_grid(fmap, max_maps=16)

        save_npy(run_dir / "cam.npy", cam_orig)
        explain_payload = {
            "cam_threshold": cam_threshold,
            "cam_min_area": cam_min_area,
            "cam_boxes": cam_boxes_original,
            "num_feature_maps": int(fmap.shape[0]),
        }
        explain_path = save_json(run_dir / "explain.json", explain_payload)

        img_original_path = save_preview(run_dir / "original.png", image_rgb)
        img_overlay_path = save_preview(run_dir / "gradcam_overlay.png", overlay)
        img_boxes_path = save_preview(run_dir / "pred_vs_gt_boxes.png", overlay_all)
        img_fmap_path = save_preview(run_dir / "feature_maps.png", fmap_grid)

        trace.append(
            {
                "step": "explain",
                "status": "ok",
                "artifact": str(explain_path),
                "images": [str(img_original_path), str(img_overlay_path), str(img_boxes_path), str(img_fmap_path)],
            }
        )

        # Step 3: verify
        best_iou = best_iou_between_sets(cam_boxes_original, gt_boxes_list) if gt_boxes_list else None
        verify_payload = {
            "ground_truth_available": bool(gt_boxes_list),
            "num_gt_boxes": len(gt_boxes_list),
            "num_cam_boxes": len(cam_boxes_original),
            "best_iou": best_iou,
            "aligned_at_0_1": bool(best_iou is not None and best_iou >= 0.1),
            "aligned_at_0_3": bool(best_iou is not None and best_iou >= 0.3),
        }
        verify_path = save_json(run_dir / "verify.json", verify_payload)
        trace.append({"step": "verify", "status": "ok", "artifact": str(verify_path)})

        # Step 4: summarize
        top_box = top_salient_box(cam_boxes_original)
        structured = build_structured_explanation(
            probability=prob,
            predicted_label=pred_label,
            top_salient_region=top_box,
            verification=verify_payload,
            gt_available=bool(gt_boxes_list),
        )

        explanation_text = render_explanation_text(structured)
        if self.llm_hook is not None:
            llm_text = self.llm_hook.maybe_refine(structured)
            if llm_text:
                explanation_text = f"{explanation_text}\n\nOptional LLM refinement:\n{llm_text}"

        summary_payload = {
            "structured": structured,
            "explanation_text": explanation_text,
        }
        summary_path = save_json(run_dir / "summary.json", summary_payload)
        trace.append({"step": "summarize", "status": "ok", "artifact": str(summary_path)})

        return {
            "run_dir": str(run_dir),
            "patient_id": patient_id,
            "probability": prob,
            "predicted_label": pred_label,
            "threshold": self.threshold,
            "predictor": self.predictor_label,
            "cam": cam_orig,
            "cam_boxes": cam_boxes_original,
            "gt_boxes": gt_boxes_list,
            "best_iou": best_iou,
            "explanation_text": explanation_text,
            "feature_map_grid": fmap_grid,
            "images": {
                "original": str(img_original_path),
                "gradcam_overlay": str(img_overlay_path),
                "pred_vs_gt_boxes": str(img_boxes_path),
                "feature_maps": str(img_fmap_path),
            },
            "trace": trace,
        }

    def analyze_text(self, raw_text: str | None, gold_labels: list[int] | None = None) -> dict[str, Any]:
        """Demonstrates pipeline is modality-agnostic and ready for clinical text pseudonymization."""
        if raw_text is None or not raw_text.strip():
            return {
                "name": "text_phi_analysis",
                "inputs": raw_text or "",
                "tokens": [],
                "labels": [],
                "pseudonymized_tokens": [],
                "pseudonymized_text": "",
                "metrics": {"token_f1": 0.0},
                "warnings": ["No text provided; text_phi_analysis stage skipped."],
            }

        tokens = tokenize_text(raw_text)

        model = DummyNER()
        with torch.no_grad():
            scores = model(tokens)

        predicted_ids = scores.argmax(dim=-1).tolist() if scores.numel() else []
        confidence = scores.max(dim=-1).values.tolist() if scores.numel() else []
        label_map = {0: "O", 1: "NAME", 2: "DATE", 3: "PHONE", 4: "EMAIL"}

        labels: list[str] = []
        for idx in range(len(tokens)):
            label_id = int(predicted_ids[idx]) if idx < len(predicted_ids) else 0
            labels.append(label_map.get(label_id, "O"))

        pseudonymized_tokens = pseudonymize(tokens, labels)

        dummy_tokens: list[dict[str, Any]] = []
        for idx, token in enumerate(tokens):
            dummy_tokens.append(
                {
                    "index": idx,
                    "token": token,
                    "pred_label": labels[idx],
                    "confidence": float(confidence[idx]) if idx < len(confidence) else 0.0,
                    "is_phi": bool(labels[idx] != "O"),
                }
            )

        if gold_labels is None:
            gold_labels = [0] * len(dummy_tokens)

        f1 = float(token_f1(predicted_ids, gold_labels))
        pseudonymized_text = " ".join(pseudonymized_tokens)
        pseudonymized_text = re.sub(r"\s+([,.;:!?])", r"\1", pseudonymized_text)
        pseudonymized_text = re.sub(r"([\(\[])\s+", r"\1", pseudonymized_text)
        pseudonymized_text = re.sub(r"\s+([\)\]])", r"\1", pseudonymized_text)
        pseudonymized_text = re.sub(r"(?<=\w)\s*-\s*(?=\w)", "-", pseudonymized_text)
        return {
            "name": "text_phi_analysis",
            "inputs": raw_text,
            "tokens": tokens,
            "labels": labels,
            "pseudonymized_tokens": pseudonymized_tokens,
            "pseudonymized_text": pseudonymized_text,
            "outputs": dummy_tokens,
            "metrics": {"token_f1": f1},
            "warnings": ["Heuristic placeholder PHI detector used; results are illustrative only."],
        }
