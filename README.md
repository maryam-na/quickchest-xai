# QuickChest-XAI

QuickChest-XAI is a production-quality Python 3.11 repository for explainable chest X-ray interpretation with an interactive Streamlit UI.

It implements **Option A (Classification + CAM Localization)** on the Kaggle RSNA Pneumonia Detection Challenge dataset:
- binary pneumonia abnormality detection
- visual explainability with Grad-CAM + last-conv feature maps
- evidence-grounded NLP explanation (offline deterministic templates)
- optional LLM refinement hook (disabled by default)
- transparent outputs with predicted CAM boxes vs RSNA ground-truth boxes + IoU
- agent-style analysis pipeline: `predict -> explain -> verify -> summarize`
- modular text scaffold for token-level PHI detection and pseudonymization research (`analyze_text`)

Dataset source: [RSNA Pneumonia Detection Challenge](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/data)

## Repository Structure

```text
quickchest-xai/
  app/
    streamlit_app.py
    pages/
      1_Upload_and_Analyze.py
      2_Dataset_Explorer.py
      3_Model_Training.py
      4_Evaluation_Report.py
      5_Text_Explorer.py
    components/
      viz.py
      ui.py
      agent.py
  src/
    data/
      clinical_text.py
      rsna_dataset.py
      transforms.py
    models/
      backbone.py
      classifier.py
      ner_model.py
    explain/
      gradcam.py
      cam_bbox.py
    nlp/
      explanation.py
      llm_hook.py
    eval/
      metrics.py
      plotting.py
      report.py
    tuning/
      search.py
    utils/
      config.py
      io.py
      logging.py
  scripts/
    train.py
    tune.py
    evaluate.py
    export_model.py
  io_train.sh
  io_fetch.sh
  lambda_train.sh
  artifacts/
  README.md
  requirements.txt
  .env.example
  .gitignore
```

## 1) Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

Set `RSNA_DATA_DIR` in `.env` to your Kaggle-downloaded dataset root containing:
- `stage_2_train_images/`
- `stage_2_test_images/`
- `stage_2_train_labels.csv`

## 2) Train

```bash
python scripts/train.py \
  --data-dir "$RSNA_DATA_DIR" \
  --output-dir artifacts/models \
  --epochs 5 \
  --batch-size 32 \
  --optimizer adamw \
  --weight-decay 1e-4 \
  --image-size 512 \
  --backbone resnet50 \
  --pretrained \
  --train-augment-policy basic \
  --early-stopping-patience 3
```

Outputs:
- `artifacts/models/best_model.pt`
- `artifacts/models/train_history.json`
- `artifacts/models/training_curves.png`

Quick anti-overfitting recipe (small-data friendly):

```bash
python scripts/train.py \
  --data-dir "$RSNA_DATA_DIR" \
  --output-dir artifacts/models_regularized \
  --epochs 12 \
  --batch-size 32 \
  --lr 1e-4 \
  --weight-decay 1e-3 \
  --pretrained \
  --head-only \
  --train-augment-policy moderate \
  --early-stopping-patience 2
```

Notes:
- `train.py` now restores best validation-AUC weights with early stopping.
- It also computes and stores an F1-optimized threshold in `best_model.pt` (`threshold`, `optimal_threshold`).
- The single-run train/validation split is stratified by pneumonia label for more stable small-data evaluation.

## 2b) Random Search + CV

```bash
python scripts/tune.py \
  --data-dir "$RSNA_DATA_DIR" \
  --output-dir artifacts/tuning \
  --max-trials 8 \
  --lr-values "1e-5,3e-5,1e-4,3e-4" \
  --batch-sizes "16,32" \
  --weight-decays "0,1e-5,1e-4" \
  --tuning-folds 3 \
  --final-folds 5 \
  --max-epochs 12 \
  --early-stopping-patience 3 \
  --tuning-head-only \
  --final-head-only
```

Outputs (timestamped folder under `artifacts/tuning/`):
- `search_config.json`
- `leaderboard.csv`
- `leaderboard_auc.png`
- `tuning_results.json`
- `final_cv_summary.json`
- `plots/final_loss_auc_curves.png`
- `plots/final_mean_roc_curve.png`
- `plots/final_mean_pr_curve.png`
- `plots/final_confusion_matrix.png`
- per-trial subfolders with fold checkpoints and fold histories

Protocol details:
- **Tuning stage**: random-search over `(lr, batch_size, weight_decay)` with **3-fold stratified CV**, **early stopping** (`patience=3`), and **frozen backbone** (classification head only).
- **Final stage**: best hyperparameters retrained with **5-fold CV**; reports **mean ± std** for Accuracy/AUC/F1 and computes an **optimal decision threshold** that maximizes F1 on out-of-fold predictions.

### One-Command io.net Training (from local machine)

```bash
cd /Users/<YOUR_USERNAME>/Projects/quickchest-xai
IONET_HOST=<your_ionet_instance_ip> \
KEY_PATH=/Users/<YOUR_USERNAME>/.ssh/Io \
./io_train.sh
```

Optional overrides:

```bash
IONET_HOST=<your_ionet_instance_ip> \
REMOTE_USER=ionet \
SSH_PORT=22 \
REMOTE_DATA_DIR=/home/ionet/data/rsna \
REMOTE_REPO=/home/ionet/quickchest-xai \
BATCH_SIZE=64 \
EPOCHS=15 \
./io_train.sh
```

Fetch results back to local machine:

```bash
IONET_HOST=<your_ionet_instance_ip> \
KEY_PATH=/Users/<YOUR_USERNAME>/.ssh/Io \
./io_fetch.sh
```

Notes:
- `io_train.sh` bootstraps Python on remote if needed, installs requirements, then launches training with `nohup`.
- `io_fetch.sh` syncs `artifacts/models_tuned_final/` and `artifacts/logs/` (and optionally `artifacts/tuning/`).
- `lambda_train.sh` is kept as a legacy helper; prefer `io_train.sh` for current io.net workflow.

### H200-Optimized Training Example

```bash
python scripts/train.py \
  --data-dir "$RSNA_DATA_DIR" \
  --output-dir artifacts/models \
  --epochs 5 \
  --batch-size 96 \
  --image-size 512 \
  --backbone resnet50 \
  --device cuda \
  --amp auto \
  --num-workers 16 \
  --prefetch-factor 4 \
  --persistent-workers \
  --channels-last \
  --torch-compile \
  --compile-mode max-autotune \
  --tf32 \
  --no-deterministic
```

## 3) Evaluate

```bash
python scripts/evaluate.py \
  --data-dir "$RSNA_DATA_DIR" \
  --checkpoint artifacts/models/best_model.pt \
  --output-dir artifacts/reports \
  --cam-method gradcam \
  --cam-threshold 0.5 \
  --cam-min-area 128
```

Optional robustness flags:

```bash
python scripts/evaluate.py \
  --data-dir "$RSNA_DATA_DIR" \
  --checkpoint artifacts/models/best_model.pt \
  --ensemble-checkpoints "artifacts/models_fold2/best_model.pt,artifacts/models_fold3/best_model.pt" \
  --tta-flip \
  --output-dir artifacts/reports
```

Outputs (timestamped folder under `artifacts/reports/`):
- `metrics.json`
- `report.md`
- `roc_curve.png`
- `confusion_matrix.png`
- `precision_recall_curve.png`
- `calibration_curve.png`
- `threshold_tradeoffs.png`
- `threshold_tradeoffs.csv`
- `calibration_metrics.json`
- `cam_config_ranking.json`
- `best_localization_config.json`

`scripts/evaluate.py` now also performs:
- CAM localization grid search across `GradCAM`, `GradCAMPlusPlus`, and `HiResCAM`
- calibration analysis with ECE / MCE / Brier score
- decision-threshold tradeoff analysis across a configurable threshold grid

## 4) Export TorchScript

```bash
python scripts/export_model.py \
  --checkpoint artifacts/models/best_model.pt \
  --output artifacts/models/model.ts
```

## 5) Run Streamlit App

```bash
python -m streamlit run app/streamlit_app.py
```

### Environment Troubleshooting (Fresh Machine)

If you see errors like `No module named dotenv`, `No module named pydicom`, or `No module named matplotlib`, your packages were installed in one interpreter but Streamlit is running from another.

Run these checks from repo root:

```bash
source .venv/bin/activate
which python
which pip
which streamlit
python -c "import sys; print(sys.executable)"
python -c "import dotenv, pydicom, matplotlib, streamlit; print('imports ok')"
```

Always launch with:

```bash
python -m streamlit run app/streamlit_app.py
```

If imports still fail, reinstall into the active venv:

```bash
python -m pip install --no-cache-dir --force-reinstall python-dotenv pydicom matplotlib streamlit
```

Pages:
- **Upload and Analyze**: DICOM upload or RSNA sample inference with full agent trace artifacts; result images are shown in one row and open full-resolution in a new tab when clicked.
- **Dataset Explorer**: class/box distribution and sample-level GT visualization.
- **Model Training**: single-run training plus systematic hyperparameter search (`scripts/train.py` + `scripts/tune.py`), with metric tables/charts.
  - Hyperparameter Search UI includes leaderboard filtering/sorting, grouped metric comparison charts, per-trial fold drill-down, and a final 5-fold CV report (architecture, selected hyperparameters, mean±std metrics, optimal threshold, ROC/PR/confusion plots).
- **Evaluation Report**: `scripts/evaluate.py` launcher with classification/localization tables, ROC chart, and confusion matrix.
- **Text Explorer**: optional clinical text sandbox for deterministic tokenization/masking, dummy token-level PHI predictions, and structured `analyze_text` artifacts.

## Data Cleaning and Augmentation Notes

- **Data cleaning**: implemented as lightweight CSV sanitization in `src/data/rsna_dataset.py` (numeric coercion, duplicate removal, invalid positive-box handling). This improves robustness without changing RSNA semantics.
- **Data augmentation**: implemented in `src/data/transforms.py` with `train_augment_policy`:
  - `off`: no augmentation
  - `basic`: random horizontal flip
  - `moderate`: horizontal flip + mild photometric jitter/noise
- For RSNA chest X-rays, augmentation is helpful for generalization, but heavy geometric transforms are avoided to preserve radiologic realism.

## Agent-Style Pipeline Details

The app orchestrates analysis through:
1. **predict**: pneumonia probability + binary decision
2. **explain**: Grad-CAM + CAM-threshold connected components -> predicted boxes, plus feature map grid
3. **verify**: IoU alignment against RSNA GT boxes when available
4. **summarize**: deterministic explanation text grounded in model evidence

Each step writes artifacts under `artifacts/runs/<analysis_timestamp>/` (`predict.json`, `explain.json`, `verify.json`, `summary.json`, and preview images).

For text modality, `app/components/agent.py` provides an optional `analyze_text` stage that returns a structured artifact:
- `name`: `"text_phi_analysis"`
- `inputs`: raw clinical text
- `tokens`: tokenized text
- `labels`: token-level dummy PHI predictions
- `pseudonymized_text`: placeholder de-identified text with label-tag replacements
- `metrics`: placeholder token-level scores (currently `token_f1`)
- `warnings`: stage warnings, including dummy-detector notice

The text pipeline demonstrates a minimal clinical de-identification workflow: tokenization, heuristic token-level PHI detection, and pseudonymization. This scaffold prepares the framework for future research on privacy-preserving clinical NLP.

## PhD-Readiness Scaffold

- **Modularity**: image and text pipelines are isolated components that can be developed independently.
- **Reproducibility**: deterministic preprocessing in `src/data/clinical_text.py` and seeded training/tuning workflows.
- **Explainability**: Grad-CAM, feature maps, and explicit evidence-grounded summaries in the image pipeline.
- **Evaluation mindset**: classification/localization metrics for X-rays plus token-level evaluation scaffold (`token_f1`) for clinical text.
- **Multi-modal extensibility**: text scaffolds (`src/data/clinical_text.py`, `src/models/ner_model.py`, `app/pages/5_Text_Explorer.py`) are intentionally lightweight so future PHI detection and pseudonymization research can be added without rewriting the existing X-ray system.

## Notes

- Model family is intentionally constrained to **ResNet-50** to reduce complexity and make experiment comparisons cleaner.
- The CV/tuning pipeline is seeded and deterministic by default; single-run `scripts/train.py` can be switched to deterministic mode with `--deterministic`.
- Lightweight text-modality scaffolds (`src/data/clinical_text.py`, `src/models/ner_model.py`, token-level metrics in `src/eval/metrics.py`) are included to demonstrate pipeline extensibility toward clinical text pseudonymization research.
- Default explanation generation works fully offline.
- Optional LLM hook is non-blocking and disabled unless explicitly enabled in environment variables.
- Ground-truth IoU is only available on train/val samples with RSNA bounding boxes.
