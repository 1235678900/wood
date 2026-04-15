# Segmentation-Guided Grading System (SGGS)

SGGS is a research-grade Python pipeline for **grading based on upstream segmentation outputs**.
It converts segmentation masks and RGB images into structured evidence, retrieves similar historical cases,
then makes explainable grading decisions with optional constrained LLM review.

## 1. Overview

Pipeline:
1. Input image + segmentation mask
2. Structured feature extraction
3. Case-based retrieval (structured features only)
4. Decision kernel (rule / ML / hybrid)
5. Optional constrained reviewer
6. Metrics + experiment artifacts

Important scope:
- Segmentation is treated as an upstream completed module.
- SGGS does **not** train segmentation.

## 2. Project Structure

```text
sggs/
  README.md
  requirements.txt
  pyproject.toml
  configs/
    default.yaml
    rules.yaml
  data/
  sggs/
    config.py
    utils/
    data/
    features/
    retrieval/
    decision/
    reviewer/
    evaluation/
    visualization/
    pipeline/
  scripts/
    extract_features.py
    train_ml.py
    eval_retrieval.py
    run_pipeline.py
    visualize_cases.py
  tests/
    test_features.py
    test_retrieval.py
    test_decision.py
    test_config.py
```

## 3. Installation

```bash
cd sggs
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional xgboost baseline:
```bash
pip install xgboost
```

If you run from repository root (`wood_floor_grading_system/`), equivalent wrapper commands are available under `scripts/` with root configs under `configs/`.

## 4. Dataset Format

### Option A: folder splits

```text
dataset/
  train/
    images/
    masks/
    labels.csv
  val/
    images/
    masks/
    labels.csv
  test/
    images/
    masks/
    labels.csv
```

`labels.csv` fields:
```text
sample_id,image_path,mask_path,label
```

### Option B: single metadata CSV

```text
sample_id,image_path,mask_path,split,label
```

Set `dataset.metadata_csv` in `configs/default.yaml`.

## 5. Configuration

Main configs:
- `configs/default.yaml`: dataset path, retrieval settings, model type, reviewer mode, output path.
- `configs/rules.yaml`: rule thresholds for explainable baseline.

## 6. Commands

### 6.1 Extract features
```bash
python scripts/extract_features.py --config configs/default.yaml
```

### 6.2 Train ML baseline
```bash
python scripts/train_ml.py --config configs/default.yaml
```

### 6.3 Evaluate retrieval
```bash
python scripts/eval_retrieval.py --config configs/default.yaml --split test
```

### 6.4 Run full pipeline (hybrid + optional reviewer)
```bash
python scripts/run_pipeline.py --config configs/default.yaml --split test
```

### 6.5 Generate qualitative figures
```bash
python scripts/visualize_cases.py --config configs/default.yaml --split test --num_samples 5
```

## 7. Output Artifacts

Each run creates a timestamped output directory under `experiment.output_root`.
Typical artifacts:
- `config_resolved.yaml`
- `metrics.json`
- `predictions.csv`
- `confusion_matrix.png`
- `feature_importance.csv` (if model supports)
- `retrieval_examples.json`

## 8. Decision Modules

### Rule-based
Configurable thresholds from YAML. Output includes fired rule explanation.

### ML baseline
- Logistic Regression
- Random Forest
- XGBoost (optional)

### Hybrid
If rule confidence is high, keep rule decision; otherwise use ML prediction.

## 9. Constrained Reviewer

Reviewer output schema is closed-set JSON:

```json
{
  "decision": "keep" | "upgrade" | "downgrade",
  "evidence_ids": ["..."],
  "reason": "short explanation"
}
```

Modes:
- `mock` (default): deterministic offline reviewer
- `openai`: OpenAI-compatible endpoint with strict schema and retry

Environment variables for `openai` mode:
- `SGGS_LLM_API_KEY`
- `SGGS_LLM_BASE_URL` (optional, default `https://api.openai.com/v1`)
- `SGGS_LLM_MODEL` (optional)

If unavailable/failing, pipeline falls back to initial prediction.

## 10. Evaluation Metrics

Grading:
- accuracy
- macro precision / recall / F1
- per-class F1
- confusion matrix

Retrieval:
- Hit@K
- same-label recall@K
- nearest-neighbor label agreement@K

Stability:
- reviewer invalid output rate
- reviewer fallback rate

Boundary subset:
- threshold-margin based subset around rule thresholds.

## 11. Testing

```bash
pytest
```

Tests cover:
- feature extraction on synthetic masks
- retrieval top-K behavior
- decision outputs
- config loading

## 12. Troubleshooting

- **Missing file errors**: verify image/mask paths in csv are correct relative to csv or split directory.
- **No train samples**: ensure metadata includes split `train`.
- **xgboost not installed**: use `logistic_regression` or `random_forest`.
- **Reviewer unavailable**: set `reviewer.enabled=false` or use `mode=mock`.
