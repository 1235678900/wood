from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def classification_report_dict(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict[str, Any]:
    """Compute grading metrics and per-class f1."""
    acc = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    _, _, f1_each, support_each = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average=None,
        zero_division=0,
    )

    return {
        "accuracy": acc,
        "macro_precision": float(p_macro),
        "macro_recall": float(r_macro),
        "macro_f1": float(f_macro),
        "per_class_f1": {label: float(f1) for label, f1 in zip(labels, f1_each)},
        "per_class_support": {label: int(s) for label, s in zip(labels, support_each)},
    }


def save_confusion_matrix_plot(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str],
    out_path: str | Path,
    title: str = "Confusion Matrix",
) -> Path:
    """Save confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()
    return out


def boundary_subset_mask(
    df: pd.DataFrame,
    threshold_features: dict[str, list[float]],
    margin: float,
) -> np.ndarray:
    """Mark samples whose features are close to any decision threshold."""
    if df.empty:
        return np.array([], dtype=bool)

    flags = np.zeros(len(df), dtype=bool)
    for feature_name, thresholds in threshold_features.items():
        if feature_name not in df.columns:
            continue
        values = df[feature_name].to_numpy(dtype=float)
        for t in thresholds:
            flags |= np.abs(values - float(t)) <= margin
    return flags
