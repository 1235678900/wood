from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except Exception:  # pragma: no cover - optional dependency
    XGBClassifier = None
    HAS_XGBOOST = False


@dataclass(slots=True)
class ModelBundle:
    model_type: str
    feature_names: list[str]
    class_labels: list[str]
    estimator: Pipeline


class MLGradingModel:
    """ML model wrapper for grading prediction."""

    def __init__(self, model_type: str = "logistic_regression", random_state: int = 42):
        self.model_type = model_type
        self.random_state = random_state
        self.bundle: ModelBundle | None = None

    def _make_estimator(self):
        if self.model_type == "logistic_regression":
            model = LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=self.random_state,
            )
            return Pipeline([("scaler", StandardScaler()), ("model", model)])

        if self.model_type == "random_forest":
            model = RandomForestClassifier(
                n_estimators=400,
                class_weight="balanced",
                random_state=self.random_state,
                n_jobs=-1,
            )
            return Pipeline([("model", model)])

        if self.model_type == "xgboost":
            if not HAS_XGBOOST:
                raise RuntimeError("xgboost is not installed; use logistic_regression or random_forest")
            model = XGBClassifier(
                n_estimators=350,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                objective="multi:softprob",
                eval_metric="mlogloss",
                random_state=self.random_state,
                n_jobs=-1,
            )
            return Pipeline([("scaler", StandardScaler()), ("model", model)])

        raise ValueError(f"Unsupported model type: {self.model_type}")

    def fit(self, train_df: pd.DataFrame, feature_names: list[str], label_col: str = "label") -> None:
        """Train selected ML model."""
        X = train_df[feature_names].to_numpy(dtype=np.float64)
        y = train_df[label_col].astype(str).to_numpy()

        estimator = self._make_estimator()
        estimator.fit(X, y)

        self.bundle = ModelBundle(
            model_type=self.model_type,
            feature_names=list(feature_names),
            class_labels=sorted(set(y.tolist())),
            estimator=estimator,
        )

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None]:
        """Predict labels and probabilities."""
        if self.bundle is None:
            raise RuntimeError("Model must be fitted before prediction")

        X = df[self.bundle.feature_names].to_numpy(dtype=np.float64)
        pred = self.bundle.estimator.predict(X)

        model = self.bundle.estimator.named_steps.get("model")
        if hasattr(model, "predict_proba"):
            probs = self.bundle.estimator.predict_proba(X)
        else:
            probs = None
        return pred, probs

    def predict_dataframe(self, df: pd.DataFrame, label_col: str = "label") -> pd.DataFrame:
        """Return prediction dataframe with explanations."""
        pred, probs = self.predict(df)
        confidence = probs.max(axis=1) if probs is not None else np.full(shape=len(pred), fill_value=np.nan)

        out = pd.DataFrame(
            {
                "sample_id": df["sample_id"].astype(str).values,
                "label_true": df[label_col].astype(str).values,
                "pred_label": pred.astype(str),
                "pred_confidence": confidence.astype(float),
                "source": "ml",
                "explanation": [f"model={self.model_type}" for _ in range(len(df))],
            }
        )
        return out

    def export_feature_importance(self) -> pd.DataFrame:
        """Export model feature importance when available."""
        if self.bundle is None:
            raise RuntimeError("Model must be fitted before exporting importance")

        model = self.bundle.estimator.named_steps.get("model")
        names = self.bundle.feature_names

        if hasattr(model, "feature_importances_"):
            importance = np.asarray(model.feature_importances_, dtype=float)
        elif hasattr(model, "coef_"):
            coef = np.asarray(model.coef_, dtype=float)
            importance = np.mean(np.abs(coef), axis=0)
        else:
            importance = np.zeros(len(names), dtype=float)

        df = pd.DataFrame({"feature": names, "importance": importance})
        return df.sort_values("importance", ascending=False).reset_index(drop=True)

    def save(self, path: str | Path) -> Path:
        """Save trained model bundle."""
        if self.bundle is None:
            raise RuntimeError("Model must be fitted before saving")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.bundle, out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "MLGradingModel":
        """Load model bundle from disk."""
        bundle: ModelBundle = joblib.load(path)
        model = cls(model_type=bundle.model_type)
        model.bundle = bundle
        return model
