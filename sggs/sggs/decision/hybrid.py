from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from sggs.decision.ml_models import MLGradingModel
from sggs.decision.rule_based import DecisionOutput, RuleBasedClassifier


@dataclass(slots=True)
class HybridConfig:
    rule_confidence_threshold: float = 0.8


class HybridDecisionKernel:
    """Hybrid decision: high-confidence rule else ML output."""

    def __init__(self, rule_model: RuleBasedClassifier, ml_model: MLGradingModel, config: HybridConfig):
        self.rule_model = rule_model
        self.ml_model = ml_model
        self.config = config

    def decide_one(self, feature_dict: dict[str, float], ml_label: str, ml_confidence: float) -> DecisionOutput:
        rule_out = self.rule_model.predict_one(feature_dict)
        if rule_out.confidence >= self.config.rule_confidence_threshold:
            return DecisionOutput(
                label=rule_out.label,
                confidence=rule_out.confidence,
                explanation=f"hybrid->rule ({rule_out.explanation})",
                source="hybrid_rule",
            )

        return DecisionOutput(
            label=ml_label,
            confidence=float(ml_confidence),
            explanation=f"hybrid->ml (rule_conf={rule_out.confidence:.3f} below threshold)",
            source="hybrid_ml",
        )

    def predict_dataframe(self, df: pd.DataFrame, feature_names: list[str], label_col: str = "label") -> pd.DataFrame:
        """Predict final labels by mixing rule and ml outputs."""
        ml_pred, ml_probs = self.ml_model.predict(df)
        ml_conf = ml_probs.max(axis=1) if ml_probs is not None else np.full(len(df), np.nan)

        outputs: list[dict[str, Any]] = []
        for idx, row in enumerate(df.itertuples(index=False)):
            feat = {f: float(getattr(row, f)) for f in feature_names}
            out = self.decide_one(feat, ml_label=str(ml_pred[idx]), ml_confidence=float(ml_conf[idx]))
            outputs.append(
                {
                    "sample_id": str(row.sample_id),
                    "label_true": str(getattr(row, label_col)),
                    "pred_label": out.label,
                    "pred_confidence": out.confidence,
                    "source": out.source,
                    "explanation": out.explanation,
                }
            )

        return pd.DataFrame(outputs)
