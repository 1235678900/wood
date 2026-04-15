from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass(slots=True)
class DecisionOutput:
    """Unified decision output for rule/ml/hybrid components."""

    label: str
    confidence: float
    explanation: str
    source: str


class RuleBasedClassifier:
    """Config-driven explainable rule classifier."""

    def __init__(self, rules_config: dict[str, Any]):
        section = rules_config.get("rules", rules_config)
        self.default_label = str(section.get("default_label", "B"))
        self.default_confidence = float(section.get("default_confidence", 0.5))
        self.rules: list[dict[str, Any]] = list(section.get("rule_list", section.get("rules", [])))

    @staticmethod
    def _compare(value: float, op: str, threshold: float) -> bool:
        if op == "<":
            return value < threshold
        if op == "<=":
            return value <= threshold
        if op == ">":
            return value > threshold
        if op == ">=":
            return value >= threshold
        if op == "==":
            return value == threshold
        raise ValueError(f"Unsupported operator: {op}")

    def predict_one(self, feature_dict: dict[str, float]) -> DecisionOutput:
        for rule in self.rules:
            cond = rule.get("if", {})
            feature_name = cond.get("feature")
            op = cond.get("op")
            threshold = cond.get("value")

            if feature_name is None or op is None or threshold is None:
                continue
            if feature_name not in feature_dict:
                continue

            value = float(feature_dict[feature_name])
            if self._compare(value, str(op), float(threshold)):
                return DecisionOutput(
                    label=str(rule.get("label", self.default_label)),
                    confidence=float(rule.get("confidence", self.default_confidence)),
                    explanation=f"rule={rule.get('name', 'unnamed')} fired: {feature_name} {op} {threshold}",
                    source="rule",
                )

        return DecisionOutput(
            label=self.default_label,
            confidence=self.default_confidence,
            explanation="no rule fired; default label used",
            source="rule",
        )

    def predict_dataframe(self, df: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
        """Predict labels for all rows using configured rules."""
        outputs: list[dict[str, Any]] = []
        for row in df.itertuples(index=False):
            feature_dict = {f: float(getattr(row, f)) for f in feature_names}
            out = self.predict_one(feature_dict)
            outputs.append(
                {
                    "sample_id": str(row.sample_id),
                    "label_true": str(row.label),
                    "pred_label": out.label,
                    "pred_confidence": out.confidence,
                    "explanation": out.explanation,
                    "source": out.source,
                }
            )
        return pd.DataFrame(outputs)
