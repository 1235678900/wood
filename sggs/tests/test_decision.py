from __future__ import annotations

import pandas as pd

from sggs.decision.hybrid import HybridConfig, HybridDecisionKernel
from sggs.decision.ml_models import MLGradingModel
from sggs.decision.rule_based import RuleBasedClassifier


RULES = {
    "labels": ["C", "B", "A"],
    "rules": {
        "default_label": "B",
        "default_confidence": 0.5,
        "rule_list": [
            {
                "name": "small_area",
                "if": {"feature": "area_ratio", "op": "<", "value": 0.2},
                "label": "C",
                "confidence": 0.95,
            }
        ],
    },
}


def test_rule_and_hybrid_decision_outputs():
    train_df = pd.DataFrame(
        {
            "sample_id": ["s1", "s2", "s3"],
            "label": ["C", "B", "A"],
            "area_ratio": [0.1, 0.4, 0.8],
            "compactness": [0.2, 0.5, 0.9],
        }
    )
    feature_names = ["area_ratio", "compactness"]

    rule = RuleBasedClassifier(RULES)
    ml = MLGradingModel(model_type="logistic_regression", random_state=7)
    ml.fit(train_df, feature_names=feature_names)

    hybrid = HybridDecisionKernel(rule, ml, HybridConfig(rule_confidence_threshold=0.8))
    out = hybrid.predict_dataframe(train_df, feature_names=feature_names)

    assert len(out) == 3
    assert set(out["pred_label"]) <= {"A", "B", "C"}
    assert "source" in out.columns
