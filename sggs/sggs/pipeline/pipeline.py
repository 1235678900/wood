from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sggs.config import AppConfig
from sggs.data.dataset import DatasetLoader
from sggs.decision.hybrid import HybridConfig, HybridDecisionKernel
from sggs.decision.ml_models import MLGradingModel
from sggs.decision.rule_based import RuleBasedClassifier
from sggs.evaluation.metrics import boundary_subset_mask, classification_report_dict
from sggs.features.batch import extract_features_dataframe
from sggs.features.extractor import SegmentationFeatureExtractor
from sggs.pipeline.evidence import EvidencePacket
from sggs.retrieval.retriever import FeatureRetriever
from sggs.reviewer.base import BaseReviewer, reviewer_from_config
from sggs.utils.logging_utils import setup_logger


@dataclass(slots=True)
class PipelineArtifacts:
    feature_names: list[str]
    train_features: pd.DataFrame
    val_features: pd.DataFrame
    test_features: pd.DataFrame


@dataclass(slots=True)
class SplitRunResult:
    predictions: pd.DataFrame
    metrics: dict[str, Any]
    retrieval_examples: list[dict[str, Any]]


class SGGSPipeline:
    """End-to-end SGGS research pipeline."""

    def __init__(self, config: AppConfig, rules_config: dict[str, Any]):
        self.config = config
        self.rules_config = rules_config
        self.logger = setup_logger("sggs.pipeline")

        self.extractor = SegmentationFeatureExtractor(
            mask_threshold=int(self.config.get("features", {}).get("mask_threshold", 1))
        )
        self.retriever = FeatureRetriever(
            metric=str(self.config.get("retrieval", {}).get("metric", "euclidean")),
            top_k=int(self.config.get("retrieval", {}).get("top_k", 5)),
        )
        self.rule_model = RuleBasedClassifier(rules_config=self.rules_config)
        self.ml_model = MLGradingModel(
            model_type=str(self.config.get("decision", {}).get("model_type", "logistic_regression")),
            random_state=int(self.config.get("experiment", {}).get("seed", 42)),
        )
        self.hybrid = HybridDecisionKernel(
            rule_model=self.rule_model,
            ml_model=self.ml_model,
            config=HybridConfig(
                rule_confidence_threshold=float(
                    self.config.get("decision", {}).get("hybrid_rule_confidence_threshold", 0.8)
                )
            ),
        )

        reviewer_cfg = dict(self.config.get("reviewer", {}))
        self.reviewer: BaseReviewer | None = None
        if bool(reviewer_cfg.get("enabled", False)):
            self.reviewer = reviewer_from_config(reviewer_cfg)

        self.labels = list(self.rules_config.get("labels", ["C", "B", "A"]))

    def load_metadata(self) -> pd.DataFrame:
        """Load metadata dataframe from configured dataset source."""
        dataset_cfg = self.config.get("dataset", {})
        loader = DatasetLoader(
            dataset_root=dataset_cfg.get("root", "data/dataset"),
            metadata_csv=dataset_cfg.get("metadata_csv") or None,
        )
        return loader.load_metadata(splits=dataset_cfg.get("splits", ["train", "val", "test"]))

    def build_features(self, metadata_df: pd.DataFrame) -> PipelineArtifacts:
        """Extract features for all splits."""
        feat_df = extract_features_dataframe(metadata_df=metadata_df, extractor=self.extractor)

        train_df = feat_df[feat_df["split"] == "train"].reset_index(drop=True)
        val_df = feat_df[feat_df["split"] == "val"].reset_index(drop=True)
        test_df = feat_df[feat_df["split"] == "test"].reset_index(drop=True)

        if train_df.empty:
            raise RuntimeError("Training split is empty")

        feature_names = self.extractor.feature_names
        return PipelineArtifacts(
            feature_names=feature_names,
            train_features=train_df,
            val_features=val_df,
            test_features=test_df,
        )

    def fit(self, train_df: pd.DataFrame, feature_names: list[str]) -> None:
        """Fit retriever and ML model."""
        self.retriever.fit(train_df=train_df, feature_names=feature_names)
        self.ml_model.fit(train_df=train_df, feature_names=feature_names, label_col="label")

    def run_split(self, split_df: pd.DataFrame, feature_names: list[str], split_name: str) -> SplitRunResult:
        """Run retrieval + decision (+ optional reviewer) for one split."""
        if split_df.empty:
            return SplitRunResult(predictions=pd.DataFrame(), metrics={}, retrieval_examples=[])

        ml_pred, ml_probs = self.ml_model.predict(split_df)
        ml_conf = ml_probs.max(axis=1) if ml_probs is not None else np.full(len(split_df), np.nan)

        invalid_reviewer_count = 0
        fallback_count = 0
        rows: list[dict[str, Any]] = []
        retrieval_examples: list[dict[str, Any]] = []

        for idx, row in enumerate(split_df.itertuples(index=False)):
            feat_dict = {f: float(getattr(row, f)) for f in feature_names}
            vector = np.asarray([feat_dict[f] for f in feature_names], dtype=np.float64)

            neighbors = self.retriever.query(vector, exclude_sample_id=str(row.sample_id))
            retrieved_cases = [
                {
                    "sample_id": n.sample_id,
                    "label": n.label,
                    "score": n.score,
                    "metric": n.metric,
                }
                for n in neighbors
            ]

            hybrid_out = self.hybrid.decide_one(
                feature_dict=feat_dict,
                ml_label=str(ml_pred[idx]),
                ml_confidence=float(ml_conf[idx]),
            )

            packet = EvidencePacket(
                sample_id=str(row.sample_id),
                feature_dict=feat_dict,
                feature_vector=vector,
                retrieved_cases=retrieved_cases,
                decision_metadata={"split": split_name, "hybrid_source": hybrid_out.source},
                initial_prediction=hybrid_out.label,
                final_prediction=hybrid_out.label,
                evidence_ids=[x["sample_id"] for x in retrieved_cases[:3]],
            )

            reviewer_decision = "keep"
            reviewer_reason = "reviewer disabled"

            if self.reviewer is not None:
                try:
                    r = self.reviewer.review(packet)
                    reviewer_decision = r.decision.value
                    reviewer_reason = r.reason
                    packet.final_prediction = self.reviewer.apply_review(
                        initial_label=packet.initial_prediction or hybrid_out.label,
                        decision=r.decision,
                        label_order=self.labels,
                    )
                    packet.evidence_ids = r.evidence_ids
                except Exception as exc:  # pragma: no cover - runtime fallback
                    invalid_reviewer_count += 1
                    fallback_count += 1
                    self.logger.warning("Reviewer failed for %s: %s", packet.sample_id, exc)
                    packet.final_prediction = packet.initial_prediction

            rows.append(
                {
                    "sample_id": packet.sample_id,
                    "split": split_name,
                    "label_true": str(row.label),
                    "initial_prediction": packet.initial_prediction,
                    "final_prediction": packet.final_prediction,
                    "ml_prediction": str(ml_pred[idx]),
                    "ml_confidence": float(ml_conf[idx]),
                    "hybrid_source": hybrid_out.source,
                    "reviewer_decision": reviewer_decision,
                    "reviewer_reason": reviewer_reason,
                    "evidence_ids": "|".join(packet.evidence_ids),
                    "num_retrieved": len(retrieved_cases),
                }
            )

            if idx < 20:
                retrieval_examples.append(
                    {
                        "sample_id": packet.sample_id,
                        "label_true": str(row.label),
                        "initial_prediction": packet.initial_prediction,
                        "retrieved_cases": retrieved_cases,
                    }
                )

        pred_df = pd.DataFrame(rows)
        y_true = pred_df["label_true"].tolist()
        y_pred = pred_df["final_prediction"].tolist()

        metrics = classification_report_dict(y_true=y_true, y_pred=y_pred, labels=self.labels)

        retrieval_metrics = self.retriever.evaluate(split_df)
        metrics.update({f"retrieval_{k}": v for k, v in retrieval_metrics.items()})

        review_total = len(pred_df)
        metrics["reviewer_invalid_output_rate"] = float(invalid_reviewer_count / review_total) if review_total else 0.0
        metrics["reviewer_fallback_rate"] = float(fallback_count / review_total) if review_total else 0.0

        thresholds = _threshold_features_from_rules(self.rules_config)
        margin = float(self.config.get("evaluation", {}).get("boundary_margin", 0.02))
        bmask = boundary_subset_mask(split_df, threshold_features=thresholds, margin=margin)
        if bmask.size > 0 and bmask.any():
            y_true_b = split_df.loc[bmask, "label"].astype(str).tolist()
            y_pred_b = pred_df.loc[bmask, "final_prediction"].astype(str).tolist()
            b_metrics = classification_report_dict(y_true=y_true_b, y_pred=y_pred_b, labels=self.labels)
            metrics["boundary_subset_size"] = int(np.sum(bmask))
            metrics["boundary_macro_f1"] = float(b_metrics["macro_f1"])
        else:
            metrics["boundary_subset_size"] = 0
            metrics["boundary_macro_f1"] = 0.0

        return SplitRunResult(predictions=pred_df, metrics=metrics, retrieval_examples=retrieval_examples)



def _threshold_features_from_rules(rules_cfg: dict[str, Any]) -> dict[str, list[float]]:
    """Collect threshold values from rule config for boundary slicing."""
    section = rules_cfg.get("rules", rules_cfg)
    rules = section.get("rule_list", section.get("rules", []))
    out: dict[str, list[float]] = {}
    for rule in rules:
        cond = rule.get("if", {})
        feature = cond.get("feature")
        value = cond.get("value")
        if feature is None or value is None:
            continue
        out.setdefault(str(feature), []).append(float(value))
    return out
