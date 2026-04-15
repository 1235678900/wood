from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler


@dataclass(slots=True)
class RetrievedCase:
    sample_id: str
    label: str
    score: float
    metric: str
    feature_summary: dict[str, float]


class FeatureRetriever:
    """Case-based retrieval on structured feature vectors."""

    def __init__(self, metric: str = "euclidean", top_k: int = 5):
        if metric not in {"euclidean", "cosine"}:
            raise ValueError("metric must be 'euclidean' or 'cosine'")
        self.metric = metric
        self.top_k = top_k
        self.scaler = StandardScaler()
        self._fitted = False
        self._feature_names: list[str] = []
        self._train_vectors: np.ndarray | None = None
        self._train_sample_ids: np.ndarray | None = None
        self._train_labels: np.ndarray | None = None

    @property
    def feature_names(self) -> list[str]:
        return list(self._feature_names)

    def fit(self, train_df: pd.DataFrame, feature_names: list[str]) -> None:
        """Fit retriever index on training features."""
        missing = set(feature_names) - set(train_df.columns)
        if missing:
            raise ValueError(f"Missing feature columns in train_df: {sorted(missing)}")

        self._feature_names = list(feature_names)
        X = train_df[self._feature_names].to_numpy(dtype=np.float64)
        self._train_vectors = self.scaler.fit_transform(X)
        self._train_sample_ids = train_df["sample_id"].astype(str).to_numpy()
        self._train_labels = train_df["label"].astype(str).to_numpy()
        self._fitted = True

    def query(
        self,
        sample_vector: np.ndarray,
        k: int | None = None,
        exclude_sample_id: str | None = None,
    ) -> list[RetrievedCase]:
        """Retrieve nearest cases for one sample vector."""
        if not self._fitted or self._train_vectors is None:
            raise RuntimeError("Retriever must be fitted before query")

        top_k = k or self.top_k
        z = self.scaler.transform(sample_vector.reshape(1, -1))

        if self.metric == "euclidean":
            dists = np.linalg.norm(self._train_vectors - z, axis=1)
            order = np.argsort(dists)
            scores = dists
        else:
            sims = cosine_similarity(z, self._train_vectors).reshape(-1)
            order = np.argsort(-sims)
            scores = sims

        cases: list[RetrievedCase] = []
        for idx in order:
            sid = str(self._train_sample_ids[idx])
            if exclude_sample_id is not None and sid == exclude_sample_id:
                continue
            cases.append(
                RetrievedCase(
                    sample_id=sid,
                    label=str(self._train_labels[idx]),
                    score=float(scores[idx]),
                    metric=self.metric,
                    feature_summary={
                        "score": float(scores[idx]),
                    },
                )
            )
            if len(cases) >= top_k:
                break
        return cases

    def query_dataframe(self, df: pd.DataFrame, k: int | None = None) -> pd.DataFrame:
        """Retrieve neighbors for every row in dataframe."""
        rows: list[dict[str, Any]] = []
        for row in df.itertuples(index=False):
            vector = np.asarray([getattr(row, f) for f in self._feature_names], dtype=np.float64)
            neighbors = self.query(vector, k=k, exclude_sample_id=str(row.sample_id))
            rows.append(
                {
                    "sample_id": str(row.sample_id),
                    "label": str(row.label),
                    "neighbors": [
                        {
                            "sample_id": n.sample_id,
                            "label": n.label,
                            "score": n.score,
                            "metric": n.metric,
                        }
                        for n in neighbors
                    ],
                }
            )
        return pd.DataFrame(rows)

    def evaluate(self, query_df: pd.DataFrame, k: int | None = None) -> dict[str, float]:
        """Compute retrieval quality metrics on a dataframe."""
        top_k = k or self.top_k
        hit, agreement = 0, 0
        total = len(query_df)

        if total == 0:
            return {"hit_at_k": 0.0, "same_label_recall_at_k": 0.0, "label_agreement_at_k": 0.0}

        for row in query_df.itertuples(index=False):
            vector = np.asarray([getattr(row, f) for f in self._feature_names], dtype=np.float64)
            neighbors = self.query(vector, k=top_k, exclude_sample_id=str(row.sample_id))
            neighbor_labels = [n.label for n in neighbors]
            if str(row.label) in neighbor_labels:
                hit += 1
            if neighbors and neighbors[0].label == str(row.label):
                agreement += 1

        hit_at_k = hit / total
        return {
            "hit_at_k": float(hit_at_k),
            "same_label_recall_at_k": float(hit_at_k),
            "label_agreement_at_k": float(agreement / total),
        }

    def save(self, path: str | Path) -> Path:
        """Persist retriever index and scaler."""
        if not self._fitted:
            raise RuntimeError("Cannot save an unfitted retriever")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "metric": self.metric,
            "top_k": self.top_k,
            "scaler": self.scaler,
            "feature_names": self._feature_names,
            "train_vectors": self._train_vectors,
            "train_sample_ids": self._train_sample_ids,
            "train_labels": self._train_labels,
        }
        joblib.dump(payload, out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "FeatureRetriever":
        """Load persisted retriever."""
        payload = joblib.load(path)
        obj = cls(metric=payload["metric"], top_k=payload["top_k"])
        obj.scaler = payload["scaler"]
        obj._feature_names = payload["feature_names"]
        obj._train_vectors = payload["train_vectors"]
        obj._train_sample_ids = payload["train_sample_ids"]
        obj._train_labels = payload["train_labels"]
        obj._fitted = True
        return obj
