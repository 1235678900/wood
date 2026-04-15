from __future__ import annotations

import pandas as pd

from sggs.retrieval.retriever import FeatureRetriever


def test_retrieval_returns_top_k():
    feature_names = ["f1", "f2"]
    train = pd.DataFrame(
        {
            "sample_id": ["a", "b", "c"],
            "label": ["A", "B", "A"],
            "f1": [0.0, 1.0, 0.1],
            "f2": [0.0, 1.0, 0.2],
        }
    )

    retriever = FeatureRetriever(metric="euclidean", top_k=2)
    retriever.fit(train, feature_names)

    q = train.loc[0, feature_names].to_numpy()
    neighbors = retriever.query(q, k=2, exclude_sample_id="a")

    assert len(neighbors) == 2
    assert neighbors[0].sample_id == "c"
