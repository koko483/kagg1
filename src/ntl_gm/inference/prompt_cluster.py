"""Test-time prompt clustering to recover unseen prompt groups in test.csv."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.pairwise import cosine_distances


def cluster_test_passages(
    texts: List[str],
    distance_threshold: float = 0.91,
    max_cluster_size: int = 18,
) -> np.ndarray:
    """Cluster passages by topic/prompt similarity using TF-IDF cosine + avg-linkage.

    Returns integer cluster_ids of shape (N,). Singletons get their own unique cluster ID.
    """
    n = len(texts)
    if n <= 1:
        return np.zeros(n, dtype=int)

    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        stop_words="english",
        min_df=2,
        max_features=30000,
    )
    X = vec.fit_transform(texts)
    if X.shape[1] == 0:
        return np.arange(n, dtype=int)

    dist = cosine_distances(X)
    clustering = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=distance_threshold,
    )
    labels = clustering.fit_predict(dist)

    # Guard against giant merged clusters (> max_cluster_size): split them to singletons
    counts = np.bincount(labels)
    next_id = int(labels.max()) + 1
    out = labels.copy()
    for cid, cnt in enumerate(counts):
        if cnt > max_cluster_size:
            idxs = np.where(labels == cid)[0]
            for idx in idxs:
                out[idx] = next_id
                next_id += 1
    return out


def evaluate_clustering_ari(
    true_prompt_ids: np.ndarray,
    pred_cluster_ids: np.ndarray,
) -> float:
    """Measure clustering quality via Adjusted Rand Index (ARI)."""
    return float(adjusted_rand_score(true_prompt_ids, pred_cluster_ids))
