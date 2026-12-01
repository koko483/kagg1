"""Grandmaster post-processing: Log-prob blending, Twin centering, Partial Sinkhorn, Hungarian."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import log_softmax, softmax

from ntl_gm.constants import NUM_CLASSES

# High-precision typographic characters discovered in forensic audit of Name That LLM
GUARD_PATTERNS: List[str] = [
    "\u2019",  # curly single quote / apostrophe (0% Claude & GLM)
    "\u201c",  # curly left double quote (0% Claude & GLM)
    " — ",     # spaced em-dash (0% OpenAI, Gemini, Kimi, Qwen, claude-fable/opus-4-8/sonnet-5)
    "—",       # em-dash (0% Gemini 3.1/3.6/3.8)
    "–",       # en-dash
]


class TypographyGuard:
    """Data-driven zero-false-positive typographic log-prob penalty learned strictly on train folds."""

    def __init__(
        self,
        patterns: Optional[List[str]] = None,
        zero_penalty: float = 3.5,
        min_support_per_class: int = 50,
    ) -> None:
        self.patterns = patterns or list(GUARD_PATTERNS)
        self.zero_penalty = zero_penalty
        self.min_support_per_class = min_support_per_class
        # shape: (len(patterns), NUM_CLASSES) -> True where class had strictly 0 occurrences
        self.zero_mask_: Optional[np.ndarray] = None

    def fit(self, texts: List[str], y: np.ndarray) -> "TypographyGuard":
        y = np.asarray(y, dtype=int)
        mask = np.zeros((len(self.patterns), NUM_CLASSES), dtype=bool)
        for c in range(NUM_CLASSES):
            c_idxs = np.where(y == c)[0]
            if len(c_idxs) < self.min_support_per_class:
                continue
            c_texts = [texts[i] for i in c_idxs]
            for p_idx, pat in enumerate(self.patterns):
                if not any(pat in t for t in c_texts):
                    mask[p_idx, c] = True
        self.zero_mask_ = mask
        return self

    def apply(self, probs: np.ndarray, texts: List[str], eps: float = 1e-9) -> np.ndarray:
        if self.zero_mask_ is None:
            return probs.copy()
        log_p = np.log(np.clip(probs, eps, 1.0))
        for i, txt in enumerate(texts):
            for p_idx, pat in enumerate(self.patterns):
                if pat in txt:
                    log_p[i, self.zero_mask_[p_idx]] -= self.zero_penalty
        return softmax(log_p, axis=1)


def blend_log_probabilities(
    member_probs: List[np.ndarray],
    weights: List[float],
    eps: float = 1e-9,
) -> np.ndarray:
    """Weighted geometric (log-probability) ensemble across diverse model families."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)
    log_p = np.zeros_like(member_probs[0], dtype=np.float64)
    for probs, wi in zip(member_probs, w):
        log_p += wi * np.log(np.clip(probs, eps, 1.0))
    return softmax(log_p, axis=1)


def apply_prompt_twin_centering(
    probs: np.ndarray,
    cluster_ids: np.ndarray,
    twin_weight: float = 0.35,
    min_cluster_size: int = 4,
    eps: float = 1e-9,
) -> np.ndarray:
    """Subtract cluster-mean log-probs within detected prompt groups to remove topic bias."""
    log_p = np.log(np.clip(probs, eps, 1.0))
    centered = log_p.copy()
    for cid in np.unique(cluster_ids):
        idxs = np.where(cluster_ids == cid)[0]
        if len(idxs) < min_cluster_size:
            continue
        cluster_mean = log_p[idxs].mean(axis=0, keepdims=True)
        centered[idxs] = log_p[idxs] - twin_weight * cluster_mean
    return softmax(centered, axis=1)


def apply_partial_sinkhorn(
    probs: np.ndarray,
    alpha: float = 0.65,
    n_iters: int = 50,
    eps: float = 1e-12,
) -> np.ndarray:
    """Partial Sinkhorn-Knopp optimal transport balancing toward uniform class prior.

    Unlike hard Sinkhorn (alpha=1.0), partial Sinkhorn interpolates in log-space
    between raw calibrated probabilities and balanced transport probabilities,
    protecting against unequal class proportions on the private leaderboard.
    """
    n, k = probs.shape
    if n < k or alpha <= 0.0:
        return probs.copy()

    Q = np.clip(probs.astype(np.float64), eps, None)
    target_col = n / float(k)
    for _ in range(n_iters):
        col_sums = Q.sum(axis=0, keepdims=True)
        Q *= target_col / np.clip(col_sums, eps, None)
        row_sums = Q.sum(axis=1, keepdims=True)
        Q /= np.clip(row_sums, eps, None)

    if alpha >= 1.0:
        return Q

    blended_log = (1.0 - alpha) * np.log(np.clip(probs, eps, 1.0)) + alpha * np.log(np.clip(Q, eps, 1.0))
    return softmax(blended_log, axis=1)


def predict_with_hungarian_clusters(
    probs: np.ndarray,
    cluster_ids: np.ndarray,
    min_cluster_size: int = 12,
    max_cluster_size: int = 18,
    eps: float = 1e-12,
) -> np.ndarray:
    """Decode final class IDs using Hungarian 1-to-1 assignment on dense prompt clusters."""
    preds = np.argmax(probs, axis=1)
    log_p = np.log(np.clip(probs, eps, 1.0))

    for cid in np.unique(cluster_ids):
        idxs = np.where(cluster_ids == cid)[0]
        if min_cluster_size <= len(idxs) <= max_cluster_size:
            # Maximize sum of log-probabilities -> minimize negative log-probabilities
            cost = -log_p[idxs]
            row_ind, col_ind = linear_sum_assignment(cost)
            preds[idxs[row_ind]] = col_ind
    return preds


def run_grandmaster_postprocess(
    member_probs: List[np.ndarray],
    weights: List[float],
    cluster_ids: Optional[np.ndarray] = None,
    twin_weight: float = 0.35,
    min_cluster_size_for_twin: int = 4,
    sinkhorn_alpha: float = 0.65,
    sinkhorn_iters: int = 50,
    use_hungarian: bool = True,
    min_cluster_size_for_hungarian: int = 12,
    max_cluster_size_for_hungarian: int = 18,
) -> tuple[np.ndarray, np.ndarray]:
    """Full post-processing stack returning (final_probs, final_pred_ids)."""
    probs = blend_log_probabilities(member_probs, weights)
    if cluster_ids is not None and twin_weight > 0.0:
        probs = apply_prompt_twin_centering(
            probs,
            cluster_ids=cluster_ids,
            twin_weight=twin_weight,
            min_cluster_size=min_cluster_size_for_twin,
        )
    probs = apply_partial_sinkhorn(probs, alpha=sinkhorn_alpha, n_iters=sinkhorn_iters)
    if cluster_ids is not None and use_hungarian:
        preds = predict_with_hungarian_clusters(
            probs,
            cluster_ids=cluster_ids,
            min_cluster_size=min_cluster_size_for_hungarian,
            max_cluster_size=max_cluster_size_for_hungarian,
        )
    else:
        preds = np.argmax(probs, axis=1)
    return probs, preds
