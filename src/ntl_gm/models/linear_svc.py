"""4-view Stylometric + N-gram LinearSVC with temperature-calibrated probabilities."""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import log_loss
from sklearn.svm import LinearSVC

from ntl_gm.constants import NUM_CLASSES
from ntl_gm.features.multiview_tfidf import build_multiview_features


class MultiviewSVCModel:
    """4-view TF-IDF + Stylometry LinearSVC with Platt/temperature calibration."""

    def __init__(
        self,
        C: float = 1.0,
        style_weight: float = 0.25,
        seed: int = 42,
    ) -> None:
        self.C = C
        self.style_weight = style_weight
        self.seed = seed
        self.featurizer = build_multiview_features(style_weight=style_weight)
        self.clf = LinearSVC(
            C=C,
            class_weight="balanced",
            dual=True,
            tol=1e-3,
            random_state=seed,
            max_iter=1500,
        )
        self.temperature: float = 1.0

    def fit(
        self,
        texts: list[str],
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "MultiviewSVCModel":
        X = self.featurizer.fit_transform(texts)
        self.clf.fit(X, y, sample_weight=sample_weight)
        return self

    def decision_scores(self, texts: list[str]) -> np.ndarray:
        X = self.featurizer.transform(texts)
        scores = self.clf.decision_function(X)
        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])
        return scores.astype(np.float64)

    def fit_temperature(self, val_scores: np.ndarray, y_val: np.ndarray) -> float:
        """Fit scalar temperature on OOF/validation decision margins to minimize log-loss."""
        def _obj(temp: float) -> float:
            probs = softmax(val_scores / max(temp, 1e-3), axis=1)
            probs = np.clip(probs, 1e-7, 1.0)
            probs = probs / probs.sum(axis=1, keepdims=True)
            return float(log_loss(y_val, probs, labels=list(range(NUM_CLASSES))))

        res = minimize_scalar(_obj, bounds=(0.05, 5.0), method="bounded")
        self.temperature = float(res.x)
        return self.temperature

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        scores = self.decision_scores(texts)
        return softmax(scores / self.temperature, axis=1)
