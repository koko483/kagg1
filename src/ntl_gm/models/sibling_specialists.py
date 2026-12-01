"""Dedicated Within-Family Sibling Clique Specialists.

Since global models achieve ~85%+ provider accuracy, most errors occur inside
close sibling cliques (e.g. gpt-5.6-luna/sol/terra, gemini-3.6/3.7/3.8-flash,
claude-opus-4-6/4-8/5). Each specialist trains exclusively on passages from
its clique and refines ONLY the conditional probability mass inside that clique.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from scipy.special import softmax
from sklearn.svm import LinearSVC

from ntl_gm.constants import LABEL_TO_ID, SIBLING_CLIQUES
from ntl_gm.features.multiview_tfidf import build_multiview_features

DEFAULT_TARGET_CLIQUES = ["openai_56", "gemini_flash", "claude_opus", "zai_glm"]


class SiblingCliqueSpecialists:
    """Collection of within-clique specialists that refine conditional sibling probabilities."""

    def __init__(
        self,
        cliques: List[str] | None = None,
        C: float = 0.8,
        seed: int = 42,
    ) -> None:
        self.clique_names = cliques or list(DEFAULT_TARGET_CLIQUES)
        self.C = C
        self.seed = seed
        self._models: Dict[str, tuple[object, LinearSVC, List[int]]] = {}

    def fit(self, texts: List[str], y: np.ndarray) -> "SiblingCliqueSpecialists":
        y = np.asarray(y, dtype=int)
        for cname in self.clique_names:
            member_ids = [LABEL_TO_ID[m] for m in SIBLING_CLIQUES[cname]]
            mask = np.isin(y, member_ids)
            if mask.sum() < len(member_ids) * 2:
                continue
            sub_texts = [texts[i] for i in np.where(mask)[0]]
            sub_y_raw = y[mask]
            local_map = {cid: idx for idx, cid in enumerate(member_ids)}
            sub_y = np.array([local_map[int(c)] for c in sub_y_raw], dtype=int)

            feat = build_multiview_features(
                max_word_features=20000,
                max_char_features=40000,
                max_char_wb_features=25000,
                max_punct_features=6000,
                style_weight=0.35,
            )
            X = feat.fit_transform(sub_texts)
            clf = LinearSVC(C=self.C, class_weight="balanced", random_state=self.seed, max_iter=5000)
            clf.fit(X, sub_y)
            self._models[cname] = (feat, clf, member_ids)
        return self

    def refine_probabilities(
        self,
        texts: List[str],
        base_probs: np.ndarray,
        blend_weight: float = 0.15,
        min_clique_mass: float = 0.35,
    ) -> np.ndarray:
        """Refine base probabilities inside each clique when clique mass exceeds threshold."""
        probs = np.array(base_probs, dtype=np.float64, copy=True)
        for cname, (feat, clf, member_ids) in self._models.items():
            clique_mass = probs[:, member_ids].sum(axis=1)
            active_rows = np.where(clique_mass >= min_clique_mass)[0]
            if len(active_rows) == 0:
                continue

            sub_texts = [texts[i] for i in active_rows]
            X = feat.transform(sub_texts)
            scores = clf.decision_function(X)
            if scores.ndim == 1:
                scores = np.column_stack([-scores, scores])
            spec_cond = softmax(scores, axis=1)

            base_sub = probs[np.ix_(active_rows, member_ids)]
            base_cond = base_sub / np.clip(base_sub.sum(axis=1, keepdims=True), 1e-9, None)

            # Geometric blend of conditional distributions, preserving total clique mass
            mixed_cond = np.exp(
                (1.0 - blend_weight) * np.log(np.clip(base_cond, 1e-9, 1.0))
                + blend_weight * np.log(np.clip(spec_cond, 1e-9, 1.0))
            )
            mixed_cond /= mixed_cond.sum(axis=1, keepdims=True)
            probs[np.ix_(active_rows, member_ids)] = mixed_cond * clique_mass[active_rows, None]

        probs /= np.clip(probs.sum(axis=1, keepdims=True), 1e-9, None)
        return probs
