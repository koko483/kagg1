"""5-fold Prompt-Grouped CV pipeline for 4-view LinearSVC + Sibling Clique Specialists."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from ntl_gm.constants import NUM_CLASSES
from ntl_gm.data.splits import make_prompt_grouped_folds
from ntl_gm.metrics import EvalReport, evaluate_predictions
from ntl_gm.models.linear_svc import MultiviewSVCModel
from ntl_gm.models.sibling_specialists import SiblingCliqueSpecialists


@dataclass
class CVResult:
    oof_probs: np.ndarray
    test_probs: Optional[np.ndarray]
    report: EvalReport


def run_stylometry_cv(
    train_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame] = None,
    n_splits: int = 5,
    seed: int = 42,
    use_sibling_specialists: bool = True,
    specialist_weight: float = 0.15,
) -> CVResult:
    """Run leak-free 5-fold prompt-grouped CV for 4-view SVC + optional Sibling Specialists."""
    y, _, splits = make_prompt_grouped_folds(train_df, n_splits=n_splits, seed=seed)
    texts = train_df["text"].astype(str).tolist()
    test_texts = test_df["text"].astype(str).tolist() if test_df is not None else None

    oof_probs = np.zeros((len(train_df), NUM_CLASSES), dtype=np.float64)
    test_probs = (
        np.zeros((len(test_df), NUM_CLASSES), dtype=np.float64)
        if test_df is not None
        else None
    )

    for fold, (tr_idx, va_idx) in enumerate(splits):
        tr_texts = [texts[i] for i in tr_idx]
        va_texts = [texts[i] for i in va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        model = MultiviewSVCModel(C=1.0, style_weight=0.25, seed=seed + fold)
        model.fit(tr_texts, y_tr)
        val_scores = model.decision_scores(va_texts)
        model.fit_temperature(val_scores, y_va)
        va_probs = model.predict_proba(va_texts)

        if use_sibling_specialists:
            spec = SiblingCliqueSpecialists(seed=seed + fold)
            spec.fit(tr_texts, y_tr)
            va_probs = spec.refine_probabilities(va_texts, va_probs, blend_weight=specialist_weight)

        oof_probs[va_idx] = va_probs

        if test_texts is not None and test_probs is not None:
            fold_test_probs = model.predict_proba(test_texts)
            if use_sibling_specialists:
                fold_test_probs = spec.refine_probabilities(
                    test_texts, fold_test_probs, blend_weight=specialist_weight
                )
            test_probs += fold_test_probs / float(n_splits)

    oof_preds = np.argmax(oof_probs, axis=1)
    report = evaluate_predictions(y, oof_preds, probs=oof_probs)
    return CVResult(oof_probs=oof_probs, test_probs=test_probs, report=report)
