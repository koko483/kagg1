"""Competition metrics: Balanced Accuracy, per-class recall, family & sibling diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import balanced_accuracy_score, log_loss

from ntl_gm.constants import (
    ID_TO_LABEL,
    LABEL_TO_ID,
    MODEL_TO_PROVIDER,
    NUM_CLASSES,
    SIBLING_CLIQUES,
    VALID_LABELS,
)


@dataclass
class EvalReport:
    balanced_accuracy: float
    family_accuracy: float
    multiclass_log_loss: Optional[float]
    per_class_recall: Dict[str, float]
    clique_accuracy: Dict[str, float]
    worst_classes: List[tuple[str, float]]

    def summary_str(self) -> str:
        lines = [
            f"Balanced Accuracy : {self.balanced_accuracy:.5f}",
            f"Family Accuracy   : {self.family_accuracy:.5f}",
        ]
        if self.multiclass_log_loss is not None:
            lines.append(f"Log-Loss          : {self.multiclass_log_loss:.5f}")
        lines.append("Clique Recall:")
        for cname, cacc in self.clique_accuracy.items():
            lines.append(f"  - {cname:15s}: {cacc:.5f}")
        lines.append("Lowest 5 Classes:")
        for lbl, rec in self.worst_classes[:5]:
            lines.append(f"  - {lbl:25s}: {rec:.5f}")
        return "\n".join(lines)


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: Optional[np.ndarray] = None,
) -> EvalReport:
    """Compute official Balanced Accuracy + deep provider/sibling diagnostics."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    bal_acc = float(balanced_accuracy_score(y_true, y_pred))

    # Provider / family accuracy
    true_prov = np.array([MODEL_TO_PROVIDER[ID_TO_LABEL[i]] for i in y_true])
    pred_prov = np.array([MODEL_TO_PROVIDER[ID_TO_LABEL[i]] for i in y_pred])
    fam_acc = float(np.mean(true_prov == pred_prov))

    # Per-class recall
    per_class: Dict[str, float] = {}
    for cid, label in enumerate(VALID_LABELS):
        mask = y_true == cid
        if np.any(mask):
            per_class[label] = float(np.mean(y_pred[mask] == cid))
        else:
            per_class[label] = float("nan")

    # Clique accuracy (macro recall restricted to clique members)
    clique_acc: Dict[str, float] = {}
    for cname, members in SIBLING_CLIQUES.items():
        recalls = [per_class[m] for m in members if not np.isnan(per_class[m])]
        clique_acc[cname] = float(np.mean(recalls)) if recalls else float("nan")

    worst = sorted(
        [(k, v) for k, v in per_class.items() if not np.isnan(v)],
        key=lambda x: x[1],
    )

    ll: Optional[float] = None
    if probs is not None:
        clipped = np.clip(probs, 1e-7, 1.0 - 1e-7)
        clipped = clipped / clipped.sum(axis=1, keepdims=True)
        ll = float(log_loss(y_true, clipped, labels=list(range(NUM_CLASSES))))

    return EvalReport(
        balanced_accuracy=bal_acc,
        family_accuracy=fam_acc,
        multiclass_log_loss=ll,
        per_class_recall=per_class,
        clique_accuracy=clique_acc,
        worst_classes=worst,
    )
