"""Strict Kaggle submission.parquet validator and writer."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from ntl_gm.constants import ID_TO_LABEL, SUBMISSION_FILENAME, VALID_LABELS


def write_and_validate_submission(
    test_ids: Sequence[str],
    pred_ids: np.ndarray,
    output_path: str | Path = SUBMISSION_FILENAME,
) -> pd.DataFrame:
    """Create, strictly validate, and write submission.parquet."""
    pred_labels = [ID_TO_LABEL[int(i)] for i in pred_ids]
    sub = pd.DataFrame({"id": list(test_ids), "model": pred_labels})

    # Exact Kaggle rejection checks
    if list(sub.columns) != ["id", "model"]:
        raise ValueError(f"Invalid columns: {list(sub.columns)}")
    if sub.isna().any().any():
        raise ValueError("Submission contains null values")
    if sub["id"].duplicated().any():
        raise ValueError("Submission contains duplicate IDs")
    if len(sub) != len(test_ids):
        raise ValueError(f"Row count mismatch: {len(sub)} != {len(test_ids)}")
    invalid = set(sub["model"].unique()) - set(VALID_LABELS)
    if invalid:
        raise ValueError(f"Invalid predicted labels: {invalid}")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_parquet(out, index=False)
    return sub
