"""Leak-free Prompt-Grouped Cross-Validation with near-duplicate DSU isolation."""

from __future__ import annotations

import hashlib
import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from ntl_gm.constants import LABEL_TO_ID


class _DSU:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _normalize_for_dedup(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def build_leak_free_groups(
    df: pd.DataFrame,
    prompt_col: str = "prompt_id",
    text_col: str = "text",
) -> np.ndarray:
    """Group rows by prompt_id AND exact normalized text via Disjoint Set Union."""
    n = len(df)
    dsu = _DSU(n)

    if prompt_col in df.columns:
        prompt_first: Dict[object, int] = {}
        for i, pid in enumerate(df[prompt_col].tolist()):
            if pd.isna(pid):
                continue
            if pid in prompt_first:
                dsu.union(prompt_first[pid], i)
            else:
                prompt_first[pid] = i

    text_first: Dict[str, int] = {}
    for i, txt in enumerate(df[text_col].astype(str).tolist()):
        h = hashlib.md5(_normalize_for_dedup(txt).encode("utf-8")).hexdigest()
        if h in text_first:
            dsu.union(text_first[h], i)
        else:
            text_first[h] = i

    roots = [dsu.find(i) for i in range(n)]
    unique_roots = {r: idx for idx, r in enumerate(sorted(set(roots)))}
    return np.array([unique_roots[r] for r in roots], dtype=int)


def make_prompt_grouped_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
    prompt_col: str = "prompt_id",
    label_col: str = "model",
    text_col: str = "text",
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
    """Return (y, fold_ids, splits) using StratifiedGroupKFold on DSU groups."""
    y = df[label_col].map(LABEL_TO_ID).to_numpy(dtype=int)
    groups = build_leak_free_groups(df, prompt_col=prompt_col, text_col=text_col)

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_ids = np.full(len(df), -1, dtype=int)
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(df, y, groups)):
        fold_ids[va_idx] = fold
        splits.append((tr_idx, va_idx))

    # Strict zero-leakage assertion
    for fold, (tr_idx, va_idx) in enumerate(splits):
        overlap = set(groups[tr_idx]).intersection(set(groups[va_idx]))
        if overlap:
            raise RuntimeError(f"Group leakage detected in fold {fold}: {len(overlap)} groups overlap")

    return y, fold_ids, splits
