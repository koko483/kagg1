"""Domain alignment for external LLM corpora to match official competition distribution.

Key insight:
Raw external API responses contain markdown bolding (~60%), line breaks (~94%),
and longer lengths (median ~174 words), whereas official Name That LLM passages
are single-paragraph (0% line breaks, 0% bold) with 40-250 words (median ~101).
Aligning external passages before Stage 1 pretraining eliminates domain-shift degradation.
"""

from __future__ import annotations

import re
from typing import Optional

import numpy as np
import pandas as pd

from ntl_gm.constants import VALID_LABELS

_MD_BOLD_RE = re.compile(r"\*\*(.*?)\*\*|__(.*?)__")
_MD_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\*)(.*?)(?<!\*)\*(?!\*)")
_MD_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_MD_BULLET_RE = re.compile(r"(?m)^\s*[-*•]\s+")
_MD_CODE_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*\n?|```")
_MULTI_WS_RE = re.compile(r"\s+")


def align_text_to_official_domain(
    text: str,
    strip_markdown: bool = True,
    flatten_paragraphs: bool = True,
) -> str:
    """Clean markdown formatting and flatten multi-paragraph text to match official style."""
    s = str(text).strip()
    if strip_markdown:
        s = _MD_CODE_FENCE_RE.sub(" ", s)
        s = _MD_HEADING_RE.sub("", s)
        s = _MD_BULLET_RE.sub("", s)
        s = _MD_BOLD_RE.sub(lambda m: m.group(1) or m.group(2) or "", s)
        s = _MD_ITALIC_RE.sub(r"\1", s)
    if flatten_paragraphs:
        s = _MULTI_WS_RE.sub(" ", s).strip()
    return s


def prepare_external_pool(
    ext_df: pd.DataFrame,
    official_texts: Optional[set[str]] = None,
    min_words: int = 35,
    max_words: int = 275,
    kish_ess_cap_per_model: int = 4000,
    seed: int = 42,
) -> pd.DataFrame:
    """Filter, domain-align, deduplicate against official train, and balance external pool."""
    df = ext_df.copy()
    df = df[df["model"].isin(VALID_LABELS)].copy()
    df["text"] = df["text"].astype(str).map(align_text_to_official_domain)

    # Length filter matching official 40-250 word window
    word_counts = df["text"].str.split().str.len()
    df = df[(word_counts >= min_words) & (word_counts <= max_words)].copy()

    # Deduplicate internally and against official train set
    df["_norm"] = df["text"].str.lower().str.strip()
    df = df.drop_duplicates(subset=["_norm"])
    if official_texts:
        norm_official = {t.lower().strip() for t in official_texts}
        df = df[~df["_norm"].isin(norm_official)]
    df = df.drop(columns=["_norm"])

    # Kish ESS / per-model cap to prevent majority-model skew
    rng = np.random.default_rng(seed)
    sampled_parts = []
    for model_name, grp in df.groupby("model", sort=True):
        if len(grp) > kish_ess_cap_per_model:
            idx = rng.choice(grp.index.to_numpy(), size=kish_ess_cap_per_model, replace=False)
            sampled_parts.append(grp.loc[idx])
        else:
            sampled_parts.append(grp)

    if not sampled_parts:
        return df.iloc[0:0].copy()

    out = pd.concat(sampled_parts, ignore_index=True)
    # Inverse-frequency sample weights for balanced Stage 1 training
    counts = out["model"].value_counts()
    out["sample_weight"] = out["model"].map(lambda m: float(counts.mean() / counts[m]))
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)
