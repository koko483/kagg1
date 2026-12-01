"""High-signal stylometric and typographic fingerprint extractor.

Captures topic-invariant LLM authorship cues:
- Exact punctuation & Unicode typography (em-dash, en-dash, curly vs straight quotes, semicolons)
- Function-word & discourse-marker frequencies (stopwords are crucial!)
- Sentence length distribution, burstiness, and clause density
- Lexical richness (TTR, hapax legomena ratio, average word length, char entropy)
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable, List

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_SENT_RE = re.compile(r"[.!?]+(?:\s+|$)")

_DISCOURSE_MARKERS: List[str] = [
    "however", "therefore", "moreover", "furthermore", "notably", "crucially",
    "essentially", "specifically", "ultimately", "consequently", "meanwhile",
    "nonetheless", "nevertheless", "instead", "rather", "indeed", "thus",
    "hence", "yet", "although", "whereas", "while", "because", "since",
]

_TYPO_CHARS: List[str] = [
    "—", "–", "-", ";", ":", ",", ".", "!", "?", "(", ")", "[", "]",
    '"', "'", "\u201c", "\u201d", "\u2018", "\u2019", "`", "/", "…",
]


def _char_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    total = len(text)
    return -sum((c / total) * math.log2(c / total) for c in counts.values())


def extract_stylometry_vector(text: str) -> np.ndarray:
    """Extract a dense topic-invariant stylometric vector for one passage."""
    s = str(text)
    n_chars = max(len(s), 1)
    words = _WORD_RE.findall(s)
    words_lower = [w.lower() for w in words]
    n_words = max(len(words), 1)

    sents = [seg.strip() for seg in _SENT_RE.split(s) if seg.strip()]
    sent_lens = [len(_WORD_RE.findall(seg)) for seg in sents] or [n_words]
    sent_mean = float(np.mean(sent_lens))
    sent_std = float(np.std(sent_lens))
    sent_max = float(np.max(sent_lens))
    sent_min = float(np.min(sent_lens))
    burstiness = (sent_std - sent_mean) / (sent_std + sent_mean + 1e-6)

    # Word length stats
    w_lens = [len(w) for w in words] or [0]
    w_mean = float(np.mean(w_lens))
    w_std = float(np.std(w_lens))
    long_word_rate = float(np.mean([1.0 if l >= 8 else 0.0 for l in w_lens]))
    short_word_rate = float(np.mean([1.0 if l <= 3 else 0.0 for l in w_lens]))

    # Lexical richness
    w_counts = Counter(words_lower)
    ttr = len(w_counts) / n_words
    hapax_rate = sum(1 for c in w_counts.values() if c == 1) / n_words

    # Case & contraction & digit rates
    upper_rate = sum(1 for ch in s if ch.isupper()) / n_chars
    digit_rate = sum(1 for ch in s if ch.isdigit()) / n_chars
    contraction_rate = sum(1 for w in words if "'" in w) / n_words
    em_dash_spaced = s.count(" — ") / n_words
    em_dash_unspaced = (s.count("—") - s.count(" — ")) / n_words

    # Typography rates per 100 chars
    typo_feats = [s.count(ch) * 100.0 / n_chars for ch in _TYPO_CHARS]

    # Discourse marker rates per 100 words
    marker_feats = [w_counts.get(m, 0) * 100.0 / n_words for m in _DISCOURSE_MARKERS]

    base_feats = [
        math.log1p(n_chars),
        math.log1p(n_words),
        float(len(sents)),
        sent_mean,
        sent_std,
        sent_max,
        sent_min,
        burstiness,
        w_mean,
        w_std,
        long_word_rate,
        short_word_rate,
        ttr,
        hapax_rate,
        upper_rate,
        digit_rate,
        contraction_rate,
        em_dash_spaced,
        em_dash_unspaced,
        _char_entropy(s),
    ]
    return np.asarray(base_feats + typo_feats + marker_feats, dtype=np.float32)


class StylometryTransformer(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible stylometric feature extractor."""

    def fit(self, X: Iterable[str], y=None) -> "StylometryTransformer":
        return self

    def transform(self, X: Iterable[str]) -> np.ndarray:
        return np.vstack([extract_stylometry_vector(t) for t in X])
