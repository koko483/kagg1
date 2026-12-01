"""4-View TF-IDF + Stylometry feature union (preserves stopwords & punctuation)."""

from __future__ import annotations

import re
from typing import Iterable

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, Normalizer, StandardScaler

from ntl_gm.features.stylometry import StylometryTransformer

_NON_PUNCT_RE = re.compile(r"[A-Za-z0-9]+")


def _extract_punct_skeleton(texts: Iterable[str]) -> list[str]:
    """Replace alphanumeric tokens with 'W' to isolate pure punctuation & rhythm patterns."""
    return [_NON_PUNCT_RE.sub("W", str(t)) for t in texts]


def build_multiview_features(
    max_word_features: int = 40000,
    max_char_features: int = 80000,
    max_char_wb_features: int = 50000,
    max_punct_features: int = 10000,
    style_weight: float = 0.25,
) -> FeatureUnion:
    """Build 4-view sparse TF-IDF + scaled dense stylometry FeatureUnion."""
    word_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        lowercase=False,
        token_pattern=r"(?u)\b\w+(?:'\w+)?\b",
        max_features=max_word_features,
        min_df=2,
    )
    char_vec = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        sublinear_tf=True,
        lowercase=False,
        max_features=max_char_features,
        min_df=2,
    )
    char_wb_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        sublinear_tf=True,
        lowercase=False,
        max_features=max_char_wb_features,
        min_df=2,
    )
    punct_pipe = Pipeline(
        [
            ("skeleton", FunctionTransformer(_extract_punct_skeleton, validate=False)),
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(2, 6),
                    sublinear_tf=True,
                    max_features=max_punct_features,
                    min_df=2,
                ),
            ),
        ]
    )
    style_pipe = Pipeline(
        [
            ("style", StylometryTransformer()),
            ("scale", StandardScaler()),
            ("norm", Normalizer(norm="l2")),
        ]
    )

    return FeatureUnion(
        transformer_list=[
            ("word", word_vec),
            ("char", char_vec),
            ("char_wb", char_wb_vec),
            ("punct", punct_pipe),
            ("style", style_pipe),
        ],
        transformer_weights={
            "word": 1.0,
            "char": 1.2,
            "char_wb": 1.0,
            "punct": 0.6,
            "style": style_weight,
        },
    )
