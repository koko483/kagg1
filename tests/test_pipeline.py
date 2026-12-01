"""Comprehensive unit & integration tests for the Name That LLM Grandmaster system."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ntl_gm.constants import NUM_CLASSES, VALID_LABELS
from ntl_gm.data.domain_align import align_text_to_official_domain, prepare_external_pool
from ntl_gm.data.splits import make_prompt_grouped_folds
from ntl_gm.data.synthetic import generate_synthetic_competition_data
from ntl_gm.inference.postprocess import (
    apply_partial_sinkhorn,
    predict_with_hungarian_clusters,
    run_grandmaster_postprocess,
)
from ntl_gm.inference.prompt_cluster import cluster_test_passages
from ntl_gm.inference.submission import write_and_validate_submission
from ntl_gm.pipelines.train_stylometry import run_stylometry_cv


def test_exact_18_official_labels() -> None:
    assert NUM_CLASSES == 18
    assert len(set(VALID_LABELS)) == 18


def test_zero_prompt_leakage_in_folds() -> None:
    train_df, _, _ = generate_synthetic_competition_data(n_train_prompts=15, n_test_prompts=3, seed=7)
    _, _, splits = make_prompt_grouped_folds(train_df, n_splits=5, seed=7)
    prompts = train_df["prompt_id"].to_numpy()
    for tr_idx, va_idx in splits:
        assert set(prompts[tr_idx]).isdisjoint(set(prompts[va_idx]))


def test_domain_alignment_strips_markdown_and_newlines() -> None:
    raw = "## Heading\n**Bold** text with *italics*.\n- bullet one\n- bullet two\n"
    cleaned = align_text_to_official_domain(raw)
    assert "\n" not in cleaned
    assert "**" not in cleaned
    assert "##" not in cleaned


def test_prepare_external_pool_dedups_and_caps() -> None:
    rows = []
    for i in range(25):
        rows.append(
            {
                "model": "gpt-6-astra",
                "text": " ".join([f"word{i}_{j}" for j in range(60)]),
            }
        )
    ext_df = pd.DataFrame(rows)
    out = prepare_external_pool(ext_df, kish_ess_cap_per_model=10, seed=42)
    assert len(out) == 10


def test_partial_sinkhorn_and_hungarian_invariants() -> None:
    rng = np.random.default_rng(123)
    raw = rng.dirichlet(np.ones(NUM_CLASSES), size=36)
    balanced = apply_partial_sinkhorn(raw, alpha=0.8, n_iters=40)
    assert np.allclose(balanced.sum(axis=1), 1.0, atol=1e-5)

    cluster_ids = np.array([0] * 18 + [1] * 18)
    preds = predict_with_hungarian_clusters(balanced, cluster_ids, min_cluster_size=12, max_cluster_size=18)
    # Within each 18-item cluster, Hungarian guarantees all 18 classes appear exactly once
    assert len(set(preds[:18])) == 18
    assert len(set(preds[18:])) == 18


def test_end_to_end_pipeline_and_submission(tmp_path: Path) -> None:
    train_df, test_df, _ = generate_synthetic_competition_data(n_train_prompts=15, n_test_prompts=4, seed=11)
    cv_res = run_stylometry_cv(train_df, test_df=test_df, n_splits=5, seed=11)
    assert cv_res.report.balanced_accuracy > 0.5
    assert cv_res.test_probs is not None

    cluster_ids = cluster_test_passages(test_df["text"].tolist(), distance_threshold=0.78)
    _, preds = run_grandmaster_postprocess(
        member_probs=[cv_res.test_probs],
        weights=[1.0],
        cluster_ids=cluster_ids,
    )
    sub_path = tmp_path / "submission.parquet"
    sub = write_and_validate_submission(test_df["id"].tolist(), preds, output_path=sub_path)
    assert sub_path.exists()
    assert len(sub) == len(test_df)
    assert set(sub["model"]).issubset(set(VALID_LABELS))
