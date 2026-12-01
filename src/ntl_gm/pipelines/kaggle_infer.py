"""Master Offline Kaggle Inference Script (2xT4, <9h, Internet Off -> submission.parquet)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from ntl_gm.constants import KAGGLE_TEST_PATH, KAGGLE_TRAIN_PATH, LABEL_TO_ID, SUBMISSION_FILENAME
from ntl_gm.inference.postprocess import TypographyGuard, run_grandmaster_postprocess
from ntl_gm.inference.prompt_cluster import cluster_test_passages
from ntl_gm.inference.submission import write_and_validate_submission
from ntl_gm.pipelines.train_stylometry import run_stylometry_cv


def run_kaggle_inference(
    train_csv: str = KAGGLE_TRAIN_PATH,
    test_csv: str = KAGGLE_TEST_PATH,
    neural_prob_paths: List[str] | None = None,
    neural_weights: List[float] | None = None,
    svc_weight: float = 0.15,
    output_path: str = SUBMISSION_FILENAME,
) -> pd.DataFrame:
    """Blend neural backbone test probabilities + 4-view SVC + Grandmaster post-processing."""
    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    # 1. Fast, high-diversity 4-View Stylometric SVC + Sibling Specialists
    svc_res = run_stylometry_cv(
        train_df,
        test_df=test_df,
        n_splits=5,
        seed=42,
        use_sibling_specialists=True,
        specialist_weight=0.15,
    )
    assert svc_res.test_probs is not None

    member_probs: List[np.ndarray] = [svc_res.test_probs]
    weights: List[float] = [svc_weight]

    # 2. Load precomputed neural backbone test probabilities (Qwen3-14B, Qwen2.5-14B, Qwen3-8B, DeBERTa)
    if neural_prob_paths:
        n_weights = neural_weights or [1.0 / len(neural_prob_paths)] * len(neural_prob_paths)
        for p_str, w in zip(neural_prob_paths, n_weights):
            p = Path(p_str)
            if p.exists():
                arr = np.load(p)
                if arr.shape[0] == len(test_df):
                    member_probs.append(arr)
                    weights.append(float(w))

    # 3. Data-driven Typography Guard + Test-time Prompt Clustering + Twin + Sinkhorn + Hungarian
    train_y = train_df["model"].map(LABEL_TO_ID).to_numpy(dtype=int)
    guard = TypographyGuard(zero_penalty=3.5).fit(train_df["text"].astype(str).tolist(), train_y)
    test_texts = test_df["text"].astype(str).tolist()
    guarded_members = [guard.apply(p, test_texts) for p in member_probs]

    cluster_ids = cluster_test_passages(test_texts, distance_threshold=0.91)
    _, final_preds = run_grandmaster_postprocess(
        member_probs=guarded_members,
        weights=weights,
        cluster_ids=cluster_ids,
        twin_weight=0.35,
        sinkhorn_alpha=0.65,
        use_hungarian=len(test_df) >= 18,
    )

    return write_and_validate_submission(
        test_ids=test_df["id"].tolist(),
        pred_ids=final_preds,
        output_path=output_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", default=KAGGLE_TRAIN_PATH)
    parser.add_argument("--test-csv", default=KAGGLE_TEST_PATH)
    parser.add_argument("--neural-probs", nargs="*", default=[])
    parser.add_argument("--neural-weights", nargs="*", type=float, default=[])
    parser.add_argument("--output", default=SUBMISSION_FILENAME)
    args = parser.parse_args()
    sub = run_kaggle_inference(
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        neural_prob_paths=args.neural_probs,
        neural_weights=args.neural_weights or None,
        output_path=args.output,
    )
    print(f"Wrote validated submission ({len(sub)} rows) -> {args.output}")
