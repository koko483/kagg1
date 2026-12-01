"""Full end-to-end smoke test on synthetic Name That LLM competition data."""

from __future__ import annotations

from pathlib import Path

from ntl_gm.data.synthetic import generate_synthetic_competition_data
from ntl_gm.inference.postprocess import run_grandmaster_postprocess
from ntl_gm.inference.prompt_cluster import cluster_test_passages
from ntl_gm.inference.submission import write_and_validate_submission
from ntl_gm.metrics import evaluate_predictions
from ntl_gm.pipelines.train_stylometry import run_stylometry_cv


def main() -> None:
    print("[1/5] Generating synthetic competition dataset (unseen test prompts)...")
    train_df, test_df, test_y_true = generate_synthetic_competition_data(
        n_train_prompts=25, n_test_prompts=10, seed=42
    )
    print(f"      train={len(train_df)} rows, test={len(test_df)} rows")

    print("[2/5] Running leak-free 5-fold Prompt-Grouped CV (4-View SVC + Sibling Specialists)...")
    cv_res = run_stylometry_cv(train_df, test_df=test_df, n_splits=5, seed=42)
    print(cv_res.report.summary_str())

    print("[3/5] Clustering unseen test passages into prompt groups...")
    cluster_ids = cluster_test_passages(test_df["text"].tolist(), distance_threshold=0.78)
    n_clusters = len(set(cluster_ids))
    print(f"      detected {n_clusters} prompt clusters")

    print("[4/5] Running Grandmaster Post-Processing (Twin Centering + Partial Sinkhorn + Hungarian)...")
    final_probs, final_preds = run_grandmaster_postprocess(
        member_probs=[cv_res.test_probs],
        weights=[1.0],
        cluster_ids=cluster_ids,
        twin_weight=0.35,
        sinkhorn_alpha=0.65,
        use_hungarian=True,
    )
    test_report = evaluate_predictions(test_y_true, final_preds, probs=final_probs)
    print("      --- Synthetic Test Report ---")
    print(test_report.summary_str())

    print("[5/5] Writing and strictly validating submission.parquet...")
    out_path = Path("artifacts/smoke_submission.parquet")
    sub = write_and_validate_submission(test_df["id"].tolist(), final_preds, output_path=out_path)
    print(f"      SUCCESS! Wrote {len(sub)} rows to {out_path} covering {sub['model'].nunique()}/18 classes.")


if __name__ == "__main__":
    main()
