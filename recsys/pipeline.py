"""End-to-end training & evaluation pipeline runner."""

from __future__ import annotations

import json

from recsys.candidates import fit_and_save_candidates
from recsys.config import EVENTS_CSV, ITEMS_CSV, ensure_dirs
from recsys.data_gen import generate_and_save_sample_data
from recsys.evaluate import evaluate_pipeline
from recsys.feature_store import build_feature_store
from recsys.ingest import ingest_and_split
from recsys.ranker import build_ranking_dataset, train_ranker


def run_all(force_regen: bool = False) -> dict:
    """Execute Steps 2 through 9 end-to-end and return the evaluation report."""
    ensure_dirs()
    if force_regen or not ITEMS_CSV.exists() or not EVENTS_CSV.exists():
        print("[1/6] Generating synthetic catalog and interaction logs...")
        generate_and_save_sample_data()

    print("[2/6] Validating schemas and splitting train/val/test Parquets...")
    items_df, train_df, val_df, test_df = ingest_and_split()

    print("[3/6] Building Feature Store (Parquet + SQLite)...")
    u_agg, i_agg = build_feature_store(train_df, items_df)

    print("[4/6] Fitting Co-occurrence, TF-IDF ANN, and Popularity indexes...")
    coocc, ann, pop = fit_and_save_candidates(train_df, items_df, i_agg)

    print("[5/6] Building ranking dataset & training ML Ranker...")
    rank_train_df = build_ranking_dataset(train_df, val_df, u_agg, i_agg, coocc, ann, pop)
    ranker = train_ranker(rank_train_df)

    print("[6/6] Running offline evaluation & A/B bandit simulation...")
    report = evaluate_pipeline(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        u_agg=u_agg,
        i_agg=i_agg,
        coocc=coocc,
        ann=ann,
        pop=pop,
        ranker=ranker,
        k=10,
    )
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_all()
