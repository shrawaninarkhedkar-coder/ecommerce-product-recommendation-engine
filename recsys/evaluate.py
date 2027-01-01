"""Step 9: Offline Evaluation (Recall@K, Precision@K, MAP@K, NDCG@K) and A/B Bandit Simulator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import pandas as pd

from recsys.candidates import AnnIndex, CandidateGenerator, CooccurrenceIndex, PopularityIndex
from recsys.config import EVAL_REPORT_PATH, POSITIVE_TARGET_EVENTS, RANDOM_SEED, ensure_dirs
from recsys.ranker import RankerModel, build_feature_matrix


def eval_lists(preds: Dict[str, List[str]], ground_truth: Dict[str, Set[str]], k: int = 10) -> Dict[str, float]:
    """Compute Recall@K, Precision@K, MAP@K, and NDCG@K over users with ground truth items."""
    recalls: List[float] = []
    precisions: List[float] = []
    aps: List[float] = []
    ndcgs: List[float] = []

    for uid, items in preds.items():
        truth = ground_truth.get(uid, set())
        if not truth:
            continue

        top = items[:k]
        hits = 0
        precision_sum = 0.0
        dcg = 0.0

        for rank_idx, iid in enumerate(top):
            if iid in truth:
                hits += 1
                precision_sum += hits / (rank_idx + 1)
                dcg += 1.0 / np.log2(rank_idx + 2)

        idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(truth), k)))
        recalls.append(hits / max(1, len(truth)))
        precisions.append(hits / max(1, k))
        aps.append(precision_sum / max(1, min(len(truth), k)))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    if not recalls:
        return {"recall@K": 0.0, "precision@K": 0.0, "map@K": 0.0, "ndcg@K": 0.0, "users_evaluated": 0}

    return {
        "recall@K": round(float(np.mean(recalls)), 4),
        "precision@K": round(float(np.mean(precisions)), 4),
        "map@K": round(float(np.mean(aps)), 4),
        "ndcg@K": round(float(np.mean(ndcgs)), 4),
        "users_evaluated": len(recalls),
    }


def simulate_bandit_ab(
    n_arms: int = 20,
    n_rounds: int = 1200,
    epsilon: float = 0.10,
    seed: int = RANDOM_SEED,
) -> Dict[str, object]:
    """Simulate Greedy vs Epsilon-Greedy vs Thompson Sampling online CTR/ATC dynamics."""
    rng = np.random.default_rng(seed)
    # True latent CTR per item arm (including hidden high-performing cold-start items)
    true_ctrs = rng.beta(2.0, 12.0, size=n_arms)
    # Force one initially untested arm to have high true CTR to illustrate cold-start discovery
    true_ctrs[-1] = max(float(true_ctrs.max()) + 0.05, 0.32)
    true_ctrs[-1] = min(true_ctrs[-1], 0.45)

    def _run_policy(policy: str) -> Dict[str, object]:
        pulls = np.zeros(n_arms, dtype=float)
        rewards = np.zeros(n_arms, dtype=float)
        # Greedy starts slightly biased toward suboptimal early winner (arm 0)
        if policy == "greedy":
            pulls[0] = 3.0
            rewards[0] = 1.0

        cum_clicks = 0.0
        curve = []
        for t in range(1, n_rounds + 1):
            if policy == "greedy":
                est = np.divide(rewards, np.maximum(pulls, 1.0))
                arm = int(np.argmax(est))
            elif policy == "epsilon_greedy":
                if rng.random() < epsilon:
                    arm = int(rng.integers(0, n_arms))
                else:
                    est = np.divide(rewards, np.maximum(pulls, 1.0))
                    arm = int(np.argmax(est))
            else:  # thompson
                samples = rng.beta(1.0 + rewards, 1.0 + np.maximum(0.0, pulls - rewards))
                arm = int(np.argmax(samples))

            click = 1.0 if rng.random() < true_ctrs[arm] else 0.0
            pulls[arm] += 1.0
            rewards[arm] += click
            cum_clicks += click

            if t % 100 == 0:
                curve.append({"round": t, "ctr": round(cum_clicks / t, 4)})

        return {
            "final_ctr": round(cum_clicks / n_rounds, 4),
            "total_clicks": int(cum_clicks),
            "best_arm_share": round(float(pulls[int(np.argmax(true_ctrs))] / n_rounds), 4),
            "curve": curve,
        }

    return {
        "n_arms": n_arms,
        "n_rounds": n_rounds,
        "oracle_best_ctr": round(float(true_ctrs.max()), 4),
        "greedy": _run_policy("greedy"),
        "epsilon_greedy": _run_policy("epsilon_greedy"),
        "thompson_sampling": _run_policy("thompson"),
    }


def evaluate_pipeline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    u_agg: pd.DataFrame,
    i_agg: pd.DataFrame,
    coocc: CooccurrenceIndex,
    ann: AnnIndex,
    pop: PopularityIndex,
    ranker: RankerModel,
    k: int = 10,
    output_path: Path = EVAL_REPORT_PATH,
) -> Dict[str, object]:
    """Run offline evaluation across models on test split + A/B bandit simulation."""
    ensure_dirs()
    history_df = pd.concat([train_df, val_df], ignore_index=True).sort_values("ts")
    user_history = history_df.groupby("user_id")["item_id"].apply(list).to_dict()
    user_top_cat = dict(zip(u_agg["user_id"], u_agg["u_top_category"]))

    gt = (
        test_df[test_df["event"].isin(POSITIVE_TARGET_EVENTS)]
        .groupby("user_id")["item_id"]
        .apply(set)
        .to_dict()
    )

    cand_gen = CandidateGenerator(
        coocc=coocc,
        ann=ann,
        pop=pop,
        user_history=user_history,
        user_top_cat=user_top_cat,
    )

    pop_preds: Dict[str, List[str]] = {}
    coocc_preds: Dict[str, List[str]] = {}
    ann_preds: Dict[str, List[str]] = {}
    ranker_preds: Dict[str, List[str]] = {}

    global_pop_list = [iid for iid, _ in pop.top_global(k)]

    for uid in gt.keys():
        hist = user_history.get(uid, [])
        recent = hist[-1] if hist else None

        pop_preds[uid] = global_pop_list
        coocc_preds[uid] = [iid for iid, _ in coocc.top_similar(recent, k)] if recent else global_pop_list
        ann_preds[uid] = [iid for iid, _ in ann.ann_similar(recent, k)] if recent else global_pop_list

        cands = cand_gen.generate(user_id=uid, recent_item=recent, k=150, use_case="home")
        if cands.empty:
            ranker_preds[uid] = global_pop_list
            continue

        cands["user_id"] = uid
        feats = build_feature_matrix(cands, u_agg, i_agg)
        ml_scores = ranker.predict(feats)
        scores = 0.70 * ml_scores + 0.30 * cands["fused_cand_score"].values
        order = np.argsort(-scores)
        ranker_preds[uid] = cands.iloc[order]["item_id"].tolist()[:k]

    report = {
        "k": k,
        "ranker_backend": ranker.backend,
        "ann_backend": ann.backend,
        "offline_metrics": {
            "popularity_baseline": eval_lists(pop_preds, gt, k=k),
            "cooccurrence_only": eval_lists(coocc_preds, gt, k=k),
            "tfidf_ann_only": eval_lists(ann_preds, gt, k=k),
            "hybrid_ml_ranker": eval_lists(ranker_preds, gt, k=k),
        },
        "ab_bandit_simulation": simulate_bandit_ab(),
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report
