"""Steps 5 & 6: Ranking dataset builder and LightGBM LambdaMART (with HistGB fallback)."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb  # type: ignore

    HAS_LIGHTGBM = True
except ImportError:
    lgb = None
    HAS_LIGHTGBM = False

from sklearn.ensemble import HistGradientBoostingRegressor

from recsys.candidates import AnnIndex, CandidateGenerator, CooccurrenceIndex, PopularityIndex
from recsys.config import (
    POSITIVE_TARGET_EVENTS,
    RANDOM_SEED,
    RANKER_LGB_PATH,
    RANKER_META_PATH,
    RANK_TRAIN_PARQUET,
    ensure_dirs,
)

FEATURE_COLUMNS = [
    "u_events",
    "u_score",
    "u_decayed_score",
    "u_views",
    "u_carts",
    "u_purchases",
    "u_aov",
    "u_recency_days",
    "i_events",
    "i_score",
    "i_decayed_score",
    "i_views",
    "i_carts",
    "i_purchases",
    "i_conv_rate",
    "i_atc_rate",
    "i_price",
    "i_price_bucket",
    "coocc_score",
    "ann_score",
    "pop_score",
    "fused_cand_score",
    "price_gap_to_aov",
    "cat_match",
    "brand_match",
]


class RankerModel:
    """Unified wrapper around LightGBM LambdaMART or HistGradientBoostingRegressor."""

    def __init__(self, backend: str, feature_cols: List[str], sk_model=None, lgb_path: Optional[Path] = None):
        self.backend = backend
        self.feature_cols = feature_cols
        self.sk_model = sk_model
        self.lgb_path = str(lgb_path) if lgb_path else None
        self._lgb_booster = None
        if backend == "lightgbm" and HAS_LIGHTGBM and lgb_path and Path(lgb_path).exists():
            self._lgb_booster = lgb.Booster(model_file=str(lgb_path))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if df.empty:
            return np.array([], dtype=float)
        X = df[self.feature_cols].astype(float).values
        if self.backend == "lightgbm":
            if self._lgb_booster is None and self.lgb_path and HAS_LIGHTGBM:
                self._lgb_booster = lgb.Booster(model_file=self.lgb_path)
            return np.asarray(self._lgb_booster.predict(X), dtype=float)
        return np.asarray(self.sk_model.predict(X), dtype=float)

    def save(self, meta_path: Path = RANKER_META_PATH) -> None:
        ensure_dirs()
        with open(meta_path, "wb") as f:
            pickle.dump(
                {
                    "backend": self.backend,
                    "feature_cols": self.feature_cols,
                    "sk_model": self.sk_model,
                    "lgb_path": self.lgb_path,
                },
                f,
            )

    @classmethod
    def load(cls, meta_path: Path = RANKER_META_PATH) -> "RankerModel":
        with open(meta_path, "rb") as f:
            data = pickle.load(f)
        return cls(
            backend=data["backend"],
            feature_cols=data["feature_cols"],
            sk_model=data["sk_model"],
            lgb_path=Path(data["lgb_path"]) if data.get("lgb_path") else None,
        )


def build_feature_matrix(
    pairs_df: pd.DataFrame,
    u_agg: pd.DataFrame,
    i_agg: pd.DataFrame,
) -> pd.DataFrame:
    """Shared feature assembly for both offline training and online serving."""
    df = pairs_df.copy()
    for col, default in [
        ("coocc_score", 0.0),
        ("ann_score", 0.0),
        ("pop_score", 0.0),
        ("fused_cand_score", 0.0),
    ]:
        if col not in df.columns:
            df[col] = default

    u_cols = [
        "user_id",
        "u_events",
        "u_score",
        "u_decayed_score",
        "u_views",
        "u_carts",
        "u_purchases",
        "u_aov",
        "u_recency_days",
        "u_top_category",
        "u_top_brand",
    ]
    i_cols = [
        "item_id",
        "i_events",
        "i_score",
        "i_decayed_score",
        "i_views",
        "i_carts",
        "i_purchases",
        "i_conv_rate",
        "i_atc_rate",
        "i_price",
        "i_price_bucket",
        "i_category",
        "i_brand",
    ]

    merged = df.merge(u_agg[u_cols], on="user_id", how="left").merge(i_agg[i_cols], on="item_id", how="left")

    numeric_defaults = {
        "u_events": 0.0,
        "u_score": 0.0,
        "u_decayed_score": 0.0,
        "u_views": 0.0,
        "u_carts": 0.0,
        "u_purchases": 0.0,
        "u_aov": 60.0,
        "u_recency_days": 30.0,
        "i_events": 0.0,
        "i_score": 0.0,
        "i_decayed_score": 0.0,
        "i_views": 0.0,
        "i_carts": 0.0,
        "i_purchases": 0.0,
        "i_conv_rate": 0.0,
        "i_atc_rate": 0.0,
        "i_price": 50.0,
        "i_price_bucket": 1.0,
    }
    for col, val in numeric_defaults.items():
        merged[col] = merged[col].fillna(val)

    merged["price_gap_to_aov"] = (
        (merged["i_price"] - merged["u_aov"]).abs() / np.maximum(merged["u_aov"], 1.0)
    )
    merged["cat_match"] = (
        merged["u_top_category"].notna() & (merged["u_top_category"] == merged["i_category"])
    ).astype(float)
    merged["brand_match"] = (
        merged["u_top_brand"].notna() & (merged["u_top_brand"] == merged["i_brand"])
    ).astype(float)

    return merged


def build_ranking_dataset(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    u_agg: pd.DataFrame,
    i_agg: pd.DataFrame,
    coocc: CooccurrenceIndex,
    ann: AnnIndex,
    pop: PopularityIndex,
    neg_per_user: int = 35,
    output_path: Path = RANK_TRAIN_PARQUET,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Create labeled user-item ranking pairs from validation carts/purchases + hard/random negatives."""
    ensure_dirs()
    rng = np.random.default_rng(seed)

    # Last interacted item per user in train window for candidate similarity features
    train_sorted = train_df.sort_values("ts")
    user_history = train_sorted.groupby("user_id")["item_id"].apply(list).to_dict()
    last_train_item: Dict[str, str] = {u: hist[-1] for u, hist in user_history.items() if hist}

    pos_df = val_df[val_df["event"].isin(POSITIVE_TARGET_EVENTS)].copy()
    # Graded relevance: purchase=2, cart=1
    pos_df["label"] = np.where(pos_df["event"] == "purchase", 2, 1)
    pos_df = pos_df.groupby(["user_id", "item_id"], as_index=False)["label"].max()

    all_items = i_agg["item_id"].values
    cat_to_items = i_agg.groupby("i_category")["item_id"].apply(list).to_dict()
    user_top_cat = dict(zip(u_agg["user_id"], u_agg["u_top_category"]))
    cand_gen = CandidateGenerator(
        coocc=coocc,
        ann=ann,
        pop=pop,
        user_history=user_history,
        user_top_cat=user_top_cat,
    )

    rows = []
    for uid, grp in pos_df.groupby("user_id"):
        seen = set(grp["item_id"].tolist())
        for row in grp.itertuples(index=False):
            rows.append((uid, row.item_id, int(row.label)))

        # Sample negatives from actual candidate pool + category/random negatives to match serving distribution
        neg_pool: List[str] = []
        pool_df = cand_gen.generate(user_id=uid, recent_item=last_train_item.get(uid), k=60, use_case="home")
        if not pool_df.empty:
            cand_negs = [x for x in pool_df["item_id"].tolist() if x not in seen]
            if cand_negs:
                n_cand = min(neg_per_user // 2, len(cand_negs))
                neg_pool.extend(rng.choice(cand_negs, size=n_cand, replace=False).tolist())

        top_cat = user_top_cat.get(uid)
        if top_cat and top_cat in cat_to_items and len(neg_pool) < neg_per_user:
            cat_candidates = [x for x in cat_to_items[top_cat] if x not in seen and x not in neg_pool]
            if cat_candidates:
                n_hard = min((neg_per_user - len(neg_pool)) // 2 + 1, len(cat_candidates))
                neg_pool.extend(rng.choice(cat_candidates, size=n_hard, replace=False).tolist())

        n_rand = neg_per_user - len(neg_pool)
        if n_rand > 0:
            rand_sample = rng.choice(all_items, size=min(len(all_items), n_rand * 3), replace=False)
            for iid in rand_sample:
                if iid not in seen and iid not in neg_pool:
                    neg_pool.append(str(iid))
                    if len(neg_pool) >= neg_per_user:
                        break

        for iid in neg_pool:
            rows.append((uid, iid, 0))

    pairs = pd.DataFrame(rows, columns=["user_id", "item_id", "label"])
    if pairs.empty:
        raise ValueError("Validation split produced zero positive cart/purchase pairs.")

    # Compute candidate scores relative to user's most recent training seed
    coocc_scores = []
    ann_scores = []
    pop_scores = []
    fused_scores = []
    for uid, iid in zip(pairs["user_id"], pairs["item_id"]):
        seed_item = last_train_item.get(uid)
        cs = coocc.pair_score(seed_item, iid) if seed_item else 0.0
        ans = ann.similarity(seed_item, iid) if seed_item else 0.0
        ps = pop.score_lookup.get(iid, 0.0)
        coocc_scores.append(cs)
        ann_scores.append(ans)
        pop_scores.append(ps)
        fused_scores.append(0.45 * cs + 0.35 * ans + 0.20 * ps)

    pairs["coocc_score"] = coocc_scores
    pairs["ann_score"] = ann_scores
    pairs["pop_score"] = pop_scores
    pairs["fused_cand_score"] = fused_scores

    feat_df = build_feature_matrix(pairs, u_agg, i_agg)
    keep_cols = ["user_id", "item_id", "label"] + FEATURE_COLUMNS
    feat_df = feat_df[keep_cols]
    feat_df.to_parquet(output_path, index=False)
    return feat_df


def train_ranker(
    rank_train_df: pd.DataFrame,
    lgb_path: Path = RANKER_LGB_PATH,
    meta_path: Path = RANKER_META_PATH,
) -> RankerModel:
    """Train LightGBM LambdaMART ranker (or HistGradientBoosting fallback) and save."""
    ensure_dirs()
    df = rank_train_df.sort_values("user_id").reset_index(drop=True)
    X = df[FEATURE_COLUMNS].astype(float)
    y = df["label"].astype(float).values

    if HAS_LIGHTGBM:
        qids = df["user_id"].astype("category").cat.codes.values
        group = pd.Series(qids).value_counts().sort_index().values
        dtrain = lgb.Dataset(X, label=df["label"].astype(int).values, group=group)
        params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [5, 10],
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_data_in_leaf": 20,
            "verbose": -1,
            "seed": RANDOM_SEED,
        }
        booster = lgb.train(params, dtrain, num_boost_round=250)
        booster.save_model(str(lgb_path))
        model = RankerModel(backend="lightgbm", feature_cols=FEATURE_COLUMNS, lgb_path=lgb_path)
    else:
        sk_model = HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.06,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            random_state=RANDOM_SEED,
        )
        # Scale graded labels (0, 1, 2) to [0, 1] relevance targets
        sk_model.fit(X.values, y / 2.0)
        model = RankerModel(backend="hist_gb", feature_cols=FEATURE_COLUMNS, sk_model=sk_model)

    model.save(meta_path)
    return model
