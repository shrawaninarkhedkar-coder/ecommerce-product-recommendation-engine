"""Step 7 & 10: Post-processing (MMR diversity, category/brand caps, long-tail uplift, exploration)."""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from recsys.candidates import AnnIndex
from recsys.config import (
    DEFAULT_EXPLORE_EPSILON,
    DEFAULT_MAX_PER_BRAND,
    DEFAULT_MAX_PER_CATEGORY,
    DEFAULT_MMR_LAMBDA,
    DEFAULT_TOP_K,
)


class ExplorationManager:
    """Manages epsilon-greedy and Thompson Sampling exploration posteriors."""

    def __init__(self, item_ids: List[str], fs_items_df: Optional[pd.DataFrame] = None) -> None:
        self.alpha: Dict[str, float] = {iid: 1.0 for iid in item_ids}
        self.beta: Dict[str, float] = {iid: 1.0 for iid in item_ids}

        if fs_items_df is not None and not fs_items_df.empty:
            for row in fs_items_df.itertuples(index=False):
                # Mild prior from historical conversions while keeping uncertainty high for cold items
                pos = float(getattr(row, "i_carts", 0.0)) + 2.0 * float(getattr(row, "i_purchases", 0.0))
                views = float(getattr(row, "i_views", 0.0))
                neg = max(0.0, views - pos)
                self.alpha[row.item_id] = 1.0 + min(pos, 20.0) * 0.25
                self.beta[row.item_id] = 1.0 + min(neg, 40.0) * 0.15

    def record_outcome(self, item_id: str, event: str) -> None:
        """Update Beta posterior on live interaction events."""
        if item_id not in self.alpha:
            self.alpha[item_id] = 1.0
            self.beta[item_id] = 1.0
        if event in {"cart", "purchase"}:
            self.alpha[item_id] += 1.0 if event == "cart" else 2.0
        elif event == "view":
            self.alpha[item_id] += 0.2
            self.beta[item_id] += 0.4

    def thompson_bonus(self, item_id: str, rng: np.random.Generator) -> float:
        a = self.alpha.get(item_id, 1.0)
        b = self.beta.get(item_id, 1.0)
        return float(rng.beta(a, b))


def mmr_rerank(
    ranked_items: List[Tuple[str, float, List[str]]],
    ann_index: AnnIndex,
    item_meta: Dict[str, Dict[str, object]],
    k: int = DEFAULT_TOP_K,
    mmr_lambda: float = DEFAULT_MMR_LAMBDA,
    max_per_category: int = DEFAULT_MAX_PER_CATEGORY,
    max_per_brand: int = DEFAULT_MAX_PER_BRAND,
    long_tail_weight: float = 0.05,
) -> List[Tuple[str, float, List[str]]]:
    """Maximal Marginal Relevance diversity re-ranking with category/brand caps and long-tail uplift."""
    if not ranked_items:
        return []

    scores = np.array([sc for _, sc, _ in ranked_items], dtype=float)
    s_min, s_max = float(scores.min()), float(scores.max())
    denom = (s_max - s_min) if (s_max - s_min) > 1e-9 else 1.0

    pool = []
    for iid, sc, srcs in ranked_items:
        norm_rel = (sc - s_min) / denom
        meta = item_meta.get(iid, {})
        views = float(meta.get("i_views", 0.0))
        # Subtle uplift for cold/long-tail items to mitigate popularity bias
        long_tail_boost = long_tail_weight / (1.0 + np.log1p(views))
        pool.append((iid, sc, norm_rel + long_tail_boost, srcs))

    selected: List[Tuple[str, float, List[str]]] = []
    selected_ids: List[str] = []
    cat_counts: Dict[str, int] = {}
    brand_counts: Dict[str, int] = {}
    remaining = list(pool)

    while remaining and len(selected) < k:
        best_idx = -1
        best_mmr = -1e18

        for idx, (iid, raw_sc, adj_rel, srcs) in enumerate(remaining):
            meta = item_meta.get(iid, {})
            cat = str(meta.get("category", "unknown"))
            brand = str(meta.get("brand", "unknown"))

            if cat_counts.get(cat, 0) >= max_per_category:
                continue
            if brand_counts.get(brand, 0) >= max_per_brand:
                continue

            if not selected_ids:
                max_sim = 0.0
            else:
                max_sim = max(ann_index.similarity(iid, sid) for sid in selected_ids)

            mmr_score = mmr_lambda * adj_rel - (1.0 - mmr_lambda) * max_sim
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = idx

        if best_idx == -1:
            break

        chosen_iid, chosen_raw_sc, _, chosen_srcs = remaining.pop(best_idx)
        meta = item_meta.get(chosen_iid, {})
        cat = str(meta.get("category", "unknown"))
        brand = str(meta.get("brand", "unknown"))
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
        brand_counts[brand] = brand_counts.get(brand, 0) + 1
        selected.append((chosen_iid, chosen_raw_sc, chosen_srcs))
        selected_ids.append(chosen_iid)

    return selected


def apply_exploration(
    items: List[Tuple[str, float, List[str]]],
    all_item_ids: List[str],
    explore: float = DEFAULT_EXPLORE_EPSILON,
    strategy: str = "epsilon",
    exploration_mgr: Optional[ExplorationManager] = None,
    k: int = DEFAULT_TOP_K,
    seed: Optional[int] = None,
) -> List[Tuple[str, float, List[str]]]:
    """Apply epsilon-greedy or Thompson Sampling exploration to ranked items."""
    if explore <= 0.0 or not items:
        return items[:k]

    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)

    if strategy == "thompson" and exploration_mgr is not None:
        rescored = []
        for iid, sc, srcs in items:
            bonus = exploration_mgr.thompson_bonus(iid, rng)
            new_srcs = list(srcs)
            if explore >= 0.15 and "explore" not in new_srcs and bonus > 0.55:
                new_srcs.append("explore")
            rescored.append((iid, float((1.0 - explore) * sc + explore * bonus), new_srcs))
        rescored.sort(key=lambda x: -x[1])
        return rescored[:k]

    # Default: epsilon-greedy tail/slot exploration
    out = list(items[:k])
    existing = {iid for iid, _, _ in out}
    unseen_pool = [iid for iid in all_item_ids if iid not in existing]

    if unseen_pool and py_rng.random() < explore:
        inject_id = py_rng.choice(unseen_pool)
        median_score = float(np.median([sc for _, sc, _ in out]))
        insert_pos = max(0, len(out) - 1)
        if len(out) >= k:
            out[insert_pos] = (inject_id, median_score, ["explore"])
        else:
            out.append((inject_id, median_score, ["explore"]))

    return out[:k]
