"""Step 4: Hybrid Candidate Generation (Co-occurrence + TF-IDF/FAISS ANN + Category Popularity)."""

from __future__ import annotations

import math
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    import faiss  # type: ignore

    HAS_FAISS = True
except ImportError:
    faiss = None
    HAS_FAISS = False

from recsys.config import (
    ANN_MODEL_PATH,
    COOCC_MODEL_PATH,
    DEFAULT_CANDIDATE_POOL,
    POP_MODEL_PATH,
    ensure_dirs,
)


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (mat / norms).astype(np.float32)


class CooccurrenceIndex:
    """Item-item co-occurrence built from time-ordered user sessions."""

    def __init__(self) -> None:
        self.co_scores: Dict[str, List[Tuple[str, float]]] = {}
        self.pair_lookup: Dict[Tuple[str, str], float] = {}

    def fit(self, train_df: pd.DataFrame, session_gap_hours: float = 4.0) -> "CooccurrenceIndex":
        df = train_df.copy()
        df["ts"] = pd.to_datetime(df["ts"])
        df.sort_values(["user_id", "ts"], inplace=True)

        co_counts: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        item_counts: Dict[str, float] = defaultdict(float)

        # Group by user and split into sessions when gap > session_gap_hours
        for _, grp in df.groupby("user_id", sort=False):
            prev_ts = None
            session_items: List[str] = []
            for row in grp.itertuples(index=False):
                if prev_ts is not None and (row.ts - prev_ts).total_seconds() > session_gap_hours * 3600:
                    self._accumulate_session(session_items, co_counts, item_counts)
                    session_items = []
                session_items.append(row.item_id)
                prev_ts = row.ts
            if session_items:
                self._accumulate_session(session_items, co_counts, item_counts)

        # Cosine-normalized co-occurrence so hyper-popular items do not dominate
        self.co_scores = {}
        self.pair_lookup = {}
        for a, neighbors in co_counts.items():
            scored = []
            ca = max(item_counts[a], 1.0)
            for b, cnt in neighbors.items():
                cb = max(item_counts[b], 1.0)
                norm_score = float(cnt / math.sqrt(ca * cb))
                scored.append((b, norm_score))
                self.pair_lookup[(a, b)] = norm_score
            scored.sort(key=lambda x: -x[1])
            self.co_scores[a] = scored
        return self

    @staticmethod
    def _accumulate_session(
        items: List[str],
        co_counts: Dict[str, Dict[str, float]],
        item_counts: Dict[str, float],
    ) -> None:
        uniq = list(dict.fromkeys(items))
        for iid in uniq:
            item_counts[iid] += 1.0
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                a, b = uniq[i], uniq[j]
                co_counts[a][b] += 1.0
                co_counts[b][a] += 1.0

    def top_similar(self, item_id: str, k: int = 50) -> List[Tuple[str, float]]:
        return self.co_scores.get(item_id, [])[:k]

    def pair_score(self, item_a: str, item_b: str) -> float:
        return self.pair_lookup.get((item_a, item_b), 0.0)


class AnnIndex:
    """TF-IDF + FAISS (or normalized NumPy inner-product fallback) ANN item similarity."""

    def __init__(self) -> None:
        self.item_ids: List[str] = []
        self.id_to_idx: Dict[str, int] = {}
        self.embeddings: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.backend: str = "numpy_ip"
        self._faiss_index = None

    def fit(self, items_df: pd.DataFrame) -> "AnnIndex":
        text_series = (
            items_df["title"].fillna("")
            + " "
            + items_df["category"].fillna("")
            + " "
            + items_df["brand"].fillna("")
            + " "
            + items_df["tags"].fillna("")
            + " "
            + items_df["desc_text"].fillna("")
        )
        vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=1)
        mat = vectorizer.fit_transform(text_series).toarray().astype(np.float32)
        self.embeddings = _normalize_rows(mat)
        self.item_ids = items_df["item_id"].tolist()
        self.id_to_idx = {iid: idx for idx, iid in enumerate(self.item_ids)}
        self._build_index()
        return self

    def _build_index(self) -> None:
        if HAS_FAISS and len(self.embeddings) > 0:
            index = faiss.IndexFlatIP(self.embeddings.shape[1])
            index.add(self.embeddings)
            self._faiss_index = index
            self.backend = "faiss_ip"
        else:
            self._faiss_index = None
            self.backend = "numpy_ip"

    def ann_similar(self, item_id: str, k: int = 50) -> List[Tuple[str, float]]:
        if item_id not in self.id_to_idx:
            return []
        idx = self.id_to_idx[item_id]
        query = self.embeddings[idx : idx + 1]
        top_n = min(k + 1, len(self.item_ids))

        if self._faiss_index is not None:
            dists, indices = self._faiss_index.search(query, top_n)
            pairs = zip(indices[0].tolist(), dists[0].tolist())
        else:
            sims = (self.embeddings @ query.T).ravel()
            top_indices = np.argsort(-sims)[:top_n]
            pairs = ((int(i), float(sims[i])) for i in top_indices)

        out: List[Tuple[str, float]] = []
        for cand_idx, score in pairs:
            cid = self.item_ids[cand_idx]
            if cid != item_id:
                out.append((cid, max(0.0, float(score))))
            if len(out) >= k:
                break
        return out

    def similarity(self, item_a: str, item_b: str) -> float:
        ia = self.id_to_idx.get(item_a)
        ib = self.id_to_idx.get(item_b)
        if ia is None or ib is None:
            return 0.0
        return max(0.0, float(np.dot(self.embeddings[ia], self.embeddings[ib])))

    def __getstate__(self):
        # FAISS C++ index cannot always be pickled cleanly across environments; rebuild on load
        return {
            "item_ids": self.item_ids,
            "id_to_idx": self.id_to_idx,
            "embeddings": self.embeddings,
        }

    def __setstate__(self, state):
        self.item_ids = state["item_ids"]
        self.id_to_idx = state["id_to_idx"]
        self.embeddings = state["embeddings"]
        self._build_index()


class PopularityIndex:
    """Global and per-category popularity fallback for cold-start users and items."""

    def __init__(self) -> None:
        self.global_top: List[Tuple[str, float]] = []
        self.category_top: Dict[str, List[Tuple[str, float]]] = {}
        self.score_lookup: Dict[str, float] = {}

    def fit(self, fs_items_df: pd.DataFrame) -> "PopularityIndex":
        df = fs_items_df.copy()
        max_score = max(float(df["i_decayed_score"].max()), 1.0)
        df["pop_norm"] = df["i_decayed_score"] / max_score
        df.sort_values(["pop_norm", "i_conv_rate"], ascending=[False, False], inplace=True)

        self.global_top = list(zip(df["item_id"], df["pop_norm"].astype(float)))
        self.score_lookup = dict(self.global_top)
        self.category_top = {}
        for cat, grp in df.groupby("i_category"):
            self.category_top[str(cat)] = list(zip(grp["item_id"], grp["pop_norm"].astype(float)))
        return self

    def top_global(self, k: int = 100) -> List[Tuple[str, float]]:
        return self.global_top[:k]

    def top_by_category(self, category: str, k: int = 50) -> List[Tuple[str, float]]:
        return self.category_top.get(category, self.global_top)[:k]


class CandidateGenerator:
    """Multi-source candidate generator combining Co-occurrence, ANN, and Popularity."""

    def __init__(
        self,
        coocc: CooccurrenceIndex,
        ann: AnnIndex,
        pop: PopularityIndex,
        user_history: Optional[Dict[str, List[str]]] = None,
        user_top_cat: Optional[Dict[str, str]] = None,
    ) -> None:
        self.coocc = coocc
        self.ann = ann
        self.pop = pop
        self.user_history = user_history or {}
        self.user_top_cat = user_top_cat or {}

    def generate(
        self,
        user_id: str,
        recent_item: Optional[str] = None,
        seed_items: Optional[List[str]] = None,
        category_hint: Optional[str] = None,
        k: int = DEFAULT_CANDIDATE_POOL,
        use_case: str = "home",
    ) -> pd.DataFrame:
        """Generate deduplicated candidates with per-source scores and attribution."""
        seeds: List[str] = []
        if seed_items:
            seeds.extend([s for s in seed_items if s])
        if recent_item and recent_item not in seeds:
            seeds.insert(0, recent_item)
        if not seeds and user_id in self.user_history:
            # Use up to 3 most recent user interactions as implicit seeds
            seeds = list(reversed(self.user_history[user_id][-3:]))

        cand_map: Dict[str, Dict[str, object]] = {}

        def _ensure(iid: str) -> Dict[str, object]:
            if iid not in cand_map:
                cand_map[iid] = {
                    "item_id": iid,
                    "coocc_score": 0.0,
                    "ann_score": 0.0,
                    "pop_score": self.pop.score_lookup.get(iid, 0.0),
                    "sources": set(),
                }
            return cand_map[iid]

        # Source 1 & 2: Co-occurrence and ANN from seeds
        for idx, seed in enumerate(seeds[:4]):
            decay = 1.0 / (1.0 + 0.35 * idx)
            for iid, sc in self.coocc.top_similar(seed, k=80):
                rec = _ensure(iid)
                rec["coocc_score"] = max(float(rec["coocc_score"]), sc * decay)
                rec["sources"].add("coocc")
            for iid, sc in self.ann.ann_similar(seed, k=80):
                rec = _ensure(iid)
                rec["ann_score"] = max(float(rec["ann_score"]), sc * decay)
                rec["sources"].add("ann")

        # Source 3: Category popularity (user's top category or landing referrer hint)
        cat = category_hint or self.user_top_cat.get(user_id)
        if cat:
            for iid, sc in self.pop.top_by_category(cat, k=60):
                rec = _ensure(iid)
                rec["pop_score"] = max(float(rec["pop_score"]), sc)
                rec["sources"].add("cat_pop")

        # Source 4: Global popularity fallback (essential for cold-start)
        for iid, sc in self.pop.top_global(k=100):
            rec = _ensure(iid)
            rec["pop_score"] = max(float(rec["pop_score"]), sc)
            rec["sources"].add("pop")

        # Exclude the exact seed item(s) for PDP/Cart cross-sell
        if use_case in {"pdp", "cart"} and seeds:
            seed_set = set(seeds)
            for s in seed_set:
                cand_map.pop(s, None)

        rows = []
        for rec in cand_map.values():
            fused = (
                0.45 * float(rec["coocc_score"])
                + 0.35 * float(rec["ann_score"])
                + 0.20 * float(rec["pop_score"])
            )
            rows.append(
                {
                    "item_id": rec["item_id"],
                    "coocc_score": float(rec["coocc_score"]),
                    "ann_score": float(rec["ann_score"]),
                    "pop_score": float(rec["pop_score"]),
                    "fused_cand_score": fused,
                    "sources": sorted(rec["sources"]),
                }
            )

        df = pd.DataFrame(rows)
        if df.empty:
            return pd.DataFrame(
                columns=["item_id", "coocc_score", "ann_score", "pop_score", "fused_cand_score", "sources"]
            )
        df.sort_values("fused_cand_score", ascending=False, inplace=True)
        return df.head(k).reset_index(drop=True)


def fit_and_save_candidates(
    train_df: pd.DataFrame,
    items_df: pd.DataFrame,
    fs_items_df: pd.DataFrame,
    coocc_path: Path = COOCC_MODEL_PATH,
    ann_path: Path = ANN_MODEL_PATH,
    pop_path: Path = POP_MODEL_PATH,
) -> Tuple[CooccurrenceIndex, AnnIndex, PopularityIndex]:
    """Fit and persist all three candidate indexes."""
    ensure_dirs()
    coocc = CooccurrenceIndex().fit(train_df)
    ann = AnnIndex().fit(items_df)
    pop = PopularityIndex().fit(fs_items_df)

    with open(coocc_path, "wb") as f:
        pickle.dump(coocc, f)
    with open(ann_path, "wb") as f:
        pickle.dump(ann, f)
    with open(pop_path, "wb") as f:
        pickle.dump(pop, f)

    return coocc, ann, pop
