"""Step 7: FastAPI Online Recommendation Service with multi-source fusion, MMR, and exploration."""

from __future__ import annotations

import json
import pickle
import sqlite3
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from recsys.candidates import AnnIndex, CandidateGenerator, CooccurrenceIndex, PopularityIndex
from recsys.config import (
    ANN_MODEL_PATH,
    COOCC_MODEL_PATH,
    DEFAULT_EXPLORE_EPSILON,
    DEFAULT_MAX_PER_BRAND,
    DEFAULT_MAX_PER_CATEGORY,
    DEFAULT_MMR_LAMBDA,
    DEFAULT_TOP_K,
    EVAL_REPORT_PATH,
    EVENT_WEIGHTS,
    FEATURE_STORE_DB,
    FS_ITEMS_PARQUET,
    FS_USERS_PARQUET,
    ITEMS_CSV,
    POP_MODEL_PATH,
    RANKER_META_PATH,
    TRAIN_PARQUET,
    VALID_EVENTS,
)
from recsys.pipeline import run_all
from recsys.postprocess import ExplorationManager, apply_exploration, mmr_rerank
from recsys.ranker import RankerModel, build_feature_matrix


class EventRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    item_id: str = Field(..., min_length=1)
    event: str = Field(..., pattern="^(view|cart|purchase)$")


class RecommenderState:
    """Holds loaded catalog, feature store, candidate indexes, ranker, and live exploration state."""

    def __init__(self) -> None:
        self.loaded = False
        self.items_df: pd.DataFrame = pd.DataFrame()
        self.item_meta: Dict[str, Dict[str, object]] = {}
        self.u_agg: pd.DataFrame = pd.DataFrame()
        self.i_agg: pd.DataFrame = pd.DataFrame()
        self.coocc: Optional[CooccurrenceIndex] = None
        self.ann: Optional[AnnIndex] = None
        self.pop: Optional[PopularityIndex] = None
        self.ranker: Optional[RankerModel] = None
        self.user_history: Dict[str, List[str]] = {}
        self.user_top_cat: Dict[str, str] = {}
        self.exploration_mgr: Optional[ExplorationManager] = None
        self.eval_report: Dict[str, object] = {}

    def ensure_loaded(self) -> None:
        if self.loaded:
            return

        required = [
            ITEMS_CSV,
            FS_USERS_PARQUET,
            FS_ITEMS_PARQUET,
            COOCC_MODEL_PATH,
            ANN_MODEL_PATH,
            POP_MODEL_PATH,
            RANKER_META_PATH,
            EVAL_REPORT_PATH,
        ]
        if not all(p.exists() for p in required):
            run_all()

        self.items_df = pd.read_csv(ITEMS_CSV)
        self.u_agg = pd.read_parquet(FS_USERS_PARQUET)
        self.i_agg = pd.read_parquet(FS_ITEMS_PARQUET)

        with open(COOCC_MODEL_PATH, "rb") as f:
            self.coocc = pickle.load(f)
        with open(ANN_MODEL_PATH, "rb") as f:
            self.ann = pickle.load(f)
        with open(POP_MODEL_PATH, "rb") as f:
            self.pop = pickle.load(f)

        self.ranker = RankerModel.load(RANKER_META_PATH)
        with open(EVAL_REPORT_PATH, "r", encoding="utf-8") as f:
            self.eval_report = json.load(f)

        train_df = pd.read_parquet(TRAIN_PARQUET).sort_values("ts")
        self.user_history = train_df.groupby("user_id")["item_id"].apply(list).to_dict()
        self.user_top_cat = dict(zip(self.u_agg["user_id"], self.u_agg["u_top_category"]))

        merged_items = self.items_df.merge(
            self.i_agg[["item_id", "i_views", "i_carts", "i_purchases", "i_conv_rate"]],
            on="item_id",
            how="left",
        ).fillna(0)
        self.item_meta = {
            row["item_id"]: row for row in merged_items.to_dict(orient="records")
        }
        self.exploration_mgr = ExplorationManager(
            item_ids=self.items_df["item_id"].tolist(),
            fs_items_df=self.i_agg,
        )
        self.loaded = True


state = RecommenderState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    state.ensure_loaded()
    yield


app = FastAPI(
    title="E-Commerce Product Recommendation Engine",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _build_explanation(sources: List[str], use_case: str, is_cold_user: bool) -> str:
    if "explore" in sources:
        return "Discovery pick (exploration)"
    if use_case == "pdp":
        if "coocc" in sources and "ann" in sources:
            return "Frequently co-viewed & similar style"
        if "coocc" in sources:
            return "Customers also viewed"
        if "ann" in sources:
            return "Content-similar item"
    if use_case == "cart":
        if "coocc" in sources:
            return "Frequently bought together"
        return "Complementary cart pick"
    if use_case == "email":
        return "Because you recently viewed"
    if is_cold_user:
        return "Popular in category" if "cat_pop" in sources else "Trending best-seller"
    if "coocc" in sources:
        return "Matched to your browsing history"
    if "ann" in sources:
        return "Similar to items you liked"
    return "Popular pick for you"


@app.get("/health")
def health() -> dict:
    state.ensure_loaded()
    return {
        "status": "ok",
        "items": len(state.items_df),
        "users": len(state.u_agg),
        "ranker_backend": state.ranker.backend if state.ranker else "unknown",
        "ann_backend": state.ann.backend if state.ann else "unknown",
    }


@app.get("/recommend")
def recommend(
    user_id: str,
    recent_item: Optional[str] = None,
    k: int = Query(default=DEFAULT_TOP_K, ge=1, le=50),
    explore: float = Query(default=DEFAULT_EXPLORE_EPSILON, ge=0.0, le=1.0),
    explore_strategy: str = Query(default="epsilon", pattern="^(epsilon|thompson)$"),
    use_case: str = Query(default="home", pattern="^(home|pdp|cart|email)$"),
    cart_items: Optional[str] = None,
    category_hint: Optional[str] = None,
    mmr_lambda: float = Query(default=DEFAULT_MMR_LAMBDA, ge=0.1, le=1.0),
    max_per_category: int = Query(default=DEFAULT_MAX_PER_CATEGORY, ge=1, le=20),
    max_per_brand: int = Query(default=DEFAULT_MAX_PER_BRAND, ge=1, le=20),
) -> dict:
    state.ensure_loaded()
    t0 = time.perf_counter()

    seed_list: List[str] = []
    if cart_items:
        seed_list.extend([s.strip() for s in cart_items.split(",") if s.strip()])
    clean_recent = recent_item.strip() if recent_item else None
    if clean_recent and clean_recent not in state.item_meta:
        clean_recent = None

    is_cold_user = user_id not in state.user_history and user_id not in set(state.u_agg["user_id"])

    cand_gen = CandidateGenerator(
        coocc=state.coocc,
        ann=state.ann,
        pop=state.pop,
        user_history=state.user_history,
        user_top_cat=state.user_top_cat,
    )
    cands = cand_gen.generate(
        user_id=user_id,
        recent_item=clean_recent,
        seed_items=seed_list or None,
        category_hint=category_hint,
        k=200,
        use_case=use_case,
    )

    if cands.empty:
        return {
            "user_id": user_id,
            "use_case": use_case,
            "is_cold_user": is_cold_user,
            "t_ms": int((time.perf_counter() - t0) * 1000),
            "items": [],
        }

    # Optional category filter hint for cold-start landing context
    if category_hint and use_case == "home":
        in_cat = cands["item_id"].map(lambda iid: state.item_meta.get(iid, {}).get("category") == category_hint)
        if in_cat.any():
            cands.loc[in_cat, "fused_cand_score"] += 0.15

    cands["user_id"] = user_id
    feats = build_feature_matrix(cands, state.u_agg, state.i_agg)
    ml_scores = state.ranker.predict(feats)

    # Blend ML ranker score with use-case candidate relevance for PDP/Cart responsiveness
    if use_case in {"pdp", "cart"}:
        final_scores = 0.55 * ml_scores + 0.45 * cands["fused_cand_score"].values
    else:
        final_scores = 0.80 * ml_scores + 0.20 * cands["fused_cand_score"].values

    ranked = [
        (row.item_id, float(sc), list(row.sources))
        for row, sc in zip(cands.itertuples(index=False), final_scores)
    ]
    ranked.sort(key=lambda x: -x[1])

    # Diversity re-ranking via MMR + category/brand caps
    diversified = mmr_rerank(
        ranked_items=ranked,
        ann_index=state.ann,
        item_meta=state.item_meta,
        k=max(k * 2, k),
        mmr_lambda=mmr_lambda,
        max_per_category=max_per_category,
        max_per_brand=max_per_brand,
    )

    # Exploration (epsilon-greedy or Thompson Sampling)
    explored = apply_exploration(
        items=diversified,
        all_item_ids=state.items_df["item_id"].tolist(),
        explore=explore,
        strategy=explore_strategy,
        exploration_mgr=state.exploration_mgr,
        k=k,
    )

    out_items = []
    for iid, score, srcs in explored[:k]:
        meta = state.item_meta.get(iid, {})
        out_items.append(
            {
                "item_id": iid,
                "title": meta.get("title", iid),
                "category": meta.get("category", "General"),
                "brand": meta.get("brand", "Unknown"),
                "price": float(meta.get("price", 0.0)),
                "tags": meta.get("tags", ""),
                "score": round(float(score), 4),
                "sources": srcs,
                "explanation": _build_explanation(srcs, use_case, is_cold_user),
            }
        )

    return {
        "user_id": user_id,
        "use_case": use_case,
        "is_cold_user": is_cold_user,
        "explore_strategy": explore_strategy,
        "ranker_backend": state.ranker.backend,
        "ann_backend": state.ann.backend,
        "t_ms": max(1, int((time.perf_counter() - t0) * 1000)),
        "items": out_items,
    }


@app.post("/events")
def log_event(payload: EventRequest) -> dict:
    state.ensure_loaded()
    if payload.event not in VALID_EVENTS:
        raise HTTPException(status_code=400, detail=f"Unsupported event: {payload.event}")
    if payload.item_id not in state.item_meta:
        raise HTTPException(status_code=404, detail=f"Unknown item_id: {payload.item_id}")

    now_iso = datetime.now(timezone.utc).isoformat()

    # Update live user history & category affinity
    hist = state.user_history.setdefault(payload.user_id, [])
    hist.append(payload.item_id)
    if len(hist) > 50:
        del hist[:-50]

    item_cat = str(state.item_meta[payload.item_id].get("category", ""))
    if payload.user_id not in state.user_top_cat and item_cat:
        state.user_top_cat[payload.user_id] = item_cat

    # Update Thompson Sampling posterior
    if state.exploration_mgr is not None:
        state.exploration_mgr.record_outcome(payload.item_id, payload.event)

    # Update in-memory user & item feature rows for immediate serving feedback
    weight = EVENT_WEIGHTS[payload.event]
    u_mask = state.u_agg["user_id"] == payload.user_id
    if u_mask.any():
        state.u_agg.loc[u_mask, "u_events"] += 1
        state.u_agg.loc[u_mask, "u_score"] += weight
        state.u_agg.loc[u_mask, "u_decayed_score"] += weight
        state.u_agg.loc[u_mask, "u_recency_days"] = 0.0
    else:
        new_u = {
            "user_id": payload.user_id,
            "u_events": 1,
            "u_score": weight,
            "u_decayed_score": weight,
            "u_views": 1 if payload.event == "view" else 0,
            "u_carts": 1 if payload.event == "cart" else 0,
            "u_purchases": 1 if payload.event == "purchase" else 0,
            "u_aov": float(state.item_meta[payload.item_id].get("price", 50.0)),
            "u_avg_price_viewed": float(state.item_meta[payload.item_id].get("price", 50.0)),
            "u_recency_days": 0.0,
            "u_top_category": item_cat,
            "u_top_brand": str(state.item_meta[payload.item_id].get("brand", "")),
            "u_last_ts_iso": now_iso,
        }
        state.u_agg = pd.concat([state.u_agg, pd.DataFrame([new_u])], ignore_index=True)

    # Persist to SQLite live_events audit table
    with sqlite3.connect(FEATURE_STORE_DB) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS live_events (user_id TEXT, item_id TEXT, event TEXT, ts TEXT)"
        )
        conn.execute(
            "INSERT INTO live_events (user_id, item_id, event, ts) VALUES (?, ?, ?, ?)",
            (payload.user_id, payload.item_id, payload.event, now_iso),
        )

    return {
        "status": "recorded",
        "user_id": payload.user_id,
        "item_id": payload.item_id,
        "event": payload.event,
        "ts": now_iso,
    }


@app.get("/items")
def list_items(
    q: Optional[str] = None,
    category: Optional[str] = None,
    limit: int = Query(default=40, ge=1, le=250),
) -> dict:
    state.ensure_loaded()
    df = state.items_df
    if category and category != "All":
        df = df[df["category"] == category]
    if q:
        ql = q.lower()
        mask = (
            df["title"].str.lower().str.contains(ql, na=False)
            | df["tags"].str.lower().str.contains(ql, na=False)
            | df["item_id"].str.lower().str.contains(ql, na=False)
        )
        df = df[mask]
    categories = sorted(state.items_df["category"].unique().tolist())
    return {
        "categories": categories,
        "total": int(len(df)),
        "items": df.head(limit).to_dict(orient="records"),
    }


@app.get("/users")
def list_users(limit: int = Query(default=15, ge=1, le=100)) -> dict:
    state.ensure_loaded()
    sample = (
        state.u_agg.sort_values("u_score", ascending=False)
        .head(limit)[["user_id", "u_events", "u_score", "u_aov", "u_top_category", "u_top_brand"]]
        .to_dict(orient="records")
    )
    cold_user = {
        "user_id": "U_COLD_NEW",
        "u_events": 0,
        "u_score": 0.0,
        "u_aov": 0.0,
        "u_top_category": "Cold-Start (Unseen)",
        "u_top_brand": "None",
    }
    return {"users": [cold_user] + sample}


@app.get("/metrics")
def get_metrics() -> dict:
    state.ensure_loaded()
    return state.eval_report
