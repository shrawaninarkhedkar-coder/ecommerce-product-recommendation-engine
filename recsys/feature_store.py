"""Step 3: Implicit feedback transformation and user/item Feature Store."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from recsys.config import (
    EVENT_WEIGHTS,
    FEATURE_STORE_DB,
    FS_ITEMS_PARQUET,
    FS_USERS_PARQUET,
    ensure_dirs,
)


def _price_bucket(price: float) -> int:
    if price < 30:
        return 0
    if price < 75:
        return 1
    if price < 150:
        return 2
    return 3


def build_feature_store(
    train_df: pd.DataFrame,
    items_df: pd.DataFrame,
    fs_users_path: Path = FS_USERS_PARQUET,
    fs_items_path: Path = FS_ITEMS_PARQUET,
    sqlite_path: Path = FEATURE_STORE_DB,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute implicit user/item aggregates and persist to Parquet + SQLite."""
    ensure_dirs()
    df = train_df.copy()
    df["ts"] = pd.to_datetime(df["ts"])
    df["weight"] = df["event"].map(EVENT_WEIGHTS).fillna(1.0)

    ref_ts = df["ts"].max()
    age_days = (ref_ts - df["ts"]).dt.total_seconds() / 86400.0
    df["decayed_score"] = df["weight"] * np.exp(-age_days / 14.0)

    df = df.merge(
        items_df[["item_id", "category", "brand", "price"]],
        on="item_id",
        how="left",
    )

    df["is_view"] = (df["event"] == "view").astype(int)
    df["is_cart"] = (df["event"] == "cart").astype(int)
    df["is_purchase"] = (df["event"] == "purchase").astype(int)
    df["purchase_value"] = np.where(df["is_purchase"] == 1, df["price"].fillna(0.0), np.nan)

    # User aggregates
    u_agg = (
        df.groupby("user_id")
        .agg(
            u_events=("event", "count"),
            u_score=("weight", "sum"),
            u_decayed_score=("decayed_score", "sum"),
            u_views=("is_view", "sum"),
            u_carts=("is_cart", "sum"),
            u_purchases=("is_purchase", "sum"),
            u_aov=("purchase_value", "mean"),
            u_avg_price_viewed=("price", "mean"),
            u_last_ts=("ts", "max"),
        )
        .reset_index()
    )
    u_agg["u_aov"] = u_agg["u_aov"].fillna(u_agg["u_avg_price_viewed"]).fillna(50.0)
    u_agg["u_recency_days"] = (ref_ts - u_agg["u_last_ts"]).dt.total_seconds() / 86400.0

    # User's top category & brand by implicit weight
    u_cat = (
        df.groupby(["user_id", "category"])["decayed_score"]
        .sum()
        .reset_index()
        .sort_values(["user_id", "decayed_score"], ascending=[True, False])
        .drop_duplicates("user_id")
        .rename(columns={"category": "u_top_category"})[["user_id", "u_top_category"]]
    )
    u_brand = (
        df.groupby(["user_id", "brand"])["decayed_score"]
        .sum()
        .reset_index()
        .sort_values(["user_id", "decayed_score"], ascending=[True, False])
        .drop_duplicates("user_id")
        .rename(columns={"brand": "u_top_brand"})[["user_id", "u_top_brand"]]
    )
    u_agg = u_agg.merge(u_cat, on="user_id", how="left").merge(u_brand, on="user_id", how="left")
    u_agg["u_last_ts_iso"] = u_agg["u_last_ts"].astype(str)
    u_agg.drop(columns=["u_last_ts"], inplace=True)

    # Item aggregates (include all catalog items, even cold-start ones with 0 train events)
    i_stats = (
        df.groupby("item_id")
        .agg(
            i_events=("event", "count"),
            i_score=("weight", "sum"),
            i_decayed_score=("decayed_score", "sum"),
            i_views=("is_view", "sum"),
            i_carts=("is_cart", "sum"),
            i_purchases=("is_purchase", "sum"),
        )
        .reset_index()
    )

    i_agg = items_df[["item_id", "category", "brand", "price"]].merge(i_stats, on="item_id", how="left")
    for col in ["i_events", "i_score", "i_decayed_score", "i_views", "i_carts", "i_purchases"]:
        i_agg[col] = i_agg[col].fillna(0.0)

    i_agg["i_conv_rate"] = i_agg["i_purchases"] / np.maximum(i_agg["i_views"], 1.0)
    i_agg["i_atc_rate"] = i_agg["i_carts"] / np.maximum(i_agg["i_views"], 1.0)
    i_agg["i_price_bucket"] = i_agg["price"].apply(_price_bucket)
    i_agg.rename(
        columns={"category": "i_category", "brand": "i_brand", "price": "i_price"},
        inplace=True,
    )

    u_agg.to_parquet(fs_users_path, index=False)
    i_agg.to_parquet(fs_items_path, index=False)

    # Save snapshot to SQLite for lightweight production-style serving lookup
    with sqlite3.connect(sqlite_path) as conn:
        u_agg.to_sql("fs_users", conn, if_exists="replace", index=False)
        i_agg.to_sql("fs_items", conn, if_exists="replace", index=False)
        items_df.to_sql("items", conn, if_exists="replace", index=False)

    return u_agg, i_agg
