"""Step 2: Data contract validation and time-based train/val/test splitting."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd

from recsys.config import (
    DEFAULT_TRAIN_QUANTILE,
    EVENTS_CSV,
    ITEMS_CSV,
    TEST_PARQUET,
    TRAIN_PARQUET,
    VAL_PARQUET,
    VALID_EVENTS,
    ensure_dirs,
)

REQUIRED_EVENT_COLS = {"user_id", "item_id", "event", "ts"}
REQUIRED_ITEM_COLS = {"item_id", "title", "category", "brand", "price"}


def validate_contracts(events_df: pd.DataFrame, items_df: pd.DataFrame) -> None:
    """Validate schemas and value constraints for events and items."""
    missing_ev = REQUIRED_EVENT_COLS - set(events_df.columns)
    if missing_ev:
        raise ValueError(f"events missing required columns: {sorted(missing_ev)}")

    missing_it = REQUIRED_ITEM_COLS - set(items_df.columns)
    if missing_it:
        raise ValueError(f"items missing required columns: {sorted(missing_it)}")

    bad_events = set(events_df["event"].dropna().unique()) - VALID_EVENTS
    if bad_events:
        raise ValueError(f"Invalid event types found: {sorted(bad_events)}")

    if items_df["item_id"].duplicated().any():
        raise ValueError("Duplicate item_id values found in items catalog")

    if (items_df["price"] < 0).any():
        raise ValueError("Negative item prices found in catalog")


def ingest_and_split(
    events_path: Path = EVENTS_CSV,
    items_path: Path = ITEMS_CSV,
    train_path: Path = TRAIN_PARQUET,
    val_path: Path = VAL_PARQUET,
    test_path: Path = TEST_PARQUET,
    train_quantile: float = DEFAULT_TRAIN_QUANTILE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load CSVs, validate contracts, and time-split events into train/val/test Parquet."""
    ensure_dirs()
    events_df = pd.read_csv(events_path, parse_dates=["ts"])
    items_df = pd.read_csv(items_path)

    validate_contracts(events_df, items_df)

    # Filter any orphan item references to enforce referential integrity
    valid_items = set(items_df["item_id"])
    events_df = events_df[events_df["item_id"].isin(valid_items)].copy()
    events_df.sort_values("ts", inplace=True)

    cutoff_train = events_df["ts"].quantile(train_quantile)
    train_df = events_df[events_df["ts"] <= cutoff_train].copy()
    rest_df = events_df[events_df["ts"] > cutoff_train].copy()

    cutoff_val = rest_df["ts"].quantile(0.50)
    val_df = rest_df[rest_df["ts"] <= cutoff_val].copy()
    test_df = rest_df[rest_df["ts"] > cutoff_val].copy()

    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)
    test_df.to_parquet(test_path, index=False)

    return items_df, train_df, val_df, test_df
