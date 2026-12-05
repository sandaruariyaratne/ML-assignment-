"""Feature definitions and the time-based split, shared by training and the app."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "sl_food_prices.csv"

# Time-based split (see notebooks/01_eda.ipynb, section 2: all ~35 markets report from June 2023)
FULL_PANEL_START = "2023-06-01"
VALID_START = "2024-07-01"
TEST_START = "2025-01-01"

CAT_FEATURES = ["commodity", "category", "unit", "market", "district", "province"]
NUM_FEATURES = [
    "month_num", "latitude", "longitude",
    "lkr_per_usd", "rain_mm", "rain_prev_month_mm", "rain_3m_mm", "temp_mean_c",
    "log_ref_price", "log_national_median_prev_month", "prev_month_missing",
    "market_premium", "market_momentum", "national_momentum",
]
FEATURES = CAT_FEATURES + NUM_FEATURES


def load() -> pd.DataFrame:
    return add_history(pd.read_csv(DATA, parse_dates=["date"]))


def add_history(df: pd.DataFrame) -> pd.DataFrame:
    """Add prices from two months earlier. Uses past months only, so there is no leakage."""
    key = ["market_id", "commodity"]
    p2 = df[key + ["date", "price_lkr"]].copy()
    p2["date"] = p2["date"] + pd.DateOffset(months=2)
    df = df.merge(p2.rename(columns={"price_lkr": "price_2m_ago"}), on=key + ["date"], how="left")
    nat = df.groupby(["commodity", "date"])["price_lkr"].median().reset_index()
    nat["date"] = nat["date"] + pd.DateOffset(months=2)
    return df.merge(nat.rename(columns={"price_lkr": "national_median_2m_ago"}),
                    on=["commodity", "date"], how="left")


def split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return the four time periods. 'older' is kept apart and only used in an experiment."""
    d = df["date"]
    return {
        "older": df[d < FULL_PANEL_START],
        "train": df[(d >= FULL_PANEL_START) & (d < VALID_START)],
        "valid": df[(d >= VALID_START) & (d < TEST_START)],
        "test": df[d >= TEST_START],
    }


def item_medians(train: pd.DataFrame) -> dict[str, float]:
    """Typical price of each item, from training data only (last-resort fallback)."""
    return train.groupby("commodity")["price_lkr"].median().to_dict()


def add_features(df: pd.DataFrame, medians: dict[str, float]) -> pd.DataFrame:
    """Add model features.

    The reference price is what a shopper would know before the month starts:
    last month's price in the same market, otherwise last month's national median
    for the item, otherwise the item's typical price in the training period.
    """
    out = df.copy()
    ref = out["price_prev_month"].fillna(out["national_median_prev_month"])
    ref = ref.fillna(out["commodity"].map(medians))
    out["ref_price"] = ref
    out["log_ref_price"] = np.log(ref)
    nat = out["national_median_prev_month"].fillna(ref)
    out["log_national_median_prev_month"] = np.log(nat)
    out["prev_month_missing"] = out["price_prev_month"].isna().astype(int)
    out["rain_3m_mm"] = out["rain_3m_mm"].fillna(out["rain_mm"] * 3)
    # How far this market sits above (+) or below (-) the national price last month
    out["market_premium"] = out["log_ref_price"] - out["log_national_median_prev_month"]
    # Recent trend: change between two months ago and last month (0 when unknown)
    out["market_momentum"] = np.log(out["price_prev_month"] / out["price_2m_ago"]).fillna(0)
    out["national_momentum"] = np.log(
        out["national_median_prev_month"] / out["national_median_2m_ago"]).fillna(0)
    return out


def target_log_change(df: pd.DataFrame) -> pd.Series:
    """Target: log of this month's price relative to the reference price."""
    return np.log(df["price_lkr"] / df["ref_price"])


def price_from_log_change(df: pd.DataFrame, pred: np.ndarray) -> np.ndarray:
    return df["ref_price"].to_numpy() * np.exp(pred)
