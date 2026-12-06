"""Clean the WFP prices and join monthly weather, exchange rate and lag features.

Input : data/raw/wfp_food_prices_lka.csv, data/raw/weather_daily_by_market.csv
Output: data/processed/sl_food_prices.csv   (one row = one item, one market, one month)
        data/processed/weather_normals.csv  (usual rainfall and temperature per market and calendar month)
        reports/cleaning_summary.txt

Run from the project root:
    python src/build_dataset.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "sl_food_prices.csv"
NORMALS_OUT = ROOT / "data" / "processed" / "weather_normals.csv"
# "Normal" weather is averaged over years before any training data (which starts June 2023),
# so the test months never influence what counts as normal.
NORMALS_YEARS = (2004, 2022)
SUMMARY = ROOT / "reports" / "cleaning_summary.txt"

# A price more than this many times above or below the same item's median
# across all markets in the same month is treated as a data-entry error.
OUTLIER_RATIO = 4.0


def load_prices(log: list[str]) -> pd.DataFrame:
    df = pd.read_csv(RAW / "wfp_food_prices_lka.csv", skiprows=[1], parse_dates=["date"])
    log.append(f"raw rows: {len(df):,}")

    df = df[df["market"] != "National Average"]
    log.append(f"after dropping 'National Average' summary rows: {len(df):,}")

    df = df[df["pricetype"] == "Retail"]
    log.append(f"after keeping retail prices only: {len(df):,}")

    df = df[df["price"] > 0].copy()
    df["month"] = df["date"].dt.to_period("M")
    return df


def exchange_rate(df: pd.DataFrame) -> pd.Series:
    """LKR per USD for each month, as used by WFP for its usdprice column.

    usdprice is rounded to 2 decimals, so price/usdprice is noisy for cheap items.
    Dividing the month's summed prices by summed USD prices weights the
    expensive (precise) rows most.
    """
    g = df[df["usdprice"] > 0].groupby("month")
    return (g["price"].sum() / g["usdprice"].sum()).rename("lkr_per_usd")


def remove_outliers(df: pd.DataFrame, log: list[str]) -> pd.DataFrame:
    median = df.groupby(["commodity", "month"])["price"].transform("median")
    ratio = df["price"] / median
    bad = (ratio > OUTLIER_RATIO) | (ratio < 1 / OUTLIER_RATIO)
    log.append(f"outliers removed (> {OUTLIER_RATIO}x from that month's median): {bad.sum():,}")
    return df[~bad].copy()


def monthly_weather() -> pd.DataFrame:
    w = pd.read_csv(RAW / "weather_daily_by_market.csv", parse_dates=["time"])
    w["month"] = w["time"].dt.to_period("M")
    m = (
        w.groupby(["market_id", "month"])
        .agg(rain_mm=("precipitation_sum", "sum"), temp_mean_c=("temperature_2m_mean", "mean"))
        .reset_index()
        .sort_values(["market_id", "month"])
    )
    g = m.groupby("market_id")["rain_mm"]
    m["rain_prev_month_mm"] = g.shift(1)
    m["rain_3m_mm"] = g.transform(lambda s: s.rolling(3, min_periods=3).sum())
    return m


def weather_normals() -> pd.DataFrame:
    """Average monthly rainfall and temperature per market and calendar month, 2004-2022."""
    w = pd.read_csv(RAW / "weather_daily_by_market.csv", parse_dates=["time"])
    w = w[w["time"].dt.year.between(*NORMALS_YEARS)]
    w["year"], w["month_num"] = w["time"].dt.year, w["time"].dt.month
    monthly = (w.groupby(["market_id", "year", "month_num"])
               .agg(rain=("precipitation_sum", "sum"), temp=("temperature_2m_mean", "mean")).reset_index())
    normals = (monthly.groupby(["market_id", "month_num"])
               .agg(rain_normal_mm=("rain", "mean"), temp_normal_c=("temp", "mean")).reset_index())
    return normals.round(2)


def add_lags(df: pd.DataFrame) -> pd.DataFrame:
    """Previous-month prices: what a shopper or trader would know when predicting."""
    df = df.sort_values(["market_id", "commodity", "month"])
    prev = df[["market_id", "commodity", "month", "price"]].copy()
    prev["month"] = prev["month"] + 1
    df = df.merge(
        prev.rename(columns={"price": "price_prev_month"}),
        on=["market_id", "commodity", "month"],
        how="left",
    )
    nat = df.groupby(["commodity", "month"])["price"].median().reset_index()
    nat["month"] = nat["month"] + 1
    df = df.merge(
        nat.rename(columns={"price": "national_median_prev_month"}),
        on=["commodity", "month"],
        how="left",
    )
    return df


def main() -> None:
    log: list[str] = []
    df = load_prices(log)
    fx = exchange_rate(df)
    df = remove_outliers(df, log)

    df = df.merge(fx, left_on="month", right_index=True, how="left")
    df = df.merge(monthly_weather(), on=["market_id", "month"], how="left")
    df = add_lags(df)

    df["year"] = df["month"].dt.year
    df["month_num"] = df["month"].dt.month
    df["date"] = df["month"].dt.to_timestamp()

    cols = [
        "date", "year", "month_num",
        "province", "district", "market", "market_id", "latitude", "longitude",
        "category", "commodity", "unit",
        "price_lkr",
        "price_prev_month", "national_median_prev_month",
        "lkr_per_usd", "rain_mm", "rain_prev_month_mm", "rain_3m_mm", "temp_mean_c",
    ]
    df = df.rename(columns={"admin1": "province", "admin2": "district", "price": "price_lkr"})
    df = df[cols].sort_values(["date", "market", "commodity"]).reset_index(drop=True)
    for c in ["price_lkr", "price_prev_month", "national_median_prev_month",
              "lkr_per_usd", "rain_mm", "rain_prev_month_mm", "rain_3m_mm", "temp_mean_c"]:
        df[c] = df[c].round(2)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    normals = weather_normals()
    normals.to_csv(NORMALS_OUT, index=False)
    log.append(f"weather normals ({NORMALS_YEARS[0]}-{NORMALS_YEARS[1]}): {normals['market_id'].nunique()} markets x 12 months")

    log.append(f"final rows: {len(df):,}  columns: {df.shape[1]}")
    log.append(f"date range: {df['date'].min():%Y-%m} to {df['date'].max():%Y-%m}")
    log.append(f"markets: {df['market'].nunique()}  items: {df['commodity'].nunique()}")
    log.append("missing values per column:")
    log += [f"  {c}: {n:,}" for c, n in df.isna().sum().items() if n]
    SUMMARY.parent.mkdir(exist_ok=True)
    SUMMARY.write_text("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
