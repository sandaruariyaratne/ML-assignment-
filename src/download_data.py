"""Download the raw data used in this project.

1. WFP food prices for Sri Lanka (HDX, licence CC BY-IGO)
   https://data.humdata.org/dataset/wfp-food-prices-for-sri-lanka
2. Daily weather for every WFP market location from the Open-Meteo
   historical weather API (licence CC BY 4.0) https://open-meteo.com/

Run from the project root:
    python src/download_data.py
"""

from pathlib import Path
import time

import pandas as pd
import requests

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

WFP_PRICES_URL = (
    "https://data.humdata.org/dataset/0298c598-d312-4771-b564-f4ac4d831f05/"
    "resource/3638f0d6-9969-48cf-a919-1d879d037ec6/download/wfp_food_prices_lka.csv"
)
WFP_MARKETS_URL = (
    "https://data.humdata.org/dataset/0298c598-d312-4771-b564-f4ac4d831f05/"
    "resource/7ba4fb0d-d941-4108-838f-c2d9478a5328/download/wfp_markets_lka.csv"
)
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_START = "2003-12-01"  # one month early so "previous month" weather exists


def download(url: str, dest: Path) -> None:
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    print(f"saved {dest.relative_to(RAW.parents[1])} ({len(resp.content):,} bytes)")


def download_weather(prices_csv: Path, dest: Path) -> None:
    prices = pd.read_csv(prices_csv, skiprows=[1])  # row 1 holds HXL tags
    end_date = pd.to_datetime(prices["date"]).max() + pd.offsets.MonthEnd(0)
    markets = (
        prices[["market_id", "market", "latitude", "longitude"]]
        .dropna(subset=["latitude", "longitude"])  # skips the "National Average" row
        .drop_duplicates("market_id")
        .sort_values("market_id")
    )
    cache = RAW / "weather_cache"
    cache.mkdir(exist_ok=True)
    frames = []
    for i, m in enumerate(markets.itertuples(index=False), 1):
        cached = cache / f"{m.market_id}.csv"
        if cached.exists() and cached.stat().st_size > 0:  # lets an interrupted run resume
            frames.append(pd.read_csv(cached))
            continue
        params = {
            "latitude": m.latitude,
            "longitude": m.longitude,
            "start_date": WEATHER_START,
            "end_date": end_date.strftime("%Y-%m-%d"),
            "daily": "precipitation_sum,temperature_2m_mean",
            "timezone": "Asia/Colombo",
        }
        for attempt in range(5):
            resp = requests.get(OPEN_METEO_URL, params=params, timeout=120)
            if resp.status_code == 429:  # rate limited: wait and retry
                time.sleep(60 * (attempt + 1))
                continue
            resp.raise_for_status()
            break
        daily = pd.DataFrame(resp.json()["daily"])
        daily["market_id"] = m.market_id
        tmp = cached.with_suffix(".tmp")  # write then rename, so a stopped run never leaves a half file
        daily.to_csv(tmp, index=False)
        tmp.replace(cached)
        frames.append(daily)
        print(f"weather {i}/{len(markets)}: {m.market}")
        time.sleep(2)  # be polite to the free API
    pd.concat(frames).to_csv(dest, index=False)
    print(f"saved {dest.relative_to(RAW.parents[1])}")


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    prices_csv = RAW / "wfp_food_prices_lka.csv"
    download(WFP_PRICES_URL, prices_csv)
    download(WFP_MARKETS_URL, RAW / "wfp_markets_lka.csv")
    download_weather(prices_csv, RAW / "weather_daily_by_market.csv")


if __name__ == "__main__":
    main()
