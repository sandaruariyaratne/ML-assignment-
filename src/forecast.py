"""Load the trained models and forecast prices. Used by the Streamlit app.

The forecast is for the month after the latest month in the dataset. Its weather
is not known yet, so each market's average for that calendar month (from past
years) is used instead.
"""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

import features as F

MODELS = F.ROOT / "models"
RESULTS = F.ROOT / "reports" / "model_results.json"

# Model inputs grouped into reasons a person can follow, for "Why this forecast?"
REASONS = {
    "national": ["national_momentum", "log_national_median_prev_month"],
    "market": ["log_ref_price", "market_momentum", "market_premium", "prev_month_missing"],
    "season": ["month_num"],
    "weather": ["rain_anomaly", "rain_prev_anomaly", "rain_3m_anomaly", "temp_anomaly"],
    "item": ["commodity", "category", "unit", "market", "district", "province", "latitude", "longitude"],
}

# The final model is chosen in the notebook on validation results (model_meta.json "final_model").
# For each possible choice: which saved models it uses, and its key in model_results.json "test".
FINAL_MODELS = {
    "CatBoost tuned": (("cb",), "CatBoost"),
    "LightGBM tuned": (("lgb",), "LightGBM"),
    "Average of CatBoost + LightGBM": (("cb", "lgb"), "CatBoost + LightGBM average"),
}


class Forecaster:
    def __init__(self) -> None:
        self.meta = json.loads((MODELS / "model_meta.json").read_text())
        self.cb = CatBoostRegressor()
        self.cb.load_model(str(MODELS / "catboost_model.cbm"))
        self.lgb = lgb.Booster(model_file=str(MODELS / "lightgbm_model.txt"))
        self.results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
        self.final_name = self.meta["final_model"]
        self.uses, self.final_key = FINAL_MODELS[self.final_name]

    def _lgb_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        Xl = X[F.FEATURES].copy()
        for c in F.CAT_FEATURES:
            Xl[c] = pd.Categorical(Xl[c], categories=self.meta["lgb_categories"][c])
        return Xl

    # ------------------------------------------------------------ prediction
    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        """Forecast price from the final model(s), which predict the log change from the reference price.
        When the final model is the average of both, their price forecasts are averaged."""
        X = F.add_features(rows, self.meta["item_medians"])
        logs = []
        if "cb" in self.uses:
            logs.append(self.cb.predict(Pool(X[F.FEATURES], cat_features=F.CAT_FEATURES)))
        if "lgb" in self.uses:
            logs.append(self.lgb.predict(self._lgb_frame(X)))
        ref = X["ref_price"].to_numpy()
        return np.mean([ref * np.exp(lc) for lc in logs], axis=0)

    def explain(self, rows: pd.DataFrame) -> pd.DataFrame:
        """How much each group of inputs moved each forecast, in log-change units.

        Uses SHAP values, which both libraries compute exactly for tree models: for every row,
        the contributions plus a base value add up to the model's predicted log change. When the
        final model averages both models, their values are averaged too. Columns: one per REASONS
        group, plus "base" (the average change the model starts from) and "total".
        """
        X = F.add_features(rows, self.meta["item_medians"])
        parts = []
        if "cb" in self.uses:
            parts.append(self.cb.get_feature_importance(Pool(X[F.FEATURES], cat_features=F.CAT_FEATURES),
                                                        type="ShapValues"))
        if "lgb" in self.uses:
            parts.append(self.lgb.predict(self._lgb_frame(X), pred_contrib=True))
        shap = pd.DataFrame(np.mean(parts, axis=0), columns=F.FEATURES + ["base"], index=rows.index)
        out = pd.DataFrame({group: shap[cols].sum(axis=1) for group, cols in REASONS.items()})
        out["base"] = shap["base"]
        out["total"] = shap.sum(axis=1)
        return out

    # ------------------------------------------------------------ next month
    def next_month_rows(self, df: pd.DataFrame) -> pd.DataFrame:
        """One row per market and item seen in the last three months, for the month after the latest."""
        latest = df["date"].max()
        target = latest + pd.DateOffset(months=1)
        prev2 = latest - pd.DateOffset(months=1)
        recent = df[df["date"] > latest - pd.DateOffset(months=3)]

        keys = ["market_id", "commodity"]
        info_cols = ["province", "district", "market", "market_id", "latitude", "longitude",
                     "category", "commodity", "unit"]
        rows = recent.sort_values("date").groupby(keys).tail(1)[info_cols].reset_index(drop=True)

        def price_at(month, name):
            s = df[df["date"] == month].set_index(keys)["price_lkr"].rename(name)
            return s

        def national_at(month, name):
            return df[df["date"] == month].groupby("commodity")["price_lkr"].median().rename(name)

        rows = rows.join(price_at(latest, "price_prev_month"), on=keys)
        rows = rows.join(price_at(prev2, "price_2m_ago"), on=keys)
        rows = rows.join(national_at(latest, "national_median_prev_month"), on="commodity")
        rows = rows.join(national_at(prev2, "national_median_2m_ago"), on="commodity")

        rows["date"] = target
        rows["year"] = target.year
        rows["month_num"] = target.month
        rows = F.add_normals(rows)

        # Weather for the last two months is known; the target month starts at the market's normal
        wx = df.drop_duplicates(["market_id", "date"])[["market_id", "date", "rain_mm"]]
        rain_latest = wx[wx["date"] == latest].set_index("market_id")["rain_mm"]
        rain_prev2 = wx[wx["date"] == prev2].set_index("market_id")["rain_mm"]
        rows["rain_prev_month_mm"] = rows["market_id"].map(rain_latest).fillna(rows["rain_normal_prev_mm"])
        rows["rain_2m_ago_mm"] = rows["market_id"].map(rain_prev2).fillna(
            rows["rain_normal_3m_mm"] - rows["rain_normal_mm"] - rows["rain_normal_prev_mm"])
        rows["lkr_per_usd"] = df.loc[df["date"] == latest, "lkr_per_usd"].iloc[0]  # shown only, not a model input
        return self.with_conditions(rows)

    def with_conditions(self, rows: pd.DataFrame, rain_mm=None, temp_mean_c=None) -> pd.DataFrame:
        """Set the forecast month's rainfall and temperature, then re-forecast.

        None means the market's normal weather for that month. The model sees the values as
        differences from normal.
        """
        rows = rows.copy()
        rows["rain_mm"] = rows["rain_normal_mm"] if rain_mm is None else rain_mm
        rows["temp_mean_c"] = rows["temp_normal_c"] if temp_mean_c is None else temp_mean_c
        rows["rain_3m_mm"] = rows["rain_mm"] + rows["rain_prev_month_mm"] + rows["rain_2m_ago_mm"]
        rows["forecast_lkr"] = self.predict(rows)
        return rows

    def input_limits(self, row: pd.Series) -> dict:
        """Range of rainfall and temperature the model saw in training, for one row,
        in the units a user types (mm, degrees C)."""
        r = self.meta["input_ranges"]
        k = F.RAIN_SMOOTH_MM
        return {
            "rain_mm": (max(0.0, (row["rain_normal_mm"] + k) * np.exp(r["rain_anomaly"][0]) - k),
                        (row["rain_normal_mm"] + k) * np.exp(r["rain_anomaly"][1]) - k),
            "temp_mean_c": (row["temp_normal_c"] + r["temp_anomaly"][0], row["temp_normal_c"] + r["temp_anomaly"][1]),
        }

    # ------------------------------------------------------------ track record
    def test_predictions(self, df: pd.DataFrame) -> pd.DataFrame:
        """The model's forecasts for the test months, to show its track record."""
        test = df[df["date"] >= F.TEST_START].copy()
        test["forecast_lkr"] = self.predict(test)
        return test[["date", "market", "commodity", "price_lkr", "forecast_lkr"]]

    def category_error(self) -> dict:
        """Typical percentage error per item category on the test set, for the final model."""
        return self.results.get("test_mape_by_category", {}).get(self.final_key, {})
