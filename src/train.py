"""Train, tune and evaluate the food price models.

Stages
1. Validation stage (fit on train = Jun 2023 - Jun 2024, score on valid = Jul - Dec 2024):
   baselines, CatBoost target choice, CatBoost and LightGBM random-search tuning,
   an ensemble, and an experiment adding pre-June-2023 data.
2. Test stage: every model is refitted on train + valid with the chosen settings and
   scored once on the untouched test set (Jan - Sep 2025).

Outputs: models/, reports/model_results.md, reports/model_results.json,
         reports/tuning_catboost.csv, reports/tuning_lightgbm.csv, reports/figures/2*.png

Run from the project root:
    python src/train.py            # 30 tuning trials per model (about 10-20 minutes)
    python src/train.py --trials 5 # quick run
"""

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import features as F  # noqa: E402

ROOT = F.ROOT
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"
SEED = 42
REFIT_ITER_FACTOR = 1.15  # more data when refitting on train + valid -> slightly more trees


# ---------------------------------------------------------------- helpers
def metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "MAE_LKR": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "RMSE_LKR": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "MAPE_%": round(float(np.mean(np.abs(y_true - y_pred) / y_true) * 100), 2),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
        "R2_log": round(float(r2_score(np.log(y_true), np.log(y_pred))), 4),
    }


def practical_metrics(test: pd.DataFrame, preds: dict) -> dict:
    """Plain-language accuracy: share of forecasts within 10% / 20% of the real price, and how
    often the model gets the direction of the price move right. Direction is scored only on rows
    that have the market's own last-month price and where the price actually changed; the naive
    forecast predicts no change, so it has no direction score."""
    actual = test["price_lkr"].to_numpy()
    ref = test["ref_price"].to_numpy()
    moved = (test["prev_month_missing"] == 0).to_numpy() & (actual != ref)
    out = {}
    for name, p in preds.items():
        err = np.abs(p - actual) / actual
        res = {"within_10_%": round(float(np.mean(err <= 0.10) * 100), 1),
               "within_20_%": round(float(np.mean(err <= 0.20) * 100), 1),
               "direction_right_%": None}
        if not name.startswith("Naive"):
            res["direction_right_%"] = round(float(np.mean(
                np.sign(p[moved] - ref[moved]) == np.sign(actual[moved] - ref[moved])) * 100), 1)
        out[name] = res
    return out


def log(msg: str, lines: list[str]) -> None:
    print(msg, flush=True)
    lines.append(msg)


def lgb_frame(df: pd.DataFrame, categories: dict) -> pd.DataFrame:
    X = df[F.FEATURES].copy()
    for c in F.CAT_FEATURES:
        X[c] = pd.Categorical(X[c], categories=categories[c])
    return X


# ---------------------------------------------------------------- models
def fit_linear(train: pd.DataFrame) -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), F.CAT_FEATURES),
        ("num", StandardScaler(), F.NUM_FEATURES),
    ])
    model = Pipeline([("pre", pre), ("lr", LinearRegression())])
    model.fit(train[F.FEATURES], np.log(train["price_lkr"]))
    return model


def predict_linear(model, df) -> np.ndarray:
    return np.exp(model.predict(df[F.FEATURES]))


def fit_catboost(train, params, target="change", valid=None, iterations=None):
    y = F.target_log_change(train) if target == "change" else np.log(train["price_lkr"])
    p = {"loss_function": "RMSE", **params}
    # MAE on the log change is close to the MAPE we report, so early stopping watches it
    p.update(eval_metric="MAE", random_seed=SEED, verbose=0, allow_writing_files=False, thread_count=-1)
    if iterations is not None:
        p["iterations"] = iterations
    model = CatBoostRegressor(**p)
    eval_set = None
    if valid is not None:
        yv = F.target_log_change(valid) if target == "change" else np.log(valid["price_lkr"])
        eval_set = Pool(valid[F.FEATURES], yv, cat_features=F.CAT_FEATURES)
        model.set_params(early_stopping_rounds=200, use_best_model=True)
    model.fit(Pool(train[F.FEATURES], y, cat_features=F.CAT_FEATURES), eval_set=eval_set)
    return model


def predict_catboost(model, df, target="change") -> np.ndarray:
    pred = model.predict(Pool(df[F.FEATURES], cat_features=F.CAT_FEATURES))
    return F.price_from_log_change(df, pred) if target == "change" else np.exp(pred)


def fit_lightgbm(train, params, categories, valid=None, n_estimators=None):
    p = dict(params)
    # early stopping watches L1 (absolute error) on the log change, like CatBoost's MAE
    p.update(objective="regression", metric="l1", random_state=SEED, verbose=-1, n_jobs=-1)
    if n_estimators is not None:
        p["n_estimators"] = n_estimators
    model = lgb.LGBMRegressor(**p)
    kw = {}
    if valid is not None:
        kw = dict(eval_X=(lgb_frame(valid, categories),), eval_y=(F.target_log_change(valid),),
                  callbacks=[lgb.early_stopping(200, verbose=False)])
    model.fit(lgb_frame(train, categories), F.target_log_change(train), **kw)
    return model


def predict_lightgbm(model, df, categories) -> np.ndarray:
    return F.price_from_log_change(df, model.predict(lgb_frame(df, categories)))


# ---------------------------------------------------------------- tuning
def sample_catboost(rng) -> dict:
    return {
        "iterations": 4000,
        "loss_function": str(rng.choice(["RMSE", "MAE", "Huber:delta=0.1"])),
        "depth": int(rng.choice([4, 5, 6, 7, 8, 9, 10])),
        "learning_rate": float(np.exp(rng.uniform(np.log(0.01), np.log(0.15)))),
        "l2_leaf_reg": float(np.exp(rng.uniform(np.log(1), np.log(20)))),
        "random_strength": float(rng.choice([0.5, 1, 2, 5])),
        "bagging_temperature": float(rng.uniform(0, 1)),
        "one_hot_max_size": int(rng.choice([2, 10])),
    }


def sample_lightgbm(rng) -> dict:
    return {
        "n_estimators": 5000,
        "num_leaves": int(rng.choice([15, 31, 63, 127])),
        "learning_rate": float(np.exp(rng.uniform(np.log(0.01), np.log(0.2)))),
        "min_child_samples": int(rng.choice([10, 20, 50, 100])),
        "colsample_bytree": float(rng.uniform(0.6, 1.0)),
        "subsample": float(rng.uniform(0.6, 1.0)),
        "subsample_freq": 1,
        "reg_lambda": float(np.exp(rng.uniform(np.log(0.01), np.log(10)))),
        "cat_smooth": float(rng.choice([10, 30, 50])),
    }


def tune(name, sampler, fit, predict, train, valid, trials, lines):
    rng = np.random.default_rng(SEED)
    rows, best = [], None
    for t in range(1, trials + 1):
        params = sampler(rng)
        start = time.time()
        model = fit(train, params, valid)
        m = metrics(valid["price_lkr"], predict(model, valid))
        iters = int(model.get_best_iteration() if name == "CatBoost" else model.best_iteration_) + 1
        rows.append({**{k: v for k, v in params.items() if k not in ("iterations", "n_estimators")},
                     "best_iterations": iters, **m, "seconds": round(time.time() - start, 1)})
        if best is None or m["MAPE_%"] < best[1]["MAPE_%"]:
            best = (params, m, iters)
        log(f"  {name} trial {t:2d}/{trials}: valid MAPE {m['MAPE_%']:.2f}%  "
            f"(best {best[1]['MAPE_%']:.2f}%)  {rows[-1]['seconds']}s", lines)
    table = pd.DataFrame(rows).sort_values("MAPE_%").reset_index(drop=True)
    return best, table


# ---------------------------------------------------------------- figures
def save_figures(test, preds, cat_model, lines):
    FIGS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 11})

    # 1. Error by category
    t = test.assign(**{f"ape_{k}": np.abs(test["price_lkr"] - v) / test["price_lkr"] * 100 for k, v in preds.items()})
    by_cat = t.groupby("category")[[f"ape_{k}" for k in preds]].mean()
    by_cat.columns = list(preds)
    by_cat = by_cat.sort_values(list(preds)[0])
    fig, ax = plt.subplots(figsize=(11, 5))
    by_cat.plot.barh(ax=ax, width=0.8)
    ax.set_xlabel("MAPE on 2025 test set (%)"); ax.set_ylabel("")
    ax.set_title("Prediction error by item category (lower is better)")
    fig.tight_layout(); fig.savefig(FIGS / "21_error_by_category.png", dpi=150); plt.close(fig)

    # 2. Predicted vs actual for the final model
    best = list(preds)[-1]
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.scatter(test["price_lkr"], preds[best], s=4, alpha=0.25, color="#2a6f97")
    lims = [test["price_lkr"].min(), test["price_lkr"].max()]
    ax.plot(lims, lims, color="#c44536", lw=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Actual price (LKR)"); ax.set_ylabel("Predicted price (LKR)")
    ax.set_title(f"{best}: predicted vs actual (2025 test set)")
    fig.tight_layout(); fig.savefig(FIGS / "22_predicted_vs_actual.png", dpi=150); plt.close(fig)

    # 3. Error by month
    by_month = t.groupby("date")[[f"ape_{k}" for k in preds]].mean()
    by_month.columns = list(preds)
    fig, ax = plt.subplots(figsize=(11, 5))
    by_month.plot(ax=ax, marker="o")
    ax.set_ylabel("MAPE (%)"); ax.set_xlabel("")
    ax.set_title("Prediction error per month in the 2025 test set")
    fig.tight_layout(); fig.savefig(FIGS / "23_error_by_month.png", dpi=150); plt.close(fig)

    # 4. CatBoost feature importance
    imp = pd.Series(cat_model.get_feature_importance(), index=F.FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(imp.index, imp.values, color="#2a6f97")
    ax.set_xlabel("Importance (CatBoost PredictionValuesChange, sums to 100)")
    ax.set_title("Which features the CatBoost model relies on")
    fig.tight_layout(); fig.savefig(FIGS / "24_feature_importance.png", dpi=150); plt.close(fig)
    return by_cat.round(2), imp.sort_values(ascending=False).round(2)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=30)
    args = ap.parse_args()
    lines: list[str] = []
    MODELS.mkdir(exist_ok=True)

    parts = F.split(F.load())
    medians = F.item_medians(parts["train"])
    older, train, valid, test = (F.add_features(parts[k], medians) for k in ("older", "train", "valid", "test"))
    categories = {c: sorted(pd.concat([older, train, valid, test])[c].unique()) for c in F.CAT_FEATURES}
    log(f"rows  older {len(older):,} | train {len(train):,} | valid {len(valid):,} | test {len(test):,}", lines)

    # ---------- Stage 1: validation
    log("\n== Stage 1: fit on train, score on validation ==", lines)
    val = {}
    val["Naive (last month's price)"] = metrics(valid["price_lkr"], valid["ref_price"])
    lr = fit_linear(train)
    val["Linear Regression"] = metrics(valid["price_lkr"], predict_linear(lr, valid))

    default_cb = {"iterations": 4000, "learning_rate": 0.05, "depth": 6}
    for target in ("price", "change"):
        m = fit_catboost(train, default_cb, target=target, valid=valid)
        val[f"CatBoost default, target=log {target}"] = metrics(valid["price_lkr"], predict_catboost(m, valid, target))
    for k, v in val.items():
        log(f"  {k:45s} MAPE {v['MAPE_%']:6.2f}%  MAE {v['MAE_LKR']:7.2f}  R2 {v['R2']:.4f}", lines)
    target = "change" if (val["CatBoost default, target=log change"]["MAPE_%"]
                          <= val["CatBoost default, target=log price"]["MAPE_%"]) else "price"
    log(f"  -> CatBoost target chosen on validation: log {target}", lines)

    log(f"\nTuning CatBoost ({args.trials} random trials, early stopping on validation)", lines)
    (cb_params, cb_val, cb_iters), cb_table = tune(
        "CatBoost", sample_catboost,
        lambda tr, p, va: fit_catboost(tr, p, target, va),
        lambda m, d: predict_catboost(m, d, target), train, valid, args.trials, lines)
    val["CatBoost tuned"] = cb_val

    log(f"\nTuning LightGBM ({args.trials} random trials, same target)", lines)
    (lgb_params, lgb_val, lgb_iters), lgb_table = tune(
        "LightGBM", sample_lightgbm,
        lambda tr, p, va: fit_lightgbm(tr, p, categories, va),
        lambda m, d: predict_lightgbm(m, d, categories), train, valid, args.trials, lines)
    val["LightGBM tuned"] = lgb_val

    cb_v = fit_catboost(train, cb_params, target, iterations=cb_iters)
    lgb_v = fit_lightgbm(train, lgb_params, categories, n_estimators=lgb_iters)
    avg_v = (predict_catboost(cb_v, valid, target) + predict_lightgbm(lgb_v, valid, categories)) / 2
    val["Average of CatBoost + LightGBM"] = metrics(valid["price_lkr"], avg_v)

    # Items that only appear in older data need their own fallback medians
    raw_old_train = pd.concat([parts["older"], parts["train"]])
    medians_old = F.item_medians(raw_old_train)
    older_train = F.add_features(raw_old_train, medians_old)
    cb_old = fit_catboost(older_train, cb_params, target, iterations=cb_iters)
    valid_old = F.add_features(parts["valid"], medians_old)
    val["CatBoost tuned + pre-2023 data (experiment)"] = metrics(
        valid_old["price_lkr"], predict_catboost(cb_old, valid_old, target))

    log("\nValidation results:", lines)
    val_df = pd.DataFrame(val).T
    log(val_df.to_string(), lines)

    # choose final model on validation MAPE among the complex models
    candidates = {k: val[k]["MAPE_%"] for k in ("CatBoost tuned", "LightGBM tuned", "Average of CatBoost + LightGBM")}
    final_name = min(candidates, key=candidates.get)
    use_older = val["CatBoost tuned + pre-2023 data (experiment)"]["MAPE_%"] < val["CatBoost tuned"]["MAPE_%"]
    log(f"\nFinal model chosen on validation: {final_name}; include pre-2023 data: {use_older}", lines)

    # ---------- Stage 2: refit on train + valid, score once on test
    log("\n== Stage 2: refit on train + valid, score once on test (Jan - Sep 2025) ==", lines)
    fit_parts = [parts["older"]] if use_older else []
    medians_tv = F.item_medians(pd.concat(fit_parts + [parts["train"], parts["valid"]]))
    trval = F.add_features(pd.concat(fit_parts + [parts["train"], parts["valid"]]), medians_tv)
    trval_lr = F.add_features(pd.concat([parts["train"], parts["valid"]]), medians_tv)
    test = F.add_features(parts["test"], medians_tv)

    cb_final = fit_catboost(trval, cb_params, target, iterations=int(cb_iters * REFIT_ITER_FACTOR))
    lgb_final = fit_lightgbm(trval, lgb_params, categories, n_estimators=int(lgb_iters * REFIT_ITER_FACTOR))
    lr_final = fit_linear(trval_lr)
    preds = {
        "Naive (last month)": test["ref_price"].to_numpy(),
        "Linear Regression": predict_linear(lr_final, test),
        "LightGBM": predict_lightgbm(lgb_final, test, categories),
        "CatBoost": predict_catboost(cb_final, test, target),
    }
    preds["CatBoost + LightGBM average"] = (preds["CatBoost"] + preds["LightGBM"]) / 2
    test_res = {k: metrics(test["price_lkr"], v) for k, v in preds.items()}
    test_df = pd.DataFrame(test_res).T
    log(test_df.to_string(), lines)
    practical = practical_metrics(test, preds)
    log("\nShare of test forecasts within 10% / 20% of the real price, and direction of the move:", lines)
    log(pd.DataFrame(practical).T.to_string(), lines)

    has_lag = test["prev_month_missing"] == 0
    lag_res = {k: metrics(test.loc[has_lag, "price_lkr"], v[has_lag.to_numpy()]) for k, v in preds.items()}

    final_key = {"CatBoost tuned": "CatBoost", "LightGBM tuned": "LightGBM",
                 "Average of CatBoost + LightGBM": "CatBoost + LightGBM average"}[final_name]
    fig_preds = {k: preds[k] for k in ("Naive (last month)", "Linear Regression", final_key)}
    by_cat, importance = save_figures(test, fig_preds, cb_final, lines)

    # ---------- save
    cb_final.save_model(MODELS / "catboost_model.cbm")
    lgb_final.booster_.save_model(str(MODELS / "lightgbm_model.txt"))
    meta = {
        "final_model": final_name,
        "target": f"log {target}" + (" (log of price / reference price)" if target == "change" else ""),
        "features": F.FEATURES, "cat_features": F.CAT_FEATURES,
        "split": {"train": [F.FULL_PANEL_START, F.VALID_START], "valid": [F.VALID_START, F.TEST_START],
                  "test_from": F.TEST_START, "pre_2023_data_used": bool(use_older)},
        "catboost_params": {**cb_params, "iterations": int(cb_iters * REFIT_ITER_FACTOR)},
        "lightgbm_params": {**lgb_params, "n_estimators": int(lgb_iters * REFIT_ITER_FACTOR)},
        "lgb_categories": categories,
        "item_medians": medians_tv,
        # what the model saw for the inputs users can set in the app (limits for its input boxes)
        "input_ranges": {c: [round(float(trval[c].min()), 4), round(float(trval[c].max()), 4)]
                         for c in ("rain_anomaly", "temp_anomaly")},
        "test_metrics": test_res[final_key],
    }
    (MODELS / "model_meta.json").write_text(json.dumps(meta, indent=2))
    cb_table.to_csv(REPORTS / "tuning_catboost.csv", index=False)
    lgb_table.to_csv(REPORTS / "tuning_lightgbm.csv", index=False)
    (REPORTS / "model_results.json").write_text(json.dumps(
        {"validation": val, "test": test_res, "test_practical": practical,
         "test_rows_with_last_month_price": lag_res,
         "test_mape_by_category": by_cat.to_dict(), "catboost_feature_importance": importance.to_dict(),
         "final_model": final_name, "target": target, "pre_2023_data_used": bool(use_older)}, indent=2))
    (REPORTS / "training_log.txt").write_text("\n".join(lines) + "\n")
    log("\nSaved models/ and reports/.", lines)


if __name__ == "__main__":
    main()
