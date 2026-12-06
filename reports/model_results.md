# Model results

Produced by `python src/train.py` (30 random-search trials per model). Raw numbers: `model_results.json`, `tuning_catboost.csv`, `tuning_lightgbm.csv`, `training_log.txt`.

## Task

Predict next month's retail price (LKR) of a food item in a given market. It is a one-month-ahead forecast: no price from the month being forecast is used. The inputs are last month's prices, recent trends, the season, and that month's weather and exchange rate. In training these are the recorded values; the app, which forecasts a month whose weather isn't known yet, uses each market's usual weather for that month and the latest exchange rate.

## Data split (by date, never random)

| Part | Period | Rows | Used for |
|---|---|---|---|
| Train | Jun 2023 – Jun 2024 | 13,535 | Fitting |
| Validation | Jul – Dec 2024 | 6,145 | Tuning, early stopping, model choice |
| Test | Jan – Sep 2025 | 9,098 | Final score, used once |
| Older | before Jun 2023 | 4,651 | Experiment only: did not help, so not used |

After tuning, every model was refitted on train + validation and scored once on the test set. The final model was chosen on validation results, not on test results.

## Features

- **Categories:** item (`commodity`), `category`, `unit`, `market`, `district`, `province`
- **Last month's prices:**
  - reference price: last month's price in that market, falling back to the national median
  - national median price last month
  - a flag for when the market's own last-month price is missing
- **Recent trends:**
  - market momentum: change from two months ago to last month
  - national momentum: the same, for the national median
  - market premium: how far the market sits above or below the national price
- **Season and weather:** `month_num`, rainfall this month, last month and over 3 months, temperature
- **Other:** `lkr_per_usd`, latitude and longitude

## Target choice

Tree models predict the **log of the change from the reference price**, not the price itself; the predicted price is the reference price × e^(prediction). On validation this was clearly better for default CatBoost (MAPE 11.21% vs 12.53% predicting log price), because trees can't extrapolate to price levels they haven't seen, while changes look alike across items.

## Hyperparameter tuning

Random search, 30 trials per model, with early stopping on the validation set (on absolute error of the log change, which closely tracks MAPE).

| | Search space | Best found |
|---|---|---|
| **CatBoost** | loss {RMSE, MAE, Huber}, depth 4–10, learning rate 0.01–0.15, L2 regularisation 1–20, random strength, bagging temperature, one-hot max size | loss MAE, depth 9, learning rate 0.029, L2 2.37, 800 trees |
| **LightGBM** | leaves {15, 31, 63, 127}, learning rate 0.01–0.2, min child samples, column and row subsampling, L2 regularisation, categorical smoothing | 15 leaves, learning rate 0.074, min child samples 100, 66 trees |

When refitting on train + validation, the number of trees was increased by 15% to account for the extra data.

## Validation results (Jul – Dec 2024)

| Model | MAE (LKR) | RMSE (LKR) | MAPE | R² |
|---|---|---|---|---|
| Naive: same as last month | 60.21 | 102.60 | 11.74% | 0.971 |
| Linear Regression (baseline) | 77.09 | 120.86 | 14.02% | 0.960 |
| CatBoost default, predicting log price | 63.68 | 103.47 | 12.53% | 0.971 |
| CatBoost default, predicting log change | 60.69 | 103.73 | 11.21% | 0.971 |
| CatBoost tuned | 58.54 | 102.31 | 10.86% | 0.972 |
| LightGBM tuned | 56.48 | 99.65 | 10.59% | 0.973 |
| **Average of CatBoost + LightGBM** | **56.36** | **99.40** | **10.49%** | **0.973** |
| CatBoost tuned + pre-2023 data | 58.09 | 100.31 | 10.86% | 0.973 |

**Chosen final model: average of tuned CatBoost and LightGBM** (best validation MAPE). Adding pre-2023 data gave no MAPE improvement, so it was left out.

## Test results (Jan – Sep 2025, scored once)

| Model | MAE (LKR) | RMSE (LKR) | MAPE | R² |
|---|---|---|---|---|
| Naive: same as last month | 65.46 | 112.07 | 12.09% | 0.971 |
| Linear Regression | 82.19 | 124.89 | 15.20% | 0.963 |
| LightGBM | 64.02 | 107.41 | 11.37% | 0.973 |
| CatBoost | 62.46 | 106.26 | 10.89% | 0.974 |
| **CatBoost + LightGBM average (final)** | **62.28** | **105.44** | **10.96%** | **0.974** |

The final model cuts the average percentage error from 12.09% to 10.96%, about 9% less error than the naive forecast, and has the lowest MAE and RMSE. CatBoost alone scored very slightly better on test MAPE (10.89%), but the final model was fixed before looking at test results, so it is reported as chosen.

### Accuracy in plain terms (test set)

| Model | Within ±10% | Within ±20% | Direction of change right |
|---|---|---|---|
| Naive: same as last month | 62.9% | 82.2% | — |
| Linear Regression | 47.1% | 72.6% | 54.5% |
| **CatBoost + LightGBM average (final)** | **63.3%** | **83.3%** | **60.1%** |

Direction is scored only on rows where the market's own last-month price is known and the price actually changed; the naive forecast always predicts no change, so it has no direction score. The final model is only slightly more often within ±10% or ±20% than naive, so its lower average error comes mainly from fewer large misses, mostly on vegetables.

### Test MAPE by item category

| Category | Naive | Linear Regression | Final model |
|---|---|---|---|
| Cereals and tubers | 4.04% | 5.66% | **3.80%** |
| Miscellaneous food (dried chilli) | **4.25%** | 18.91% | 4.86% |
| Pulses and nuts | **7.48%** | 12.24% | 8.11% |
| Meat, fish and eggs | 7.52% | 11.38% | **7.27%** |
| Vegetables and fruits | 19.56% | 21.11% | **16.87%** |

The biggest gain is on vegetables and fruits (19.6% → 16.9%), the most volatile and seasonal group. For pulses and dried chilli, whose prices hardly change month to month, the model is slightly worse than simply repeating last month's price.

## Most important features (CatBoost)

1. National momentum (18%)
2. National median last month (13%)
3. Month (10%)
4. Item (10%)
5. Category (8%)
6. Exchange rate (8%)
7. Reference price (7%)
8. Market premium (6%)

Rainfall features add about 7% together. Location features matter little.

In practice, the model mainly learns whether a nationwide price trend will continue or reverse, adjusted for the season and for how far a market's price has drifted from the national level.

## Why Linear Regression does worse than naive

It predicts the log price as one weighted sum across all items and markets. With dozens of one-hot item and market columns, plus trend features that are strongly correlated with each other, it can't capture item-specific seasonal effects or interactions. Tree models learn these splits directly.

## Limitations

- About 2¼ years of full data, so each calendar month appears only twice in training.
- Gains over naive are modest (about 1 percentage point overall), as is typical for one-month-ahead price forecasting. Most of the price level comes from last month's price.
- Sudden shocks (floods, import bans, tax changes) are not in the features.
- The app can predict only one month ahead, starting from the latest month in the data.

## Figures

- `figures/21_error_by_category.png`
- `figures/22_predicted_vs_actual.png`
- `figures/23_error_by_month.png`
- `figures/24_feature_importance.png`
