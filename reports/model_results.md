# Model results

Produced by `notebooks/food_price_pipeline.ipynb` (30 random-search trials per model). Raw numbers: `model_results.json`, `tuning_catboost.csv`, `tuning_lightgbm.csv`, `training_log.txt`.

## Task

Predict next month's retail price (LKR) of a food item in a given market. It is a one-month-ahead forecast: no price from the month being forecast is used. The inputs are last month's prices, recent trends, the season, and how that month's weather differs from normal. In training the weather is the recorded value; in the app, the user can enter the month's rainfall and temperature, and by default each market's usual weather for that month is used.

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
- **Season:** `month_num`
- **Weather, as the difference from normal:** rainfall this month, last month and over 3 months, and temperature, each compared with that market's 2004–2022 average for the same calendar month (`data/processed/weather_normals.csv`). Rainfall uses log((rain + 10) / (normal + 10)); temperature uses actual − normal in °C.
- **Other:** latitude and longitude

### Why weather is given as a difference from normal, and why the exchange rate is not used

Tree models cannot extrapolate: for any input outside the training range they give the same answer as at the edge of that range. An earlier version used raw rainfall in mm and the raw LKR/USD rate. The training months (June 2023 – June 2024) ran from 299 to 328 LKR per USD; after that the rupee strengthened, and 8 of the 15 later months were below anything seen in training. Any rate outside that range got the same forecast as the nearest edge, so the model could not respond to it, and a raw rainfall figure means something different in a wet market than in a dry one. Expressing weather as the difference from the market's own normal keeps the inputs in a familiar range and makes them comparable across markets.

The exchange rate was tried three ways, all scored on validation:

| Version | Exchange-rate input | Validation MAPE | Problem |
|---|---|---|---|
| A | raw LKR/USD level | 10.49% | no response to rates outside the training range |
| B | change since last month | 10.44% | effects with no economic sense (a weaker rupee lowering prices) |
| C | change, forced to only raise prices (monotone constraint) | 10.36% | CatBoost ignored the constraint in 787 of 1,119 forecasts |
| **D (final)** | **not used** | **10.42%** | — |

The rate is a single national value per month, so with about 25 training months the model mostly used it to tell months apart rather than learn its effect. Removing it gave a validation MAPE as good as version A's (the agreed rule for keeping the change), so it was removed.

## Target choice

Tree models predict the **log of the change from the reference price**, not the price itself; the predicted price is the reference price × e^(prediction). On validation this was clearly better for default CatBoost (MAPE 10.84% vs 11.84% predicting log price), because trees can't extrapolate to price levels they haven't seen, while changes look alike across items.

## Hyperparameter tuning

Random search, 30 trials per model, with early stopping on the validation set (on absolute error of the log change, which closely tracks MAPE).

| | Search space | Best found |
|---|---|---|
| **CatBoost** | loss {RMSE, MAE, Huber}, depth 4–10, learning rate 0.01–0.15, L2 regularisation 1–20, random strength, bagging temperature, one-hot max size | loss Huber (δ 0.1), depth 5, learning rate 0.035, L2 1.14, 1,776 trees in the final refit |
| **LightGBM** | leaves {15, 31, 63, 127}, learning rate 0.01–0.2, min child samples, column and row subsampling, L2 regularisation, categorical smoothing | 15 leaves, learning rate 0.037, min child samples 100, 226 trees in the final refit |

When refitting on train + validation, the number of trees was increased by 15% to account for the extra data.

## Validation results (Jul – Dec 2024)

| Model | MAE (LKR) | RMSE (LKR) | MAPE | R² |
|---|---|---|---|---|
| Naive: same as last month | 60.21 | 102.60 | 11.74% | 0.971 |
| Linear Regression (baseline) | 72.75 | 113.32 | 13.51% | 0.965 |
| CatBoost default, predicting log price | 58.20 | 95.19 | 11.84% | 0.975 |
| CatBoost default, predicting log change | 56.97 | 98.36 | 10.84% | 0.974 |
| CatBoost tuned | 56.01 | 95.33 | 10.61% | 0.975 |
| LightGBM tuned | 56.05 | 97.64 | 10.63% | 0.974 |
| **Average of CatBoost + LightGBM** | **54.93** | **94.81** | **10.42%** | **0.976** |
| CatBoost tuned + pre-2023 data | 57.15 | 97.55 | 10.91% | 0.974 |

**Chosen final model: average of tuned CatBoost and LightGBM** (best validation MAPE). Adding pre-2023 data made validation MAPE worse, so it was left out.

## Test results (Jan – Sep 2025, scored once)

| Model | MAE (LKR) | RMSE (LKR) | MAPE | R² |
|---|---|---|---|---|
| Naive: same as last month | 65.46 | 112.07 | 12.09% | 0.971 |
| Linear Regression | 80.57 | 122.17 | 15.20% | 0.965 |
| LightGBM | 64.83 | 108.15 | 11.72% | 0.973 |
| CatBoost | 63.65 | 105.31 | 11.61% | 0.974 |
| **CatBoost + LightGBM average (final)** | **63.17** | **105.17** | **11.48%** | **0.974** |

The final model cuts the average percentage error from 12.09% to 11.48%, about 5% less error than the naive forecast, and has the lowest MAE, RMSE and MAPE of all models.

On test, version A (raw exchange rate, raw weather) had scored 10.96%, better than this final version. That result was seen only after the change, and the choice was made on validation as planned. A likely reason is that the rupee was stable through 2025, so a model that treated the exchange rate as a marker for "recent months" happened to suit the test period; that is not something the model could rely on in general.

### Accuracy in plain terms (test set)

| Model | Within ±10% | Within ±20% | Direction of change right |
|---|---|---|---|
| Naive: same as last month | 62.9% | 82.2% | — |
| Linear Regression | 47.9% | 72.6% | 55.1% |
| **CatBoost + LightGBM average (final)** | **61.7%** | **82.4%** | **59.2%** |

Direction is scored only on rows where the market's own last-month price is known and the price actually changed; the naive forecast always predicts no change, so it has no direction score. The final model is within ±10% slightly less often than naive and within ±20% about as often, so its lower average error comes from fewer large misses, mostly on vegetables, not from being closer on typical items.

### Test MAPE by item category

| Category | Naive | Linear Regression | Final model |
|---|---|---|---|
| Cereals and tubers | **4.04%** | 5.26% | 4.19% |
| Miscellaneous food (dried chilli) | **4.25%** | 19.59% | 4.66% |
| Pulses and nuts | **7.48%** | 12.49% | 8.86% |
| Meat, fish and eggs | 7.52% | 11.15% | **7.47%** |
| Vegetables and fruits | 19.56% | 21.23% | **17.64%** |

The gain is on vegetables and fruits (19.6% → 17.6%), the most volatile and seasonal group, and the largest group in the test set. For cereals, pulses and dried chilli, whose prices hardly change month to month, the model is slightly worse than simply repeating last month's price.

## Most important features (CatBoost)

1. National momentum (29%)
2. National median last month (22%)
3. Month (12%)
4. Item (8%)
5. Last-month price missing (6%)
6. Category (6%)
7. Reference price (6%)
8. Market momentum (3%)

The four weather features add about 3% together, and changing the weather inputs in the app moves most forecasts by less than 3%. Location features matter little.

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
