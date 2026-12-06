# Model results

Produced by `notebooks/food_price_pipeline.ipynb` (30 random-search trials per model). Raw numbers: `model_results.json`, `tuning_catboost.csv`, `tuning_lightgbm.csv`, `training_log.txt`.

## Task

Predict next month's retail price (LKR) of a food item in a given market. It is a one-month-ahead forecast: no price from the month being forecast is used. The inputs are last month's prices, recent trends, the season, and how that month's weather differs from normal. In training the weather is the recorded value; in the app, the user can enter the month's rainfall and temperature, and by default each market's usual weather for that month is used.

## Data split (by date, never random)

The cut dates are whole months chosen to come as close as possible to a 70 / 15 / 15 split of the June 2023 – September 2025 rows. A split by date cannot hit exact percentages, because every month has to stay in one part; the closest is about 72% / 14% / 14%.

| Part | Period | Rows | Share | Used for |
|---|---|---|---|---|
| Train | Jun 2023 – Jan 2025 | 20,696 | 72% | Fitting |
| Validation | Feb – May 2025 | 3,983 | 14% | Tuning, early stopping, model choice |
| Test | Jun – Sep 2025 | 4,099 | 14% | Final score, used once |
| Older | before Jun 2023 | 4,651 | — | Experiment only: did not help, so not used |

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

Tree models cannot extrapolate: for any input outside the training range they give the same answer as at the edge of that range. An earlier version used raw rainfall in mm and the raw LKR/USD rate. A raw rainfall figure means something different in a wet market than in a dry one; expressing weather as the difference from the market's own normal keeps the inputs in a familiar range and makes them comparable across markets.

The exchange rate was tried three ways during development, with the earlier split (train Jun 2023 – Jun 2024, validation Jul – Dec 2024), all scored on validation. With that split the training months ran from 299 to 328 LKR per USD, and 8 of the 15 later months were below anything seen in training. With the current split the training months reach January 2025 and cover 290 – 328, so none of the later months falls outside; the versions below were not re-run with the current split.

| Version | Exchange-rate input | Validation MAPE | Problem |
|---|---|---|---|
| A | raw LKR/USD level | 10.49% | no response to rates outside the training range |
| B | change since last month | 10.44% | effects with no economic sense (a weaker rupee lowering prices) |
| C | change, forced to only raise prices (monotone constraint) | 10.36% | CatBoost ignored the constraint in 787 of 1,119 forecasts |
| **D (final)** | **not used** | **10.42%** | — |

The rate is a single national value per month, so with about two years of data the model mostly used it to tell months apart rather than learn its effect. Removing it gave a validation MAPE as good as version A's (the agreed rule for keeping the change), so it stays out.

## Target choice

Tree models predict the **log of the change from the reference price**, not the price itself; the predicted price is the reference price × e^(prediction). On validation this was clearly better for default CatBoost (MAPE 11.95% vs 13.58% predicting log price), because trees can't extrapolate to price levels they haven't seen, while changes look alike across items.

## Hyperparameter tuning

Random search, 30 trials per model, with early stopping on the validation set (on absolute error of the log change, which closely tracks MAPE).

| | Search space | Best found |
|---|---|---|
| **CatBoost** | loss {RMSE, MAE, Huber}, depth 4–10, learning rate 0.01–0.15, L2 regularisation 1–20, random strength, bagging temperature, one-hot max size | loss MAE, depth 7, learning rate 0.045, L2 2.49, 13 trees in the final refit |
| **LightGBM** | leaves {15, 31, 63, 127}, learning rate 0.01–0.2, min child samples, column and row subsampling, L2 regularisation, categorical smoothing | 15 leaves, learning rate 0.074, min child samples 100, 28 trees in the final refit |

When refitting on train + validation, the number of trees was increased by 15% to account for the extra data. Early stopping on the four validation months stopped both models after few trees, so they stay fairly close to the naive forecast.

## Validation results (Feb – May 2025)

| Model | MAE (LKR) | RMSE (LKR) | MAPE | R² |
|---|---|---|---|---|
| Naive: same as last month | 68.54 | 117.69 | 11.77% | 0.963 |
| Linear Regression (baseline) | 86.67 | 131.25 | 15.73% | 0.954 |
| CatBoost default, predicting log price | 72.53 | 120.22 | 13.58% | 0.962 |
| CatBoost default, predicting log change | 68.89 | 117.62 | 11.95% | 0.963 |
| **CatBoost tuned** | **68.51** | **118.39** | **11.67%** | **0.963** |
| LightGBM tuned | 68.93 | 117.71 | 11.84% | 0.963 |
| Average of CatBoost + LightGBM | 68.56 | 117.66 | 11.75% | 0.963 |
| CatBoost tuned + pre-2023 data | 68.62 | 118.22 | 11.76% | 0.963 |

**Chosen final model: tuned CatBoost** (best validation MAPE). Adding pre-2023 data made validation MAPE worse, so it was left out. The three candidates are close (11.67–11.84%) over only four months, so which one comes first is partly chance.

## Test results (Jun – Sep 2025, scored once)

| Model | MAE (LKR) | RMSE (LKR) | MAPE | R² |
|---|---|---|---|---|
| Naive: same as last month | 66.60 | 113.97 | 12.96% | 0.973 |
| Linear Regression | 69.21 | 109.59 | 13.12% | 0.975 |
| LightGBM | 61.43 | 102.78 | 11.59% | 0.978 |
| **CatBoost (final)** | **65.34** | **111.95** | **12.65%** | **0.974** |
| CatBoost + LightGBM average | 62.85 | 106.33 | 12.01% | 0.977 |

The final model cuts the average percentage error from 12.96% to 12.65%, about 2% less error than the naive forecast, and has a lower MAE than both baselines (Linear Regression has a slightly lower RMSE).

On the test months LightGBM alone and the average of the two did better than CatBoost. The final model was chosen on validation, before the test set was used, and the choice is not changed after seeing the test results: picking whichever model happened to do best on the test set would make its test score look better than it really is.

### Accuracy in plain terms (test set)

| Model | Within ±10% | Within ±20% | Direction of change right |
|---|---|---|---|
| Naive: same as last month | 62.6% | 81.4% | — |
| Linear Regression | 55.9% | 80.4% | 62.6% |
| **CatBoost (final)** | **63.1%** | **81.5%** | **59.3%** |

Direction is scored only on rows where the market's own last-month price is known and the price actually changed; the naive forecast always predicts no change, so it has no direction score. The final model is within ±10% and ±20% about as often as naive; its lower average error comes from somewhat smaller misses, mostly on vegetables.

### Test MAPE by item category

| Category | Naive | Linear Regression | Final model |
|---|---|---|---|
| Cereals and tubers | 3.62% | 5.16% | **3.60%** |
| Miscellaneous food (dried chilli) | **4.27%** | 11.14% | 4.44% |
| Meat, fish and eggs | 8.05% | 9.34% | **7.92%** |
| Pulses and nuts | **8.92%** | 9.55% | 9.07% |
| Vegetables and fruits | 20.84% | **19.15%** | 20.14% |

The gain over naive is mainly on vegetables and fruits (20.8% → 20.1%), the most volatile and seasonal group, and slightly on meat, fish and eggs. For cereals, pulses and dried chilli, whose prices hardly change month to month, the model is about the same as simply repeating last month's price, or slightly worse.

## Most important features (CatBoost)

1. National momentum (22%)
2. Last-month price missing (16%)
3. Month (13%)
4. Market momentum (11%)
5. National median last month (9%)
6. Category (9%)
7. Market premium (7%)
8. Reference price (6%)

The four weather features add about 6% together, and changing the rainfall input in the app across its whole allowed range moves forecasts by less than 1%. Location features are not used.

In practice, the model mainly learns whether a nationwide price trend will continue or reverse, adjusted for the season and for how far a market's price has drifted from the national level.

## Why Linear Regression does worse than naive

It predicts the log price as one weighted sum across all items and markets. With dozens of one-hot item and market columns, plus trend features that are strongly correlated with each other, it can't capture item-specific seasonal effects or interactions. Tree models learn these splits directly.

## Limitations

- About 2¼ years of full data, so each calendar month appears at most twice in training.
- Validation and test cover only four months each, so their scores move a lot with a few unusual months.
- Gains over naive are small (about 0.3 percentage points overall), as is typical for one-month-ahead price forecasting. Most of the price level comes from last month's price.
- Sudden shocks (floods, import bans, tax changes) are not in the features.
- The app can predict only one month ahead, starting from the latest month in the data.

## Figures

- `figures/21_error_by_category.png`
- `figures/22_predicted_vs_actual.png`
- `figures/23_error_by_month.png`
- `figures/24_feature_importance.png`
