# Sri Lanka Food Price Predictor

Predicts the monthly retail price (LKR) of everyday food items, such as rice, vegetables, fish and eggs, in 42 markets across all 9 provinces of Sri Lanka.

Food prices in Sri Lanka rose sharply during and after the 2022 economic crisis. A tool that estimates what a kilo of rice or a coconut should cost in a given market and month helps households, small traders and NGOs plan budgets and spot unusual prices.

## Links

| What | Link |
|---|---|
| Dataset | [data/processed/sl_food_prices.csv](https://github.com/sandaruariyaratne/ML-assignment-/blob/main/data/processed/sl_food_prices.csv) ([data card](https://github.com/sandaruariyaratne/ML-assignment-/blob/main/DATA_CARD.md)) |
| Deployed app | <https://food-prices-predictor.streamlit.app> |
| Report | _to be added_ |

## Dataset

Built by `src/download_data.py` and `src/build_dataset.py` from two open sources:

- **WFP food prices for Sri Lanka** from the World Food Programme on the Humanitarian Data Exchange, licence CC BY-IGO: <https://data.humdata.org/dataset/wfp-food-prices-for-sri-lanka>
- **Daily historical weather** for each market location from the Open-Meteo API, licence CC BY 4.0: <https://open-meteo.com/>

The final dataset is published in this repository at [`data/processed/sl_food_prices.csv`](data/processed/sl_food_prices.csv) (33,429 rows × 20 columns). See [DATA_CARD.md](DATA_CARD.md) for column descriptions, the number of records and known limitations.

Direct CSV download: <https://raw.githubusercontent.com/sandaruariyaratne/ML-assignment-/main/data/processed/sl_food_prices.csv>

## Project structure

```
data/
  raw/          downloaded files (not committed; re-created by the download script)
  processed/    sl_food_prices.csv, the cleaned dataset used for modelling
                weather_normals.csv, each market's 2004–2022 average rainfall and temperature by month
src/
  download_data.py   downloads WFP prices and Open-Meteo weather
  build_dataset.py   cleans and joins them into one table
  features.py        model features and the time-based train/validation/test split
  train.py           baselines, CatBoost and LightGBM tuning, evaluation, saved models
  forecast.py        loads the models and builds next month's forecasts (used by the app)
app/
  streamlit_app.py   the Pola web app
notebooks/
  01_eda.ipynb       exploratory data analysis and key findings
models/         trained CatBoost and LightGBM models and model_meta.json
reports/        cleaning summary, figures (reports/figures/), model_results.md, tuning tables
```

## Setup

Requires Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To run the notebooks as well, install the extra tools:

```bash
pip install -r requirements-dev.txt
```

## Rebuild the dataset

```bash
python src/download_data.py   # takes about 10–20 minutes (weather for 43 market locations)
python src/build_dataset.py
```

## Train the model

```bash
python src/train.py              # 30 tuning trials per model, a few minutes
python src/train.py --trials 5   # quicker run
```

The data is split by date: train Jun 2023 – Jun 2024, validation Jul – Dec 2024 (tuning and model choice) and test Jan – Sep 2025 (scored once). The final model is the average of a tuned **CatBoost** and a tuned **LightGBM** model, which predict the log change from last month's price. Weather enters as the difference from each market's normal for the month; the exchange rate was tested and left out (see the results write-up).

| Model (2025 test set) | MAE (LKR) | MAPE | R² |
|---|---|---|---|
| Naive: same as last month | 65.46 | 12.09% | 0.971 |
| Linear Regression (baseline) | 80.57 | 15.20% | 0.965 |
| **CatBoost + LightGBM average** | **63.17** | **11.48%** | **0.974** |

Full results, tuning details and limitations: [reports/model_results.md](reports/model_results.md).

## The app: Pola

**Pola** (Sinhala for "market"), live at <https://food-prices-predictor.streamlit.app>, forecasts next month's retail price of a food item in any of 36 markets.

- Pick a food item and a market, and optionally enter the month's expected rainfall and temperature (pre-filled with that market's usual weather). A price tag swings in with the forecast in LKR, next to last month's price, the national median, the expected change and a likely range based on the model's typical error.
- **Why this forecast?** splits each forecast into plain-language reasons (nationwide trend, this market's recent prices, time of year, rainfall and temperature), using SHAP values from both models.
- **Price history** shows the market's prices since June 2023, the national median, and the model's 2025 forecasts against what actually happened.
- **Compare markets** ranks every market's forecast for the item and shows them on a map.
- **About the model** explains in plain language how the forecast works and how accurate it is.

The forecast is for the month after the latest data. That month's weather isn't known yet, so the inputs start at each market's usual rainfall and temperature for the month. The boxes only accept values within the range the model saw in training.

### Run it locally

```bash
streamlit run app/streamlit_app.py
```

Then open <http://localhost:8501>.

### Deploy on Streamlit Community Cloud

Main file `app/streamlit_app.py`, Python 3.12. `requirements.txt` lists the Python packages; `packages.txt` adds the system library LightGBM needs (`libgomp1`).

## Data sources and credits

- World Food Programme (WFP), *Sri Lanka – Food Prices*, via the Humanitarian Data Exchange (CC BY-IGO).
- Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0).
