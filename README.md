# Sri Lanka Food Price Predictor

Predicts the monthly retail price (LKR) of everyday food items, such as rice, vegetables, fish and eggs, in 42 markets across all 9 provinces of Sri Lanka.

Food prices in Sri Lanka rose sharply during and after the 2022 economic crisis. A tool that estimates what a kilo of rice or a coconut should cost in a given market and month helps households, small traders and NGOs plan budgets and spot unusual prices.

## Links

| What | Link |
|---|---|
| Dataset | [data/processed/sl_food_prices.csv](https://github.com/sandaruariyaratne/ML-assignment-/blob/main/data/processed/sl_food_prices.csv) ([data card](https://github.com/sandaruariyaratne/ML-assignment-/blob/main/DATA_CARD.md)) |
| Deployed app | _to be added after deployment_ |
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
src/
  download_data.py   downloads WFP prices and Open-Meteo weather
  build_dataset.py   cleans and joins them into one table
notebooks/
  01_eda.ipynb       exploratory data analysis and key findings
app/            Streamlit application
models/         trained model files
reports/        cleaning summary, figures (reports/figures/), evaluation results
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

_To be added._

## Run the app locally

_To be added._

## Data sources and credits

- World Food Programme (WFP), *Sri Lanka – Food Prices*, via the Humanitarian Data Exchange (CC BY-IGO).
- Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0).
