# Data card: Sri Lanka Monthly Food Prices with Weather (2004–2025)

## Summary

Monthly retail prices of 42 food items in 42 markets across all 9 provinces of Sri Lanka, joined with monthly weather for each market and the LKR/USD exchange rate. One row is one item in one market in one month.

| | |
|---|---|
| File | [`data/processed/sl_food_prices.csv`](https://github.com/sandaruariyaratne/ML-assignment-/blob/main/data/processed/sl_food_prices.csv) |
| Rows | 33,429 |
| Columns | 20 |
| Period | January 2004 – September 2025 (86% of rows are from 2023–2025) |
| Markets | 42 (all 9 provinces, 25 districts) |
| Items | 42, in 7 groups: vegetables and fruits; meat, fish and eggs; cereals and tubers; pulses and nuts; oil and fats; miscellaneous food; non-food (fuel) |
| Target column | `price_lkr` |
| Licence | Follows its sources: CC BY-IGO (WFP prices) and CC BY 4.0 (Open-Meteo weather); see below |

## Sources

1. **World Food Programme (WFP)**, *Sri Lanka – Food Prices*, on the Humanitarian Data Exchange. Licence: CC BY-IGO. WFP compiles these prices from the Department of Census and Statistics (DCS), the Hector Kobbekaduwa Agrarian Research and Training Institute (HARTI) and FAO GIEWS.
   <https://data.humdata.org/dataset/wfp-food-prices-for-sri-lanka>
2. **Open-Meteo historical weather API** (ERA5-based reanalysis), queried at each market's latitude and longitude. Licence: CC BY 4.0. <https://open-meteo.com/>

## How it was built

Built in [`notebooks/food_price_pipeline.ipynb`](notebooks/food_price_pipeline.ipynb), sections 2 (data collection) and 4 (data cleaning).

1. Downloaded 34,261 WFP price records.
2. Dropped 194 "National Average" rows, which are summaries rather than real markets.
3. Kept retail prices only and dropped 635 wholesale rows (this also removes the one wholesale-only market, Economic Centre-Maradagahamula).
4. Removed 3 extreme prices, more than 4× above or below the same item's median across all markets in that month. All three are red rice in Jaffna in 2006–07, during the civil war, so they may be real prices rather than errors.
5. Calculated the monthly LKR/USD rate from WFP's own conversion (sum of LKR prices ÷ sum of USD prices that month).
6. Summed daily rainfall and averaged daily temperature by market and month from Open-Meteo.
7. Added last month's price in the same market and last month's national median price for the item.
8. Wrote a second file, `data/processed/weather_normals.csv`: each market's average monthly rainfall and temperature over 2004–2022 (43 locations × 12 months), from the same Open-Meteo download. The model compares each month's weather with these normals.

## Columns

| Column | Type | Description |
|---|---|---|
| `date` | date | First day of the month the price refers to (WFP records mid-month prices) |
| `year` | int | Year |
| `month_num` | int | Month, 1–12 |
| `province` | text | Province (WFP `admin1`) |
| `district` | text | District (WFP `admin2`) |
| `market` | text | Market name |
| `market_id` | int | WFP market ID |
| `latitude`, `longitude` | float | Market location |
| `category` | text | Item group, e.g. "vegetables and fruits" |
| `commodity` | text | Item, e.g. "Rice (white)", "Coconut" |
| `unit` | text | Unit the price is for: `KG`, `Unit` (coconut, eggs), `L` (fuel) or `750 ML` (coconut oil) |
| `price_lkr` | float | **Target.** Retail price in Sri Lankan rupees per `unit` |
| `price_prev_month` | float | Same item, same market, previous month. Empty when that month wasn't recorded (2,878 rows) |
| `national_median_prev_month` | float | Median price of the item across all markets in the previous month. Empty for 341 rows |
| `lkr_per_usd` | float | Exchange rate for the month (LKR per 1 USD). Kept in the dataset but not used by the final model |
| `rain_mm` | float | Total rainfall at the market that month, mm |
| `rain_prev_month_mm` | float | Total rainfall the previous month, mm |
| `rain_3m_mm` | float | Total rainfall over this month and the two before it, mm (empty for the first row, January 2004) |
| `temp_mean_c` | float | Average daily temperature that month, °C |

## Companion file: weather normals

[`data/processed/weather_normals.csv`](data/processed/weather_normals.csv), 516 rows:

| Column | Type | Description |
|---|---|---|
| `market_id` | int | WFP market ID |
| `month_num` | int | Month, 1–12 |
| `rain_normal_mm` | float | Average total rainfall for that month, 2004–2022, mm |
| `temp_normal_c` | float | Average daily temperature for that month, 2004–2022, °C |

## Known limitations

- **Uneven coverage over time.** Most records are from 2023–2025. Before 2015 there are often only a few markets and items per month, and 2013–2014, 2018–2019 and 2021 are very sparse.
- **Prices are as reported.** WFP marks all records as "actual" observed prices, but collection methods may differ between sources and years.
- **Weather is modelled, not measured.** Open-Meteo values are reanalysis estimates for the market's coordinates, not readings from a local weather station.
- **The exchange rate is derived** from WFP's USD conversion, not taken directly from the Central Bank of Sri Lanka. It matches the known trend (about 100 LKR/USD in 2004, about 320 after the 2022 crisis).
- **Units differ between items,** so prices are only comparable within the same item.
- **Not every market reports every item every month,** which is why some lag values are empty.

## Licence and attribution

Contains data from the World Food Programme (CC BY-IGO) and weather data by Open-Meteo.com (CC BY 4.0). Please credit both when reusing.
