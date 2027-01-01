# AgriPrice LK — dataset card

## Source and scope
Department of Census and Statistics (DCS), Sri Lanka: weekly open-market average retail prices for selected items in main markets in Colombo District. Original reports: https://www.statistics.gov.lk/Resource/en/InflationAndPrices/retail/ (individual PDF URLs in the dataset). Archive: https://www.statistics.gov.lk/InflationAndPrices/StaticalInformation/RetailPrices . The study uses four DCS reporting periods per month, not ISO weeks. Prices are nominal LKR per kilogram, not individual market or transaction prices.

## Collection and correction
2024-01-W1 to 2026-12-W4; 15 vegetable categories; 144 periods; 2,160 corrected observations. The initial collector extracted 2,145 records and rejected January 2024 W4 because the report title says January 2023. The table current-period header says January 2024. All 15 values were recovered from that current-period column, verified against the previous-period column in the February 2024 W1 report, and neighbouring values checked against the initial CSV. The original collection issue log remains unchanged. `verified_recovery.csv` records the correction. No synthetic values, imputation or outlier deletion. Other records were validated structurally; a full independent transcription audit of every report was not performed.

## Clean dataset: vegetable_prices_clean.csv
- `period`, `year`, `month`, `week_of_month`: DCS reporting calendar.
- `period_id`: year × 48 + (month − 1) × 4 + week − 1; consecutive reporting-period index.
- `vegetable`: standardized category (15 values); `source_item`: original report label (e.g. Cabbagge Seed).
- `price_lkr_per_kg`: published average retail price in nominal LKR/kg.
- `source_url`: original report PDF.
- `quality_flag`: as_collected or verified_source_recovery.
- `verification_url`, `quality_note`: supplementary provenance for recovered rows; blank otherwise (not missing prices).

## Supervised derivative: ml_dataset.csv
2,100 rows, 140 target periods. `period` and `period_id` identify the forecast origin, `target_period` and `target_period_id` identify the next DCS reporting period. `split` is train (targets 2024–2025), validation (Jan–Jun 2026), or test (Jul–Dec 2026). Features: `vegetable`, `current_price`, `lag_1`, `lag_2`, `lag_3` (prices in LKR/kg), `rolling_mean_4`, `rolling_std_4` (population standard deviation), `price_change_pct` (100 × (current/lag_1 − 1)), `target_month_sin`, `target_month_cos` (cyclic month encodings), `target_week_of_month`. Label: `next_period_price` (LKR/kg). The latest 15 input rows are saved separately without labels. Metadata and labels must not be used as features.

## Limitations and intended use
Colombo District market averages only; not representative of every market in Sri Lanka. Only 15 commodities and three years; seasonality evidence is limited. No explicit weather, supply, transport or inflation inputs. Extreme prices may be genuine and are retained. Forecasts are for the next DCS reporting period after the current price is available, not necessarily exactly seven days or a known publication date. Source dates and availability are assumed to correspond to their reporting periods; actual publication timestamps are not tracked. This is an educational forecasting project, not a guarantee of future prices.

## Publication
Dataset public link: TO BE ADDED after publication. DCS redistribution permission/licence for this particular derivative dataset has not been established here. Confirm permission or applicable terms before publishing and retain attribution; contact the data owner or lecturer if unclear. The public dataset link is a compulsory assignment deliverable.
