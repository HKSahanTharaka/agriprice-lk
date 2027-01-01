# AgriPrice LK

Student project: next-reporting-week vegetable retail price forecasting in main markets in Colombo District. Phase 1 collects published DCS price observations. No trained model yet.

Source: https://www.statistics.gov.lk/InflationAndPrices/StaticalInformation/RetailPrices

## Setup

Use Python 3.11, create and activate a virtual environment, then run:

```sh
python -m pip install -r requirements.txt
python src/collect_data.py --sample
python src/collect_data.py --start-year 2024 --end-year 2026
```

Inspect `data/processed/sample_vegetable_prices.csv` first. Compare against the original PDF. Full collection writes `vegetable_prices.csv` and `collection_issues.csv`. Downloaded PDFs are cached under `data/raw`. The parser conservatively skips incomplete or unexpected rows. Review failures and sample-check multiple reports before training. Four DCS reporting weeks per month are used; no ISO weeks or exact dates are inferred.

Dataset publishing: verify DCS redistribution permission before making extracted data public. Add the final dataset link and update the data card after collection. Do not publish source PDFs without permission. Generated CSVs are excluded from Git until reviewed and cleared for publication.
