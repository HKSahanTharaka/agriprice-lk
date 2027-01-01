# AgriPrice LK — Phase 5: Streamlit application

This ZIP is an overlay for the existing Phase 1–4 repository, not a standalone project. Copy its contents (including the hidden `.streamlit` directory) into the repository root. It does not replace the dataset, model, earlier source files or results.

## Install and run

Use the same virtual environment that successfully ran Phase 4 (Python 3.11–3.13 is recommended, with the existing Phase 3 pins). From the repository root:

```bash
python -m pip install -r requirements-phase5.txt
python -m unittest discover -s tests -p test_app_inference.py
python -m unittest discover -s tests -p test_streamlit_app.py
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Visit http://localhost:8501. Press Ctrl+C in the terminal to stop the server. The UI smoke test requires Streamlit and should pass before the viva. If port 8501 is occupied use 8502 and visit that port instead. If an artifact is missing, check the file list below and rerun the appropriate earlier phase. The app uses local files only and does not require internet access after dependencies are installed. Restart Streamlit after regenerating artifacts.

## Required existing artifacts

- `src/preprocess.py` (feature names and DCS period arithmetic)
- `data/processed/vegetable_prices_clean.csv`, `latest_forecast_inputs.csv`
- `models/catboost_model.pkl` (trusted deployment bundle, CatBoost Change)
- `results/test_metrics.csv`, `test_predictions.csv`, `test_metrics_by_vegetable.csv`
- `results/shap/global_shap_importance.csv`
- `results/figures/shap_beeswarm.png` (optional)
- `requirements-phase3.txt`, `requirements-phase4.txt` (dependency chain)
- `results/latest_forecasts.csv` (required only by the inference tests)

## Six pages

1. Overview: live batch inference for all 15 vegetables; metrics, chart, table and CSV export.
2. Price forecasting: default four latest observations or manual input for four consecutive DCS periods. The forecast origin must not precede the deployment training cutoff. Live prediction, SHAP and CSV export. Manual input is a hypothetical scenario and the UI warns if a price is outside the selected vegetable's observed range.
3. Historical analysis: select vegetables and a range of years; chronological price trends, descriptive statistics and monthly averages.
4. Model performance: aggregate test metrics, comparison, vegetable-specific test forecasts and errors. This is frozen Phase 3 evaluation data, not performance of the refitted deployment model on unseen data.
5. Explainability: held-out global SHAP importance, optional beeswarm, and live local explanation of the latest forecast for any vegetable.
6. About & dataset: source, study coverage, methodology, limitations and tuned parameters.

## How inference works

`src/app_inference.py` imports the original `FEATURES`, `period_id` and `period_label` from Phase 2. Input prices are ordered `[current, lag1, lag2, lag3]`. It calculates population rolling standard deviation (ddof=0), rolling mean, percentage change and sine/cosine of the **target** month. The target is the next DCS reporting period (4 per month, not ISO weeks). All features are ordered exactly as expected by CatBoost. The model predicts a price change, which is added to the current price. No retraining is performed in the app. Native CatBoost SHAP explains the change: expected output + sum of contributions equals raw model output. The current price is added separately.

## Verified checks

Backend unit tests passed in Python 3.13.5 with CatBoost 1.2.8, NumPy 2.3.5, pandas 2.2.3 and the actual prior artifacts. All 15 engineered rows and forecasts matched Phase 2–3; SHAP additivity error was at most 2.84e-14. Changing manual carrot current price from 500 to 650, holding 450/400/350 fixed, changed the forecast from 516.39 to 678.51 LKR/kg. Invalid prices and month/year rollover were checked. Test MAE and RMSE were reproduced from saved predictions for all five model configurations. Python syntax was checked. Streamlit is not installed in the authoring environment and dependency download was blocked by network/DNS, so actual Streamlit runtime/rendering and its UI smoke test were not verified there. Run both test commands locally.

## Demo

Open Price forecasting; select Carrot and Latest historical prices. Expected forecast: 879.95 LKR/kg from 918.26, target 2027-01-W1. Switch to Manual price inputs and change the current price: prediction and SHAP bars should update. Then show Model performance and Explainability. The app has no external API and never fetches live prices. Forecasts are not guarantees and SHAP bars are not prediction intervals.

## Git and submission

Commit app.py, src/app_inference.py, tests, .streamlit/config.toml, requirements-phase5.txt and this guide. Do not publish source data or derived row-level artifacts before clarifying DCS redistribution terms. Public cloud deployment is optional and requires the needed artifacts to be available to the deployed app under applicable permissions. Local deployment is the required minimum. Use your own real commit history and verify all results yourself before submission.
