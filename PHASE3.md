# AgriPrice LK — Phase 3

Merge this ZIP into the existing project root. Keep the Phase 1 and 2 scripts, data and results. The Phase 3 ZIP does not replace the datasets. Run Phase 2 preprocessing if `data/processed/ml_dataset.csv` or `latest_forecast_inputs.csv` is absent.

## Reproduce

```bash
python -m pip install -r requirements-phase3.txt
python src/train_model.py
python src/forecast.py
```

Tested with Python 3.13.5 and the pinned core packages. Python 3.11 is also a suitable target for these package requirements, but regenerate and verify the models in your own environment. Only unpickle trusted files. Merge dependencies into the main requirements.txt before final submission (retain requests, beautifulsoup4 and pdfplumber from Phase 1).

Run `notebooks/03_model_training_and_evaluation.ipynb` in the project venv. The notebook displays saved results by default; set RUN_TRAINING=True to rerun the full experiment.

## Experiment

- Split on target reporting period: train 1,380 rows, validation 360, test 360. Forecasts use observed prices up to the forecast origin, so this is a rolling one-period-ahead evaluation, not a fixed six-month forecast.
- Three expanding-window folds on training data only; hold all 15 vegetables together in every target period. Select parameters by mean fold MAE. Persistence/OLS are untuned; Random Forest has six parameter settings; each CatBoost formulation has 16. There are 120 fold evaluations, including the baselines.
- CatBoost accepts the vegetable column as categorical; the one-hot threshold is 15. CatBoost Change fits `next_period_price - current_price` with RMSE loss; inference adds current_price back. CatBoost Direct fits the price itself.
- Select the model using Jan–Jun 2026 validation MAE **before** examining July–Dec 2026 test predictions. CatBoost Change wins validation (36.17 LKR/kg MAE). Freeze its settings: depth 5, 150 iterations, learning_rate .03, l2_leaf_reg 10. Refit every candidate on training+validation; score the holdout.
- Test MAE 29.63 LKR/kg, RMSE 54.23 LKR/kg, R² .94935 and MAPE 4.778%. Persistence MAE 30.40; relative MAE improvement 2.51%. This is a modest observed improvement, not evidence of statistical significance. CatBoost Change has lower MAE than persistence on 10/15 vegetables. CV MAE is marginally worse than persistence (47.03 vs 46.99).
- Two artifact roles: `models/catboost_evaluation_model.pkl` trained through 2026-06-W4, for test evaluation and Phase 4 SHAP; `models/catboost_model.pkl` refit through 2026-12-W4, for future forecasts. `selected_*.pkl` are equivalent role-specific aliases here. Each pickle contains a dict with model, feature list, prediction mode, training cutoff and versions. Do NOT use the deployment refit to reproduce test metrics. The smoke test uses the deployment model on the latest inputs for 2027-01-W1; outputs are forecasts, not actuals.

## Results and limitations

`results/cv_folds.csv`, `cv_results.csv`, `validation_metrics.csv`, `test_metrics.csv`, `test_metrics_by_vegetable.csv`, `test_predictions.csv`, `model_selection.json`, `training_summary.json`, and six figures document the experiment. `latest_forecasts.csv` is a smoke-test output. The training summary includes an SHA-256 fingerprint of the input CSV. The small data window, absence of exogenous variables, correlated features, one geographical area, and temporal dependence limit generalizability. Do not claim causal effects or 95% prediction accuracy from R². Dataset redistribution permission remains to be checked before public publishing. The results and predictions are based on supplied Phase 2 data; audit original source extraction if anything seems inconsistent.

## References for your report

- CatBoost documentation: https://catboost.ai/docs/en/concepts/python-reference_catboostregressor
- Parameter tuning: https://catboost.ai/docs/en/concepts/parameter-tuning
- Categorical features: https://catboost.ai/docs/en/features/categorical-features
- Scikit-learn regression metrics: https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics
- Time-series validation: https://scikit-learn.org/stable/modules/cross_validation.html#time-series-split

Read the code and reproduce results yourself before committing. AI support must be acknowledged and understood according to your lecture brief.
