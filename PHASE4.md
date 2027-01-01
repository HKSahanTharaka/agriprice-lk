# Phase 4 — Explainable AI with Tree SHAP

## Setup and execution
Merge this package into the same repository as Phases 1–3. Do not overwrite the previous datasets, model files, or requirements-phase3.txt. Activate the existing Python environment, then run from the project root:

```bash
python -m pip install -r requirements-phase4.txt
python src/explain_model.py
```

Open `notebooks/04_shap_explainability.ipynb`, select the existing project environment as kernel, and run all cells. The notebook reads generated artifacts by default; `REGENERATE = True` reruns the script. The package was tested with Python 3.13.5, CatBoost 1.2.8 and SHAP 0.50.0. Only load locally generated/trusted pickle files.

## Method
- Global analysis: 360 held-out examples, 24 target periods July–December 2026, using `catboost_evaluation_model.pkl`, trained through June 2026 W4.
- Local future explanations: 15 January 2027 W1 inputs, using `catboost_model.pkl`, retrained through December 2026 W4.
- CatBoost native Tree SHAP (`get_feature_importance(..., type='ShapValues')`), SHAP package for beeswarm and waterfall plots. No training or tuning in Phase 4.
- Raw model output is the predicted change in LKR/kg. SHAP base + sum of feature attributions = predicted change; current price + predicted change = final forecast. The base value is the model's expected output under the native SHAP reference, not an average market price.
- Verify additivity numerically and compare reconstructed final forecasts against the saved Phase 3 results (if available).

## Findings from the supplied Phase 3 artifacts
The highest mean absolute SHAP attribution is recent percentage price change (4.4439 LKR/kg), followed by target month sine (3.5586) and rolling mean (2.6398). Positive recent price changes had mean signed attribution +4.4710 (192 rows), and negative recent changes had mean -4.2279 (168 rows). This is consistent with a short-term momentum component in the learned adjustment; it is not proof of causal price momentum. High rolling means generally had negative attributions in the beeswarm. Calendar encodings jointly describe target month; individual sine/cosine signs are not interpretable as a simple month ordering.

The small current_price SHAP importance (0.8706) applies only to the learned adjustment: the forecast also explicitly includes current_price with coefficient 1. A low SHAP value here does not imply current price is unimportant to the full forecasting system. Correlated/derived features may share attribution; ranks do not prove that removing a feature is harmless. Global attributions characterize this test window, not necessarily future seasons.

Local example: Carrot, January 2027 W1: 918.26 + (-38.310934) = 879.949066 LKR/kg. Deployment SHAP base is +0.408451; feature sum is -38.719385. Biggest negative contributions are target week of month (-7.6568), rolling mean (-6.0216), lag 3 (-5.7125). The current price is added separately. Green Chillies: 1293.48 -> 1216.59; Cucumber: 348.33 -> 353.89. These are forecasts, not observed prices.

Failure example: Green Chillies July 2026 W2: current 1118.52, forecast 1101.79, actual 1429.31, absolute error 327.52. Recent percentage change attribution +16.81 was outweighed by other negative attributions, notably rolling mean (-9.31), lag 3 (-7.64), lag 2 (-5.77). SHAP explains why the model predicted a decline, not why the actual price rose. External drivers are not measured; do not infer a specific real-world cause.

Additivity max absolute reconstruction error: 2.842e-14 LKR/kg for both samples. All saved Phase 3 predictions matched. Test expected adjustment -1.208658; deployment expected adjustment +0.408451. They differ because the model was refitted with additional history.

## Outputs
`results/shap/`: global_shap_importance.csv, shap_by_vegetable.csv (rows = vegetable_group), test_shap_values.csv, latest_shap_values.csv, shap_summary.json. The summary contains a row-level failure example. `results/figures/`: eight `shap_*.png` plots (global importance, beeswarm, recent-change dependence, heatmap, three forecast waterfalls and the largest-error waterfall).

## Version control and limitations
Keep row-level attribution CSVs, failure example summary and plots/notebooks revealing source price observations local until dataset redistribution terms are clarified. Commit your script, requirements, documentation and aggregate results as permitted, with a genuine progress commit. The notebook has no embedded outputs in the distributed file; execute it locally. If results differ from the supplied artifacts, check the model version, dataset, and Phase 3 results before reporting. Do not tune on the held-out set after seeing its explanations. SHAP is a model attribution technique, not a causal explanation, a confidence interval, or an accuracy metric. References:
- https://catboost.ai/docs/en/concepts/shap-values
- https://catboost.ai/docs/en/concepts/python-reference_catboostregressor_get_feature_importance
- https://shap.readthedocs.io/en/stable/example_notebooks/api_examples/plots/beeswarm.html
- https://shap.readthedocs.io/en/stable/example_notebooks/api_examples/plots/waterfall.html
