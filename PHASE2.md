# Phase 2 — Run instructions

Copy the contents of this folder into your existing AgriPrice LK project (do not create a nested Git repository). Keep your original `data/processed/vegetable_prices.csv` and `collection_issues.csv`. This package includes the generated outputs as a reproducibility reference, but not the original CSVs. The existing starter `.gitignore` excludes generated CSVs by default. Keep that restriction until dataset redistribution permission is established; then explicitly publish the approved final dataset and update the links in your README and report.

With your existing virtual environment active, run from the project root:

```bash
python -m pip install -r requirements-phase2.txt
python src/preprocess.py
python src/eda.py
```

Open `notebooks/02_preprocessing_and_eda.ipynb` in VS Code, choose `.venv` as the kernel, and Run All. The notebook invokes the same scripts, avoiding two divergent implementations. EDA uses 2024–2025 only; validation/test data are kept for model assessment. Data quality checks cover all periods. The script fixes only the verified January 2024 W4 title error and rejects any unresolved gaps rather than filling them silently.

Expected: 2160 cleaned rows, 2100 supervised rows; train 1380, validation 360, test 360. 15 latest forecast inputs without labels. No trained model or performance metrics yet. The 2026 test set must not be used for tuning. Use the explicit FEATURES list from `src/preprocess.py`; never train using all numeric columns indiscriminately. During model development, cross-validation folds must group by target reporting period, not individual vegetable rows. A forecast for each period assumes actual prices through its origin are available.

Commit genuine work after reviewing and rerunning the code:

```bash
git add src/preprocess.py src/eda.py notebooks/02_preprocessing_and_eda.ipynb data/DATA_CARD.md PHASE2.md requirements-phase2.txt results/preprocessing_summary.json
git commit -m "Recover verified prices and engineer chronological forecasting features"
git push
```

`data/DATA_CARD.md` is an updated draft; verify the source, limitations and publication status before submitting.
