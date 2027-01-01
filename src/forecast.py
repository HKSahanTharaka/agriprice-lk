"""Smoke test for deployment: predict the next period using Phase 2 inputs."""
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
from train_model import FEATURES, predict
ROOT = Path(__file__).resolve().parents[1]

def main():
    # Only load a trusted, locally generated pickle file.
    with (ROOT/'models'/'selected_model.pkl').open('rb') as f:
        bundle = pickle.load(f)
    assert bundle['features'] == FEATURES and bundle['role']=='deployment'
    latest = pd.read_csv(ROOT/'data'/'processed'/'latest_forecast_inputs.csv')
    assert latest.period.nunique()==1 and latest.target_period.nunique()==1
    assert len(latest)==15 and latest.vegetable.nunique()==15
    assert latest.period.iloc[0]==bundle['trained_through']
    output = latest[['vegetable','period','target_period','current_price']].copy()
    output['forecast_lkr_per_kg'] = predict(bundle['model_name'],bundle['model'],latest)
    assert np.isfinite(output.forecast_lkr_per_kg).all()
    output.to_csv(ROOT/'results'/'latest_forecasts.csv',index=False)
    print('Model:',bundle['model_name'])
    print(output.round(2).to_string(index=False))
    return output

if __name__=='__main__': main()
