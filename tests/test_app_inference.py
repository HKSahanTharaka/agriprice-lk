"""Run from project root: python -m unittest discover -s tests -p test_app_inference.py"""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.app_inference import load_bundle, build_features, history_window, infer, explain
from src.preprocess import FEATURES

ROOT=Path(__file__).resolve().parents[1]

class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle=load_bundle(ROOT/'models/catboost_model.pkl')
        cls.history=pd.read_csv(ROOT/'data/processed/vegetable_prices_clean.csv')
        cls.latest=pd.read_csv(ROOT/'data/processed/latest_forecast_inputs.csv')
        cls.forecasts=pd.read_csv(ROOT/'results/latest_forecasts.csv')

    def test_all_latest_features(self):
        rows=[]
        for veg in self.latest.vegetable:
            w=history_window(self.history,veg)
            x,target=build_features(veg,int(w.year.iloc[0]),int(w.month.iloc[0]),int(w.week_of_month.iloc[0]),w.price_lkr_per_kg.to_numpy())
            self.assertEqual(target,'2027-01-W1')
            rows.append(x)
        actual=pd.concat(rows,ignore_index=True)
        self.assertEqual(actual.vegetable.tolist(), self.latest.vegetable.tolist())
        np.testing.assert_allclose(actual[FEATURES[1:]],self.latest[FEATURES[1:]],rtol=1e-10,atol=1e-10)

    def test_forecasts_and_shap(self):
        final,change,base,shap=explain(self.bundle,self.latest)
        expected=self.latest[['vegetable']].merge(self.forecasts,on='vegetable',validate='one_to_one').forecast_lkr_per_kg
        np.testing.assert_allclose(final,expected,rtol=1e-10,atol=1e-8)
        np.testing.assert_allclose(self.latest.current_price+base+shap.sum(axis=1),final,atol=1e-8)
        self.assertTrue((final>0).all())
        print(f'15 live forecasts match Phase 3; max SHAP reconstruction error: {np.max(np.abs(base+shap.sum(axis=1)-change)):.3g}')

    def test_manual_inputs_change_prediction(self):
        x,_=build_features('Carrot',2026,12,4,[500,450,400,350])
        y,_=build_features('Carrot',2026,12,4,[650,450,400,350])
        a,*_=explain(self.bundle,x); b,*_=explain(self.bundle,y)
        self.assertNotAlmostEqual(a[0],b[0])
        print(f'Manual forecast changes from {a[0]:.2f} to {b[0]:.2f}')

    def test_invalid_input_and_rollover(self):
        for p in ([0,2,3,4],[-1,2,3,4],[float('nan'),2,3,4],[1,2,3]):
            with self.assertRaises(ValueError): build_features('Carrot',2026,12,4,p)
        for m,w,target in [(12,4,'2027-01-W1'),(1,4,'2026-02-W1'),(1,1,'2026-01-W2')]:
            _,label=build_features('Carrot',2026,m,w,[100,100,100,100]); self.assertEqual(label,target)

    def test_historical_metrics_consistency(self):
        q=pd.read_csv(ROOT/'results/test_predictions.csv')
        metrics=pd.read_csv(ROOT/'results/test_metrics.csv').set_index('model')
        for model, g in q.groupby('model'):
            e=g.actual-g.prediction
            self.assertEqual(len(g),360)
            self.assertAlmostEqual(e.abs().mean(),metrics.loc[model,'MAE'])
            self.assertAlmostEqual(np.sqrt((e**2).mean()),metrics.loc[model,'RMSE'])

if __name__=='__main__': unittest.main()
