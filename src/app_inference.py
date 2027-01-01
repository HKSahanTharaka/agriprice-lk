"""UI-independent inference for AgriPrice LK; same features as Phase 2."""
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
from catboost import Pool
from .preprocess import FEATURES, period_id, period_label

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'models/catboost_model.pkl'


def load_bundle(path=MODEL):
    # Pickle can execute code: load only the trusted locally trained project file.
    with Path(path).open('rb') as f:
        bundle = pickle.load(f)
    if (bundle['model_name'] != 'CatBoost Change' or bundle['prediction_mode'] != 'change'
            or bundle['role'] != 'deployment' or bundle['features'] != FEATURES):
        raise ValueError('Expected the Phase 3 CatBoost Change deployment bundle.')
    return bundle


def build_features(vegetable, year, month, week, prices):
    """prices = [current, lag1, lag2, lag3]; origin is a DCS reporting period."""
    p = np.asarray(prices, dtype=float)
    if p.shape != (4,) or not np.isfinite(p).all() or not (p > 0).all():
        raise ValueError('Provide four finite, strictly positive prices.')
    if not isinstance(year, (int, np.integer)) or not 1 <= year <= 9998 or month not in range(1, 13) or week not in range(1, 5):
        raise ValueError('Invalid DCS reporting period.')
    origin = period_id(year, month, week)
    target = origin + 1
    target_month = (target % 48) // 4 + 1
    angle = 2 * np.pi * (target_month - 1) / 12
    frame = pd.DataFrame([dict(vegetable=vegetable, current_price=p[0], lag_1=p[1], lag_2=p[2], lag_3=p[3],
        rolling_mean_4=p.mean(), rolling_std_4=p.std(ddof=0), price_change_pct=100*(p[0]/p[1]-1),
        target_month_sin=np.sin(angle), target_month_cos=np.cos(angle), target_week_of_month=target % 4 + 1)])[FEATURES]
    if not np.isfinite(frame[FEATURES[1:]].to_numpy()).all():
        raise ValueError('Computed feature values are not finite.')
    return frame, period_label(target)


def history_window(history, vegetable):
    q = history.loc[history.vegetable.eq(vegetable)].sort_values('period_id').tail(4)
    if len(q) != 4 or not np.all(np.diff(q.period_id) == 1):
        raise ValueError('Four consecutive historical observations are required.')
    return q.iloc[::-1].reset_index(drop=True)


def infer(bundle, frame):
    """Live model inference. No clipping or rounding before evaluation."""
    X = frame[bundle['features']]
    change = np.asarray(bundle['model'].predict(X, thread_count=1), dtype=float)
    final = X.current_price.to_numpy(dtype=float) + change
    if not np.isfinite(final).all():
        raise ValueError('Model returned a non-finite forecast.')
    return final, change


def explain(bundle, frame):
    """Native Tree SHAP: explains price adjustment, not the direct price anchor."""
    X = frame[bundle['features']]
    pool = Pool(X, cat_features=['vegetable'])
    raw = bundle['model'].get_feature_importance(pool, type='ShapValues', thread_count=1)
    final, change = infer(bundle, X)
    base, contributions = raw[:, -1], raw[:, :-1]
    np.testing.assert_allclose(base + contributions.sum(axis=1), change, atol=1e-8, rtol=1e-9)
    return final, change, base, pd.DataFrame(contributions, columns=bundle['features'], index=X.index)
