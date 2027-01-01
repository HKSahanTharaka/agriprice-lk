"""AgriPrice LK: documented correction, validation and causal feature engineering."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'processed'
RESULTS = ROOT / 'results'
SOURCE = 'https://www.statistics.gov.lk/Resource/en/InflationAndPrices/retail/'
REPAIR_PERIOD = '2024-01-W4'
FEATURES = ['vegetable', 'current_price', 'lag_1', 'lag_2', 'lag_3',
            'rolling_mean_4', 'rolling_std_4', 'price_change_pct',
            'target_month_sin', 'target_month_cos', 'target_week_of_month']
TARGET = 'next_period_price'
# Transcribed from January W4 current column; verified against February W1 previous column.
# Tuple: Jan W3, Jan W4, Feb W1. The neighbouring values are checked against the input.
VERIFIED = {
    'Beetroot': (959.00, 863.08, 677.60),
    'Bitter Gourd': (663.68, 650.00, 640.00),
    'Brinjal': (868.55, 773.85, 565.71),
    'Cabbage Seed': (945.77, 748.15, 660.71),
    'Capsicum': (1096.73, 1112.50, 1387.62),
    'Carrot': (2078.26, 1333.85, 1175.86),
    'Cucumber': (237.04, 224.83, 205.52),
    'Green Beans': (1225.83, 911.85, 857.24),
    'Green Chillies': (1404.17, 1325.00, 1455.60),
    'Leeks': (704.80, 654.81, 637.69),
    'Long Beans': (581.09, 529.96, 473.50),
    'Okra': (571.67, 551.48, 531.67),
    'Red Pumpkin': (266.92, 272.59, 376.54),
    'Snake Gourd': (532.38, 552.38, 505.93),
    'Tomato No. 1': (625.19, 777.04, 910.80),
}


def period_id(year, month, week):
    return year * 48 + (month - 1) * 4 + week - 1


def period_label(pid):
    year, offset = divmod(int(pid), 48)
    month, week = divmod(offset, 4)
    return f'{year:04d}-{month + 1:02d}-W{week + 1}'


def validate(raw):
    required = ['period', 'year', 'month', 'week_of_month', 'period_id', 'vegetable',
                'source_item', 'price_lkr_per_kg', 'source_url']
    if not set(required).issubset(raw.columns):
        raise ValueError('Required columns are missing')
    if raw[required].isna().any().any():
        raise ValueError('Null cells in source data')
    if raw.duplicated(['period_id', 'vegetable']).any():
        raise ValueError('Duplicate vegetable-period rows')
    if not raw.month.between(1, 12).all() or not raw.week_of_month.between(1, 4).all():
        raise ValueError('Invalid calendar fields')
    expected = period_id(raw.year, raw.month, raw.week_of_month)
    if not expected.eq(raw.period_id).all() or not raw.period.eq(raw.period_id.map(period_label)).all():
        raise ValueError('Inconsistent period labels or identifiers')
    if not np.isfinite(raw.price_lkr_per_kg).all() or not raw.price_lkr_per_kg.gt(0).all():
        raise ValueError('Invalid prices')
    if set(raw.vegetable) != set(VERIFIED):
        raise ValueError('Unexpected vegetable categories')
    if not raw.year.between(2024, 2026).all():
        raise ValueError('Unexpected year outside fixed study window')


def repair(raw):
    validate(raw)
    df = raw.copy()
    df['quality_flag'] = 'as_collected'
    df['verification_url'] = ''
    df['quality_note'] = ''
    records = []
    for vegetable, (before, value, after) in VERIFIED.items():
        prev = df[(df.period == '2024-01-W3') & (df.vegetable == vegetable)].iloc[0]
        nxt = df[(df.period == '2024-02-W1') & (df.vegetable == vegetable)].iloc[0]
        if not np.isclose(prev.price_lkr_per_kg, before, rtol=0, atol=0.001) or not np.isclose(nxt.price_lkr_per_kg, after, rtol=0, atol=0.001):
            raise ValueError(f'Neighbouring source values disagree: {vegetable}')
        found = df[(df.period == REPAIR_PERIOD) & (df.vegetable == vegetable)]
        if not found.empty:
            if not np.isclose(found.iloc[0].price_lkr_per_kg, value, rtol=0, atol=0.001):
                raise ValueError(f'Existing repaired value differs: {vegetable}')
            continue
        records.append(dict(period=REPAIR_PERIOD, year=2024, month=1, week_of_month=4,
            period_id=period_id(2024, 1, 4), vegetable=vegetable, source_item=prev.source_item,
            price_lkr_per_kg=value, source_url=SOURCE+'DCSB-WRP-2024-01-W4.pdf',
            quality_flag='verified_source_recovery', verification_url=SOURCE+'DCSB-WRP-2024-02-W1.pdf',
            quality_note='January PDF title says 2023; current column says 2024; February W1 previous column matches.'))
    df = pd.concat([df, pd.DataFrame(records)], ignore_index=True) if records else df
    df = df.sort_values(['period_id', 'vegetable']).reset_index(drop=True)
    validate(df)
    grid = pd.MultiIndex.from_product([range(period_id(2024,1,1), period_id(2026,12,4)+1), sorted(VERIFIED)], names=['period_id','vegetable'])
    missing = grid.difference(pd.MultiIndex.from_frame(df[['period_id','vegetable']]))
    if len(missing):
        raise ValueError(f'Unresolved observations: {missing.tolist()}')
    return df, pd.DataFrame(records)


def make_features(clean):
    # The complete grid is verified above: shift(1) now means exactly one DCS reporting period.
    df = clean.sort_values(['vegetable','period_id']).copy()
    g = df.groupby('vegetable')['price_lkr_per_kg']
    df['current_price'] = df.price_lkr_per_kg
    for lag in (1, 2, 3):
        df[f'lag_{lag}'] = g.shift(lag)
    df['rolling_mean_4'] = g.transform(lambda s: s.rolling(4, min_periods=4).mean())
    df['rolling_std_4'] = g.transform(lambda s: s.rolling(4, min_periods=4).std(ddof=0))
    df['price_change_pct'] = 100 * (df.current_price / df.lag_1 - 1)
    df[TARGET] = g.shift(-1)
    df['target_period_id'] = df.period_id + 1
    df['target_period'] = df.target_period_id.map(period_label)
    df['target_year'] = df.target_period_id // 48
    df['target_month'] = (df.target_period_id % 48) // 4 + 1
    df['target_week_of_month'] = df.target_period_id % 4 + 1
    angle = 2 * np.pi * (df.target_month - 1) / 12
    df['target_month_sin'], df['target_month_cos'] = np.sin(angle), np.cos(angle)
    # Save latest inputs separately for a real forecast (target not yet observed).
    latest = df[df.period_id.eq(df.period_id.max())].dropna(subset=FEATURES)
    latest = latest[['period','period_id','target_period','target_period_id'] + FEATURES].reset_index(drop=True)
    supervised = df.dropna(subset=FEATURES + [TARGET]).copy()
    # Split by target period, not random rows or origin period.
    supervised['split'] = np.where(supervised.target_year < 2026, 'train',
        np.where(supervised.target_month <= 6, 'validation', 'test'))
    cols = ['period','period_id','target_period','target_period_id','split'] + FEATURES + [TARGET]
    supervised = supervised[cols].sort_values(['target_period_id','vegetable']).reset_index(drop=True)
    assert supervised.groupby('target_period_id').split.nunique().eq(1).all()
    assert supervised.groupby('target_period_id').size().eq(len(VERIFIED)).all()
    assert supervised.target_period_id.eq(supervised.period_id + 1).all()
    assert supervised.groupby('split').target_period_id.min()['validation'] > supervised.groupby('split').target_period_id.max()['train']
    assert supervised.groupby('split').target_period_id.min()['test'] > supervised.groupby('split').target_period_id.max()['validation']
    return supervised, latest


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(DATA / 'vegetable_prices.csv')
    clean, recovered = repair(raw)
    supervised, latest = make_features(clean)
    clean.to_csv(DATA / 'vegetable_prices_clean.csv', index=False)
    recovered.to_csv(DATA / 'verified_recovery.csv', index=False)
    supervised.to_csv(DATA / 'ml_dataset.csv', index=False)
    latest.to_csv(DATA / 'latest_forecast_inputs.csv', index=False)
    for split, group in supervised.groupby('split'):
        group.to_csv(DATA / f'{split}.csv', index=False)
    summary = {'original_rows':len(raw), 'recovered_rows':len(recovered), 'clean_rows':len(clean),
               'periods':int(clean.period.nunique()), 'vegetables':int(clean.vegetable.nunique()),
               'supervised_rows':len(supervised), 'latest_forecast_rows':len(latest),
               'splits':{s:{'rows':len(g),'periods':int(g.target_period.nunique()),'first_target':g.target_period.iloc[0], 'last_target':g.target_period.iloc[-1]} for s,g in supervised.groupby('split')},
               'features':FEATURES,'target':TARGET}
    (RESULTS / 'preprocessing_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary, indent=2))
    return clean, supervised, latest

if __name__ == '__main__':
    main()
