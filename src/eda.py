"""Exploratory analysis on 2024–2025 only (2026 reserved for validation/test)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from preprocess import ROOT, DATA, VERIFIED

FIG = ROOT / 'results' / 'figures'

def run_eda(clean):
    FIG.mkdir(parents=True, exist_ok=True)
    dev = clean.loc[clean.year < 2026].copy()
    stats = dev.groupby('vegetable').price_lkr_per_kg.agg(['count','mean','median','std','min','max'])
    stats['cv_pct'] = 100 * stats['std'] / stats['mean']
    stats.to_csv(ROOT/'results'/'eda_training_statistics.csv')
    print(stats.round(2).to_string())
    fig, ax = plt.subplots(figsize=(11,5))
    for name in ['Carrot','Green Chillies','Cucumber','Tomato No. 1']:
        s = dev[dev.vegetable.eq(name)].sort_values('period_id')
        ax.plot(s.period_id, s.price_lkr_per_kg,label=name)
    ticks = dev[['period_id','period']].drop_duplicates().sort_values('period_id').iloc[::12]
    ax.set_xticks(ticks.period_id, ticks.period, rotation=30, ha='right')
    ax.set(title='Selected vegetable prices | 2024–2025',ylabel='LKR/kg',xlabel='DCS reporting period')
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(FIG/'price_trends.png',dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(11,6))
    stats['mean'].sort_values().plot.barh(ax=ax)
    ax.set(title='Mean vegetable prices | 2024–2025',xlabel='LKR/kg',ylabel='Vegetable')
    fig.tight_layout(); fig.savefig(FIG/'mean_prices.png',dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(11,6))
    order = stats['median'].sort_values().index
    ax.boxplot([dev.loc[dev.vegetable.eq(v),'price_lkr_per_kg'] for v in order], vert=False)
    ax.set_yticks(range(1,len(order)+1),order)
    ax.set(title='Price distributions | 2024–2025',xlabel='LKR/kg')
    fig.tight_layout(); fig.savefig(FIG/'price_distributions.png',dpi=160); plt.close(fig)
    month = dev.pivot_table(index='vegetable',columns='month',values='price_lkr_per_kg',aggfunc='mean').reindex(sorted(VERIFIED))
    relative = month.div(month.mean(axis=1),axis=0)
    fig, ax = plt.subplots(figsize=(11,6))
    im=ax.imshow(relative,aspect='auto',cmap='RdBu_r',vmin=.5,vmax=1.5)
    ax.set_xticks(range(12),range(1,13)); ax.set_yticks(range(len(relative)),relative.index)
    ax.set(title='Monthly mean relative to vegetable mean | 2024–2025',xlabel='Month')
    fig.colorbar(im,ax=ax,label='Ratio to average'); fig.tight_layout(); fig.savefig(FIG/'monthly_patterns.png',dpi=160); plt.close(fig)
    return stats

if __name__ == '__main__':
    run_eda(pd.read_csv(DATA/'vegetable_prices_clean.csv'))
