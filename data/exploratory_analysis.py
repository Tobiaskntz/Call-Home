"""Descriptive EDA of the cleaned market data; no execution backtest yet.
Run from the repository root: python -m data.exploratory_analysis
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # Save figures without opening GUI windows.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from config.parameters import (
    TICKER, EQUITY_ETF, BOND_ETF, BLOCK_ADV_MULTIPLE, BLOCK_ADV_SENSITIVITIES,
)

REQUIRED = ['stock_close', 'stock_adj_close', 'stock_volume', 'stock_split',
            'stock_total_log_return', 'equity_adj_close', 'bond_adj_close',
            'adv_20', 'vol_annual_20']


def load_clean(path):
    df = pd.read_csv(path, parse_dates=['Date']).set_index('Date').sort_index()
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    if df.empty or df.index.has_duplicates or df.index.hasnans:
        raise ValueError('Empty data or invalid/duplicate session dates')
    df = df[REQUIRED].apply(pd.to_numeric, errors='raise')
    if np.isinf(df.to_numpy()).any():
        raise ValueError('Infinite values in cleaned data')
    base = ['stock_close', 'stock_adj_close', 'stock_volume',
            'equity_adj_close', 'bond_adj_close']
    if df[base].isna().any().any() or (df[base] <= 0).any().any():
        raise ValueError('Invalid price or volume')
    return df


def prepare_features(df):
    out = df.copy()
    r = out['stock_total_log_return']
    for days in (63, 252):
        out[f'vol_annual_{days}'] = r.rolling(days, min_periods=days).std().shift(1) * np.sqrt(252)
    out['relative_volume'] = out['stock_volume'] / out['adv_20'].where(out['adv_20'] > 0)
    out['absolute_return'] = r.abs()
    out['dollar_adv_proxy'] = out['adv_20'] * out['stock_close'].shift(1)
    return out


def calculate_summary(df, multiples):
    r = df['stock_total_log_return'].dropna()
    if len(r) < 3 or r.std() <= 0:
        raise ValueError('Insufficient nonconstant return observations')
    pair = df[['relative_volume', 'absolute_return']].dropna()
    if len(pair) < 3:
        raise ValueError('Insufficient aligned volume/return observations')
    jb = stats.jarque_bera(r)
    rows = [('sessions', len(df)), ('return_observations', len(r)),
            ('daily_mean_pct', 100 * r.mean()), ('daily_std_pct', 100 * r.std()),
            ('annualized_vol_pct', 100 * r.std() * np.sqrt(252)),
            ('skewness', r.skew()), ('excess_kurtosis', r.kurt()),
            ('jarque_bera_stat', jb.statistic), ('jarque_bera_pvalue', jb.pvalue),
            ('return_quantile_01_pct', 100 * r.quantile(.01)),
            ('return_quantile_05_pct', 100 * r.quantile(.05)),
            ('volume_abs_return_pearson', pair.corr(method='pearson').iloc[0, 1]),
            ('volume_abs_return_spearman', pair.corr(method='spearman').iloc[0, 1]),
            ('median_adv_shares', df['adv_20'].median()),
            ('latest_adv_shares', df['adv_20'].dropna().iloc[-1]),
            ('median_dollar_adv_proxy_usd', df['dollar_adv_proxy'].median())]
    for m in multiples:
        block = m * df['dollar_adv_proxy'].dropna()
        rows.extend([(f'block_{m:g}_adv_median_usd', block.median()),
                     (f'block_{m:g}_adv_latest_usd', block.iloc[-1])])
    return pd.DataFrame(rows, columns=['metric', 'value'])


def generate_eda(df, figure_dir, csv_dir, ticker=TICKER):
    df = prepare_features(df)
    multiples = sorted(set((.5, 2, BLOCK_ADV_MULTIPLE, *BLOCK_ADV_SENSITIVITIES)))
    summary = calculate_summary(df, multiples)
    figure_dir, csv_dir = Path(figure_dir), Path(csv_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(figure_dir / f'{ticker}_{name}.png', dpi=180, bbox_inches='tight')
        plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    axes[0].plot(df.index, df['stock_close'], label='Close (split-adjusted)')
    axes[0].set_yscale('log')
    axes[0].set(title=f'{ticker} historical price', ylabel='USD (log scale)')
    axes[0].legend()
    for col, label in [('stock_adj_close', ticker), ('equity_adj_close', EQUITY_ETF), ('bond_adj_close', BOND_ETF)]:
        axes[1].plot(df.index, 100 * df[col] / df[col].iloc[0], label=label)
    axes[1].set_yscale('log')
    axes[1].set(title='Total return indices', ylabel='Base 100 (log scale)')
    axes[1].legend()
    save(fig, '01_price')

    r = 100 * df['stock_total_log_return'].dropna()
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.hist(r, bins=70, density=True, alpha=.65, label='Observed returns')
    x = np.linspace(r.min(), r.max(), 500)
    ax.plot(x, stats.norm.pdf(x, r.mean(), r.std()), label='Fitted normal')
    ax.set(title=f'{ticker} daily log returns', xlabel='Return (%)', ylabel='Density')
    ax.legend()
    save(fig, '02_returns')

    fig, ax = plt.subplots(figsize=(11, 5))
    for days in (20, 63, 252):
        ax.plot(df.index, 100 * df[f'vol_annual_{days}'], label=f'{days} sessions')
    ax.set(title='Trailing annualized volatility (lagged one session)', ylabel='Volatility (%)')
    ax.legend()
    save(fig, '03_volatility')

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(df.index, df['stock_volume'] / 1e6, alpha=.3, label='Daily volume')
    ax.plot(df.index, df['adv_20'] / 1e6, label='Trailing 20-session ADV')
    for i, d in enumerate(df.index[df['stock_split'] > 0]):
        ax.axvline(d, linestyle='--', alpha=.5, label='Split' if i == 0 else None)
    ax.set(title='Trading volume (Yahoo share units)', ylabel='Million shares')
    ax.legend()
    save(fig, '04_volume_adv')

    pair = df[['relative_volume', 'absolute_return']].dropna()
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.scatter(pair['relative_volume'], 100 * pair['absolute_return'], s=9, alpha=.25)
    pearson = pair.corr(method='pearson').iloc[0, 1]
    spearman = pair.corr(method='spearman').iloc[0, 1]
    ax.set(title=f'Volume vs absolute return | Pearson={pearson:.3f}, Spearman={spearman:.3f}',
           xlabel='Daily volume / prior ADV', ylabel='Absolute daily log return (%)')
    save(fig, '05_volume_return')

    fig, ax = plt.subplots(figsize=(11, 5))
    for m in multiples:
        ax.plot(df.index, m * df['dollar_adv_proxy'] / 1e9, label=f'{m:g} ADV')
    ax.set_yscale('log')
    ax.set(title='Illustrative block value (prior close x prior ADV)', ylabel='USD billions (log scale)')
    ax.legend()
    save(fig, '06_block_value')

    summary.to_csv(csv_dir / f'{ticker}_eda_summary.csv', index=False)
    print(summary.to_string(index=False))
    print(f'Saved six figures to {figure_dir}')
    print(f'Saved summary to {csv_dir}')
    return summary


def main():
    if not TICKER:
        raise ValueError('Set TICKER in config/parameters.py')
    root = Path(__file__).resolve().parents[1]
    df = load_clean(root / 'data' / 'processed' / f'{TICKER}_clean.csv')
    generate_eda(df, root / 'results' / 'figures', root / 'results' / 'csv')


if __name__ == '__main__':
    main()
