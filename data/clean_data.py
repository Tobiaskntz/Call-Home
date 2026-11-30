"""Validate Yahoo CSVs and build a daily, point-in-time research dataset.

Yahoo equity Close is split-adjusted, not dividend-adjusted. Keep provider
share units throughout; verify volume/dividend units before execution models.
Run from repository root: python -m data.clean_data
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config.parameters import (
    TICKER, DATA_START, DATA_END, EQUITY_ETF, BOND_ETF,
    RISK_FREE_TICKER, VIX_TICKER, MARKET_TICKER, ADV_WINDOW,
)

VOL_WINDOW = 20
MAX_RATE_GAP = 3  # trading sessions


def load_series(path, required):
    """Strict schema, numeric values and unique, ordered session dates."""
    df = pd.read_csv(path, parse_dates=['Date'])
    if df.empty or df['Date'].isna().any():
        raise ValueError(f'{path.name}: empty data or invalid dates')
    if not pd.api.types.is_datetime64_any_dtype(df['Date']):
        raise ValueError(f'{path.name}: invalid date format')
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f'{path.name}: missing columns {sorted(missing)}')
    before = len(df)
    df = df.drop_duplicates()
    duplicates_removed = before - len(df)
    if df['Date'].duplicated().any():
        raise ValueError(f'{path.name}: conflicting duplicate dates')
    df = df.set_index('Date').sort_index()
    df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
    if df.index.has_duplicates:
        raise ValueError(f'{path.name}: duplicate session dates')
    df = df.loc[DATA_START:DATA_END, list(required)].copy()
    if df.empty:
        raise ValueError(f'{path.name}: no rows in configured period')
    for col in required:
        df[col] = pd.to_numeric(df[col], errors='raise').replace([np.inf, -np.inf], np.nan)
    return df, {'raw_rows': before, 'identical_duplicates_removed': duplicates_removed}


def build_dataset(raw_dir):
    """Return aligned data and an audit report; never backfill prices."""
    if not TICKER:
        raise ValueError('Set TICKER first')
    raw_dir = Path(raw_dir)
    stock_cols = ['Close', 'Adj Close', 'Volume', 'Dividends', 'Stock Splits']
    specs = {'stock': (TICKER, stock_cols),
             'equity': (EQUITY_ETF, ['Adj Close']),
             'bond': (BOND_ETF, ['Adj Close']),
             'rate': (RISK_FREE_TICKER, ['Close']),
             'vix': (VIX_TICKER, ['Close']),
             'market': (MARKET_TICKER, ['Close'])}
    frames, report = {}, {'ticker': TICKER, 'series': {}}
    for key, (ticker, columns) in specs.items():
        frame, audit = load_series(raw_dir / f'{ticker}.csv', columns)
        frames[key] = frame
        report['series'][key] = {'ticker': ticker, **audit, 'in_range_rows': len(frame)}

    calendar = frames['stock'].index
    aligned = {}
    for key, frame in frames.items():
        a = frame.reindex(calendar)
        audit = report['series'][key]
        audit['missing_dates'] = calendar.difference(frame.index).strftime('%Y-%m-%d').tolist()
        audit['extra_dates'] = frame.index.difference(calendar).strftime('%Y-%m-%d').tolist()
        audit['missing_values'] = {col: int(n) for col, n in a.isna().sum().items()}
        if key == 'rate':
            audit['rate_fill_dates'] = a.index[a['Close'].isna()].strftime('%Y-%m-%d').tolist()
            a = a.ffill(limit=MAX_RATE_GAP)
        if a.isna().any().any():
            raise ValueError(f'{key}: missing values after alignment; inspect source CSV')
        if key == 'stock':
            if (a[['Close', 'Adj Close', 'Volume']] <= 0).any().any() or (a[['Dividends', 'Stock Splits']] < 0).any().any():
                raise ValueError('stock: invalid prices, volume or corporate actions')
        elif key != 'rate' and (a <= 0).any().any():
            raise ValueError(f'{key}: non-positive price or index')
        aligned[key] = a

    s = aligned['stock']
    out = s.rename(columns={'Close': 'stock_close', 'Adj Close': 'stock_adj_close',
                            'Volume': 'stock_volume', 'Dividends': 'stock_dividend',
                            'Stock Splits': 'stock_split'}).copy()
    out['equity_adj_close'] = aligned['equity']['Adj Close']
    out['bond_adj_close'] = aligned['bond']['Adj Close']
    out['irx_pct'] = aligned['rate']['Close']
    out['vix'] = aligned['vix']['Close']
    out['market_close'] = aligned['market']['Close']
    out['stock_price_log_return'] = np.log(out['stock_close']).diff()
    out['stock_total_log_return'] = np.log(out['stock_adj_close']).diff()
    for name in ('equity', 'bond'):
        out[f'{name}_return'] = out[f'{name}_adj_close'].pct_change(fill_method=None)
    out['market_log_return'] = np.log(out['market_close']).diff()

    # At session t, use only observations up to the close of t-1.
    out['adv_20'] = out['stock_volume'].rolling(ADV_WINDOW, min_periods=ADV_WINDOW).mean().shift(1)
    out['vol_daily_20'] = out['stock_total_log_return'].rolling(VOL_WINDOW, min_periods=VOL_WINDOW).std(ddof=1).shift(1)
    out['vol_annual_20'] = out['vol_daily_20'] * np.sqrt(252)
    # IRX is a 13-week bank discount yield; approximate 91-day maturity.
    bill_price = 1 - (out['irx_pct'] / 100) * (91 / 360)
    if (bill_price <= 0).any():
        raise ValueError('IRX: invalid implied bill price')
    out['risk_free_cc'] = -np.log(bill_price) * 365 / 91
    out['risk_free_cc_prev'] = out['risk_free_cc'].shift(1)
    out['vix_prev'] = out['vix'].shift(1)

    splits = out.loc[out['stock_split'] > 0, 'stock_split']
    report['splits'] = {d.strftime('%Y-%m-%d'): float(v) for d, v in splits.items()}
    # Flag large moves; genuine market stress must not be winsorized away.
    moves = out['stock_price_log_return'].abs() > np.log(1.25)
    report['large_price_move_dates'] = out.index[moves].strftime('%Y-%m-%d').tolist()
    # Flag split-day moves consistent with an unadjusted split; do not repair blindly.
    suspect = []
    for date, ratio in splits.items():
        ret = out.at[date, 'stock_price_log_return']
        if abs(np.log(ratio)) > 0.1 and pd.notna(ret) and abs(ret + np.log(ratio)) < 0.1:
            suspect.append(date.strftime('%Y-%m-%d'))
    report['suspect_split_dates'] = suspect
    if suspect:
        raise ValueError(f'Possible unadjusted split(s): {suspect}')
    report['rows'] = len(out)
    report['start'] = out.index[0].strftime('%Y-%m-%d')
    report['end'] = out.index[-1].strftime('%Y-%m-%d')
    report['warmup_missing'] = {c: int(out[c].isna().sum()) for c in ('adv_20', 'vol_daily_20', 'risk_free_cc_prev')}
    report['share_units'] = 'Yahoo provider split-adjusted basis assumed; volume/dividends require external unit verification before execution.'
    return out, report


def main():
    root = Path(__file__).resolve().parent
    dataset, report = build_dataset(root / 'raw')
    target = root / 'processed'
    target.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(target / f'{TICKER}_clean.csv', index_label='Date')
    (target / f'{TICKER}_quality.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'{TICKER}: {len(dataset)} sessions, {report["start"]} to {report["end"]}')
    print(f'IRX filled dates: {report["series"]["rate"]["rate_fill_dates"]}')
    print(f'Splits: {report["splits"]}')
    print(f'Large price moves flagged: {len(report["large_price_move_dates"])}')
    print(f'Saved to {target}')


if __name__ == '__main__':
    main()
