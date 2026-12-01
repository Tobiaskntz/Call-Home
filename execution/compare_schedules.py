"""Constant-market comparison; run python -m execution.compare_schedules."""
from pathlib import Path
import pandas as pd
from config.parameters import TICKER, HORIZONS, IMPACT_Y, KAPPA_T, BLOCK_ADV_MULTIPLE, BLOCK_ADV_SENSITIVITIES
from execution.immediate_sale import immediate_sale
from execution.twap import twap
from execution.almgren_chriss import almgren_chriss
from execution.schedule import evaluate_schedule


def compare_snapshot(price, adv, sigma, quantity, days, y, factor, fees_bps=0.):
    models = [('M1', immediate_sale(quantity, days)), ('M2', twap(quantity, days))]
    models += [(f'M3_kT_{k:g}', almgren_chriss(quantity, days, k)) for k in KAPPA_T]
    rows, ledgers = [], []
    for model, sales in models:
        ledger, summary = evaluate_schedule(sales, price, price, adv, sigma, y,
            average_factor=factor, fees_bps=fees_bps, allow_extrapolation=True)
        meta = dict(model=model, y=y, average_factor=factor, fees_bps=fees_bps)
        rows.append({**meta, **summary})
        ledgers.append(ledger.assign(**meta))
    return pd.DataFrame(rows), pd.concat(ledgers, ignore_index=True)


def main():
    root = Path(__file__).resolve().parents[1]
    df = pd.read_csv(root/'data'/'processed'/f'{TICKER}_clean.csv', parse_dates=['Date']).sort_values('Date')
    df['prior_close'] = df.stock_close.shift(1)
    last = df.dropna(subset=['prior_close','adv_20','vol_daily_20']).iloc[-1]
    price, adv, sigma = (float(last[k]) for k in ('prior_close','adv_20','vol_daily_20'))
    blocks = [(f'USD {v:g}', v/price) for v in (1e6, 1e8, 1e9)]
    blocks += [(f'{m:g} ADV', m*adv) for m in sorted(set((.1,.5,2,BLOCK_ADV_MULTIPLE,*BLOCK_ADV_SENSITIVITIES)))]
    rows = []
    for block, quantity in blocks:
        for days in HORIZONS:
            for y in IMPACT_Y:
                for factor in (2/3,1.):
                    summary, _ = compare_snapshot(price,adv,sigma,quantity,days,y,factor)
                    rows.append(summary.assign(block=block,date=last.Date.date().isoformat()))
    target = root/'results'/'csv'
    target.mkdir(parents=True,exist_ok=True)
    result = pd.concat(rows,ignore_index=True)
    result.to_csv(target/f'{TICKER}_execution_comparison.csv',index=False)
    _, ledger = compare_snapshot(price,adv,sigma,1e9/price,21,.5,2/3)
    ledger.to_csv(target/f'{TICKER}_execution_trajectories.csv',index=False)
    print(f'{TICKER} | {last.Date.date()} | {len(result)} scenarios; constant market, no backtest')
    print(result.loc[(result.block=='USD 1e+09') & (result.days==21) & (result.y==.5) & (result.average_factor<1), ['model','impact_cost_usd','timing_risk_usd','max_participation','above_limit']].to_string(index=False))
    print(f'Saved comparison and reference trajectories to {target}')


if __name__ == '__main__':
    main()
