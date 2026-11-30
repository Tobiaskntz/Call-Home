"""Daily square-root execution-cost proxy (sell side, USD, share units).

Y is a scenario coefficient, not fitted to Yahoo data. The empirical law
usually describes peak metaorder impact; average_factor maps it to a
modeled average execution concession. Daily costs assume no carryover.
Run from the repository root: python -m execution.market_impact
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class SaleImpact:
    quantity: float
    participation: float
    peak_proxy: float
    average_impact: float
    impact_cost: float
    other_cost: float
    net_proceeds: float
    above_participation_limit: bool
    extrapolated: bool


def estimate_sale(quantity, price, adv, sigma_daily, y=1.0, *,
                  average_factor=1.0, fees_bps=0.0,
                  participation_limit=0.10, allow_extrapolation=False):
    """Use lagged ADV/volatility; price is an unaffected execution proxy.

    Participation is q / forecast ADV, not observed market participation.
    sigma_daily is a decimal (0.02 = 2%); fees_bps includes optional spread.
    Above-limit trades are flagged, not truncated. q > ADV requires opt-in.
    """
    values = (quantity, price, adv, sigma_daily, y, average_factor,
              fees_bps, participation_limit)
    if not all(math.isfinite(v) for v in values):
        raise ValueError('Inputs must be finite')
    if (quantity < 0 or price <= 0 or adv <= 0 or sigma_daily < 0 or
            y < 0 or not 0 <= average_factor <= 1 or fees_bps < 0 or
            not 0 < participation_limit <= 1):
        raise ValueError('Invalid sale inputs')
    p = quantity / adv
    if p > 1 and not allow_extrapolation:
        raise ValueError('q > ADV: explicit extrapolation opt-in required')
    peak = y * sigma_daily * math.sqrt(p)
    average = average_factor * peak
    gross = quantity * price
    impact_cost = gross * average
    other_cost = gross * fees_bps / 10_000
    if average + fees_bps / 10_000 >= 1:
        raise ValueError('Model implies nonpositive execution price')
    return SaleImpact(quantity, p, peak, average, impact_cost, other_cost,
                      gross - impact_cost - other_cost,
                      p > participation_limit, p > 1)


def twap_snapshot(quantity, days, price, adv, sigma_daily, y=1.0, **kwargs):
    """Constant-input TWAP impact only; not a historical backtest or risk model."""
    if not isinstance(days, int) or isinstance(days, bool) or days <= 0:
        raise ValueError('days must be a positive integer')
    daily = estimate_sale(quantity / days, price, adv, sigma_daily, y, **kwargs)
    gross = quantity * price
    cost = days * daily.impact_cost
    fees = days * daily.other_cost
    return {'days': days, 'block_shares': quantity, 'block_usd': gross,
            'daily_participation': daily.participation,
            'impact_bps': daily.average_impact * 10_000,
            'impact_cost_usd': cost, 'other_cost_usd': fees,
            'net_proceeds_usd': gross - cost - fees,
            'above_participation_limit': daily.above_participation_limit,
            'extrapolated': daily.extrapolated}


def main():
    from pathlib import Path
    import pandas as pd
    from config.parameters import (TICKER, HORIZONS, IMPACT_Y,
                                   BLOCK_ADV_MULTIPLE, BLOCK_ADV_SENSITIVITIES)
    root = Path(__file__).resolve().parents[1]
    df = pd.read_csv(root / 'data' / 'processed' / f'{TICKER}_clean.csv',
                     parse_dates=['Date']).sort_values('Date')
    df['prior_close'] = df['stock_close'].shift(1)
    last = df.dropna(subset=['prior_close', 'adv_20', 'vol_daily_20']).iloc[-1]
    price, adv, sigma = (float(last[k]) for k in ('prior_close', 'adv_20', 'vol_daily_20'))
    blocks = [(f'{m:g} ADV', m * adv) for m in sorted(set(
        (.001, .01, .1, .5, 2, BLOCK_ADV_MULTIPLE, *BLOCK_ADV_SENSITIVITIES)))]
    blocks += [(f'USD {v:g}', v / price) for v in (1e6, 1e8, 1e9)]
    rows = []
    for name, quantity in blocks:
        for days in sorted(set((1, 5, *HORIZONS))):
            for y in IMPACT_Y:
                for factor in (2 / 3, 1.0):
                    result = twap_snapshot(quantity, days, price, adv, sigma, y,
                                           average_factor=factor, allow_extrapolation=True)
                    rows.append({'date': last['Date'].date().isoformat(), 'block': name,
                                 'y': y, 'average_factor': factor, **result})
    target = root / 'results' / 'csv' / f'{TICKER}_impact_sensitivity.csv'
    target.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(target, index=False)
    print(f'{TICKER}: {last["Date"].date()} | prior price={price:.2f} | ADV={adv:,.0f} | daily vol={sigma:.2%}')
    print(f'Saved {len(rows)} theoretical scenarios to {target}')
    print('Above 10% ADV flagged; >100% ADV extrapolated, not executable forecasts.')


if __name__ == '__main__':
    main()
