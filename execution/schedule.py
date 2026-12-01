"""Common execution accounting for fixed sell schedules.
Orders are fixed before the path; close prices are realized sale proxies.
ADV and volatility inputs must be known before each session.
Shares may be fractional. No dividends, reinvestment or hedge cash flows.
"""
import math
import numpy as np
import pandas as pd
from execution.market_impact import estimate_sale


def validate_inputs(quantity, days):
    if not math.isfinite(quantity) or quantity < 0:
        raise ValueError('quantity must be finite and nonnegative')
    if isinstance(days, bool) or not isinstance(days, (int, np.integer)) or days < 1:
        raise ValueError('days must be a positive integer')
    return float(quantity), int(days)


def evaluate_schedule(sales, arrival_price, prices, adv, sigma_daily, y=1.0, *,
                      average_factor=1.0, fees_bps=0.0, participation_limit=.10,
                      allow_extrapolation=False, risk_sigma=None):
    """Return daily ledger and summary; risk uses constant ex-ante daily sigma.

    If risk_sigma is omitted, use the first session's lagged volatility.
    Timing variance is an arithmetic random-walk approximation with sales
    at the close; it is not the variance of realized nonlinear total costs.
    """
    q = np.asarray(sales, dtype=float)
    if q.ndim != 1 or not q.size or not np.isfinite(q).all() or (q < 0).any():
        raise ValueError('sales must be a finite nonnegative 1D schedule')
    if not math.isfinite(arrival_price) or arrival_price <= 0:
        raise ValueError('invalid arrival price')
    def path(values):
        a = np.asarray(values, dtype=float)
        if a.ndim == 0:
            a = np.full(q.size, float(a))
        if a.shape != q.shape:
            raise ValueError('market inputs must match schedule length')
        return a
    prices, adv, sigma = map(path, (prices, adv, sigma_daily))
    risk_sigma = float(sigma[0] if risk_sigma is None else risk_sigma)
    if not math.isfinite(risk_sigma) or risk_sigma < 0:
        raise ValueError('invalid risk volatility')
    quantity = float(q.sum())
    start = np.cumsum(q[::-1])[::-1]
    end = np.r_[start[1:], 0.0]
    rows = []
    for i, (n, p, a, s) in enumerate(zip(q, prices, adv, sigma)):
        r = estimate_sale(n, p, a, s, y, average_factor=average_factor,
                          fees_bps=fees_bps, participation_limit=participation_limit,
                          allow_extrapolation=allow_extrapolation)
        timing = n * (arrival_price - p)
        rows.append(dict(session=i+1, shares_before=start[i], shares_sold=n,
                         shares_remaining=end[i], close=p, adv=a, sigma_daily=s,
                         participation=r.participation, impact_cost=r.impact_cost,
                         other_cost=r.other_cost, net_proceeds=r.net_proceeds,
                         timing_cost=timing, shortfall=timing+r.impact_cost+r.other_cost,
                         above_limit=r.above_participation_limit, extrapolated=r.extrapolated))
    ledger = pd.DataFrame(rows)
    gross = quantity * arrival_price
    summary = dict(block_shares=quantity, block_usd=gross, days=q.size,
                   risk_sigma_daily=risk_sigma, max_participation=ledger.participation.max(),
                   above_limit=bool(ledger.above_limit.any()),
                   extrapolated=bool(ledger.extrapolated.any()),
                   timing_risk_usd=arrival_price*risk_sigma*np.linalg.norm(start))
    for col in ('impact_cost', 'other_cost', 'net_proceeds', 'timing_cost', 'shortfall'):
        summary[col+'_usd'] = float(ledger[col].sum())
    for col in ('impact_cost', 'other_cost', 'timing_cost', 'shortfall'):
        summary[col+'_bps'] = summary[col+'_usd']/gross*1e4 if gross else 0.0
    return ledger, summary
