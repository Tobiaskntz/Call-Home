"""M3+: convex square-root execution with hard forecast participation caps.
Risk aversion rho = lambda_usd * initial block USD. Static ex-ante plan,
constant reference price and daily volatility; no historical look-ahead.
Run from repository root: python -m execution.nonlinear_execution
"""
from dataclasses import dataclass
import math
import numpy as np
from scipy.optimize import brentq
from execution.schedule import validate_inputs, evaluate_schedule


class InfeasibleSchedule(ValueError):
    """The horizon cannot accommodate the block at the forecast cap."""


@dataclass(frozen=True)
class Optimization:
    sales: np.ndarray
    objective_usd: float
    optimality_gap_usd: float
    iterations: int
    status: str


def _fill(cap, order, total=1.0):
    """Greedy linear minimizer over a capped simplex."""
    z = np.zeros_like(cap)
    for i in order:
        z[i] = min(cap[i], max(total, 0.0))
        total -= z[i]
    return z


def _terms(z, c, b):
    """Objective per dollar of initial wealth and its exact gradient."""
    r = np.cumsum(z[::-1])[::-1]
    value = np.dot(c, z * np.sqrt(z)) + b * np.dot(r, r)
    grad = 1.5 * c * np.sqrt(z) + 2 * b * np.cumsum(r)
    return float(value), grad


def optimize_execution(quantity, days, price, adv, sigma_daily, rho, y=1., *,
                       average_factor=1., participation_limit=.10):
    """Return a feasible schedule and a convex first-order gap certificate.

    adv: scalar or positive forecast vector known at the planning date.
    rho: nonnegative dimensionless risk weight (lambda_usd * price * quantity).
    The solver never uses realized future prices, volumes or volatility.
    """
    quantity, days = validate_inputs(quantity, days)
    inputs = (price, sigma_daily, rho, y, average_factor, participation_limit)
    if not all(math.isfinite(v) for v in inputs):
        raise ValueError('Inputs must be finite')
    if (quantity <= 0 or price <= 0 or sigma_daily < 0 or rho < 0 or y < 0 or
            not 0 <= average_factor <= 1 or not 0 < participation_limit <= 1):
        raise ValueError('Invalid optimization inputs')
    adv = np.asarray(adv, dtype=float)
    if adv.ndim == 0:
        adv = np.full(days, float(adv))
    if adv.shape != (days,) or not np.isfinite(adv).all() or (adv <= 0).any():
        raise ValueError('ADV must be a positive scalar or forecast vector of length days')
    cap = np.minimum(participation_limit * adv / quantity, 1.)
    capacity = float(cap.sum())
    if capacity < 1 - 1e-12:
        raise InfeasibleSchedule('Insufficient forecast capacity: sum(cap) < block')
    if average_factor * y * sigma_daily * np.sqrt(participation_limit) >= 1:
        raise ValueError('Impact at cap would imply a nonpositive execution price')
    gross = price * quantity
    c = average_factor * y * sigma_daily * np.sqrt(quantity / adv)
    b = rho * sigma_daily**2
    scale = max(float(c.max()) / np.sqrt(days), b * days, 1e-15)
    if not np.isfinite(c).all() or not math.isfinite(scale) or not math.isfinite(gross):
        raise ValueError('Numerical overflow in objective inputs')
    # At zero risk the exact cost minimum is proportional to forecast ADV.
    z0 = adv / adv.sum()
    nit = 0
    if capacity <= 1 + 1e-12:
        z, status = cap.copy(), 'capacity boundary'
    elif b == 0:
        z, status = z0, 'zero risk weight'
    elif not c.any():
        z, status = _fill(cap, range(days)), 'zero impact'
    else:
        # KKT: d_i = threshold - marginal inventory risk at session i.
        # Work backward from d_T, with r_i = remaining fraction before sale.
        # Then z_i = min(cap_i, (d_i / (1.5*c_i))**2),
        # and d_(i-1) = d_i + 2*b*r_i. Total sales increase in d_T.
        def backward(log_d):
            d = math.exp(log_d)
            r = 0.
            z = np.zeros(days)
            for i in range(days-1, -1, -1):
                z[i] = cap[i] if d >= 1.5*c[i]*np.sqrt(cap[i]) else (d/(1.5*c[i]))**2
                r += z[i]
                d += 2*b*r
            return z
        upper = math.log(float(np.max(1.5*c*np.sqrt(cap)))) + 1.
        lower = max(-745., upper-700.)
        root, info = brentq(lambda log_d: backward(log_d).sum()-1., lower, upper,
                            xtol=1e-13, full_output=True)
        z = backward(root)
        nit, status = int(info.iterations), 'KKT scalar root converged'
    # Repair floating-point residuals only, never a materially infeasible plan.
    delta = 1. - z.sum()
    if abs(delta) > 1e-8:
        raise RuntimeError(f'Optimizer violated liquidation constraint: {delta}')
    if delta > 0:
        z += _fill(np.maximum(cap-z, 0.), np.argsort(-(cap-z)), delta)
    elif delta < 0:
        z -= _fill(z, np.argsort(-z), -delta)
    if abs(z.sum()-1.) > 1e-10 or (z < -1e-12).any() or (z-cap > 1e-10).any():
        raise RuntimeError('No numerically feasible solution')
    value, grad = _terms(z, c, b)
    witness = _fill(cap, np.argsort(grad))
    gap = max(0., float(np.dot(grad, z-witness)))
    if gap > max(1e-12, 1e-8 * scale):
        raise RuntimeError(f'Convex optimality gap too large: {gap/scale:.3g}; {status}')
    return Optimization(z * quantity, value * gross, gap * gross, nit, status)


def snapshot(price, adv, sigma, quantity, days, rho, y=.5, factor=2/3):
    """Evaluate M3+ via the same accounting engine as M1/M2/M3."""
    opt = optimize_execution(quantity, days, price, adv, sigma, rho, y,
                             average_factor=factor)
    ledger, summary = evaluate_schedule(opt.sales, price, price, adv, sigma, y,
                                        average_factor=factor)
    # A binding floating-point cap may differ by an ulp from exactly 10%.
    summary['above_limit'] = bool(summary['max_participation'] > .10 + 1e-10)
    gross = price * quantity
    objective = summary['impact_cost_usd'] + rho/gross * summary['timing_risk_usd']**2
    if not math.isclose(objective, opt.objective_usd, rel_tol=1e-9, abs_tol=1e-7):
        raise RuntimeError('Optimizer and accounting objective disagree')
    meta = dict(rho=rho, lambda_usd=rho/gross, y=y, average_factor=factor,
                objective_usd=objective, optimality_gap_usd=opt.optimality_gap_usd,
                iterations=opt.iterations, solver_status=opt.status)
    return {**summary, **meta}, ledger.assign(**meta)


def main():
    from pathlib import Path
    import pandas as pd
    from config.parameters import TICKER, HORIZONS
    root = Path(__file__).resolve().parents[1]
    df = pd.read_csv(root/'data'/'processed'/f'{TICKER}_clean.csv', parse_dates=['Date']).sort_values('Date')
    df['prior_close'] = df.stock_close.shift(1)
    last = df.dropna(subset=['prior_close','adv_20','vol_daily_20']).iloc[-1]
    price, adv, sigma = (float(last[k]) for k in ('prior_close','adv_20','vol_daily_20'))
    blocks = [(f'USD {v:g}', v/price) for v in (1e6, 1e8, 1e9)]
    blocks += [(f'{m:g} ADV', m*adv) for m in (2, 10)]
    rows, ledgers = [], []
    for name, quantity in blocks:
        for days in HORIZONS:
            for rho in (0., .01, .1, 1., 10.):
                meta = dict(date=last.Date.date().isoformat(), block=name, days=days,
                            rho=rho, lambda_usd=rho/(price*quantity), y=.5, average_factor=2/3,
                            block_shares=quantity, block_usd=price*quantity)
                try:
                    summary, ledger = snapshot(price, adv, sigma, quantity, days, rho)
                except InfeasibleSchedule as exc:
                    rows.append({**meta, 'feasible': False, 'solver_status': str(exc)})
                    continue
                rows.append({**meta, **summary, 'feasible': True})
                if (name == 'USD 1e+09' and days == 21) or (name == '10 ADV' and days == 126):
                    ledgers.append(ledger.assign(block=name, days=days))
    target = root/'results'/'csv'
    target.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(target/f'{TICKER}_nonlinear_comparison.csv', index=False)
    pd.concat(ledgers, ignore_index=True).to_csv(target/f'{TICKER}_nonlinear_trajectories.csv', index=False)
    print(f'{TICKER}: {len(result)} scenarios, {int(result.feasible.sum())} feasible; static forecasts, no backtest')
    print(result.loc[(result.block=='USD 1e+09') & (result.days==21), ['rho','impact_cost_usd','timing_risk_usd','max_participation','optimality_gap_usd']].to_string(index=False))
    print(f'Saved results to {target}')


if __name__ == '__main__':
    main()
