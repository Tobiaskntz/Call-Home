"""M3-R: benchmark-relative execution; no future information in risk estimates.
Run: python -m execution.relative_execution [--lookback 63] [--grid] [--matched]
Default compares fixed T=252, rho=.01 (previous M3+ calibration), not a new optimum.
"""
from dataclasses import dataclass
import math
import numpy as np
import pandas as pd
from execution.nonlinear_execution import optimize_execution, InfeasibleSchedule


@dataclass(frozen=True)
class RelativeRisk:
    covariance: np.ndarray
    stock_sigma: float
    target_sigma: float
    relative_sigma: float
    correlation: float
    observations: int
    last_date: pd.Timestamp


def estimate_risk(data, origin, lookback=63, equity_weight=.6):
    """Use exactly the preceding lookback aligned simple total-return observations.
    origin is a positional row index, excluded from the estimation sample.
    No forward fill, annualization or pairwise missing-data deletion.
    """
    if (not isinstance(origin, (int, np.integer)) or not isinstance(lookback, (int, np.integer))
            or lookback < 2 or not lookback <= origin < len(data)
            or not 0 <= equity_weight <= 1):
        raise ValueError('Invalid lookback, origin or weight')
    if (not isinstance(data.index, pd.DatetimeIndex) or data.index.hasnans
            or not data.index.is_unique or not data.index.is_monotonic_increasing):
        raise ValueError('Expected ordered unique session dates')
    h = data.iloc[origin-lookback:origin]
    r = np.column_stack((np.expm1(h.stock_total_log_return.to_numpy(dtype=float)),
                         h.equity_return.to_numpy(dtype=float), h.bond_return.to_numpy(dtype=float)))
    if not np.isfinite(r).all() or (r <= -1).any():
        raise ValueError('Invalid historical total returns')
    cov = np.cov(r, rowvar=False, ddof=1)
    w = np.array([equity_weight, 1-equity_weight])
    p = r[:,1:] @ w
    # Direct standard deviations avoid cancellation for nearly identical series.
    sa, sp, sr = (float(np.std(v, ddof=1)) for v in (r[:,0], p, r[:,0]-p))
    corr = float(np.clip(cov[0,1:] @ w / (sa*sp), -1, 1)) if sa > 0 and sp > 0 else np.nan
    return RelativeRisk(cov, sa, sp, sr, corr, lookback, h.index[-1])


def optimize_relative(quantity, days, price, adv, sigma_impact, sigma_relative, rho,
                      y=1., *, average_factor=1., participation_limit=.10):
    """Reuse M3+ exactly by matching rho_eff*sigma_impact**2 to rho*sigma_relative**2.
    Zero-impact-volatility edge: set Y=0 and pass relative volatility to solver.
    Returned objective and optimality gap are for the relative-risk objective.
    """
    if not all(math.isfinite(v) and v >= 0 for v in (sigma_impact, sigma_relative, rho, y)):
        raise ValueError('Volatilities, rho and Y must be finite and nonnegative')
    if sigma_impact == 0:
        return optimize_execution(quantity, days, price, adv, sigma_relative, rho, 0.,
                                  average_factor=average_factor, participation_limit=participation_limit)
    effective = rho * (sigma_relative/sigma_impact)**2 if rho else 0.
    return optimize_execution(quantity, days, price, adv, sigma_impact, effective, y,
                              average_factor=average_factor, participation_limit=participation_limit)


def forecast_metrics(sales, price, adv, sigma_impact, sigma_relative, rho, y=.5, factor=2/3, *, sigma_absolute=None):
    """Evaluate both risk definitions for any given schedule at the same origin."""
    q = np.asarray(sales, dtype=float)
    inventory = np.cumsum(q[::-1])[::-1]
    gross = q.sum()*price
    impact = float(np.sum(price*q*factor*y*sigma_impact*np.sqrt(q/adv)))
    sigma_absolute = sigma_impact if sigma_absolute is None else sigma_absolute
    absolute = float(price*sigma_absolute*np.linalg.norm(inventory))
    relative = float(price*sigma_relative*np.linalg.norm(inventory))
    return dict(forecast_impact_usd=impact, forecast_absolute_risk_usd=absolute,
                forecast_relative_risk_usd=relative, objective_absolute_usd=impact+rho/gross*absolute**2,
                objective_relative_usd=impact+rho/gross*relative**2,
                inventory_days=float(inventory.sum()/q.sum()))


def target_path(market, equity_weight=.6):
    """Frictionless reference invested at arrival close, monthly rebalance at close.
    First session starts at target weights. Matches reinvestment timing thereafter.
    """
    if not 0 <= equity_weight <= 1:
        raise ValueError('Invalid target weights')
    r = market[['equity_return','bond_return']].to_numpy(dtype=float)
    if not len(r) or not np.isfinite(r).all() or (r <= -1).any():
        raise ValueError('Invalid benchmark returns')
    e, b = equity_weight, 1-equity_weight
    last = None
    wealth = []
    for date, (er, br) in zip(market.index, r):
        e, b = e*(1+er), b*(1+br)
        total = e+b
        if last is not None and (date.year,date.month) != (last.year,last.month):
            e, b = equity_weight*total, (1-equity_weight)*total
        wealth.append(total)
        last = date
    w = np.asarray(wealth)
    return pd.Series(w/np.r_[1.,w[:-1]]-1, index=market.index, name='target_return')


def run(data, origins=None, *, lookback=63, horizons=(252,), rhos=(.01,),
        fixed_blocks=(1e6,1e9), adv_blocks=(10,), evaluation_days=252,
        y=.5, factor=2/3, cap=.10, equity_weight=.6, progress=False, matched=False,
        fees_bps=0., realized_y=None):
    """Paired study. matched=True uses the same simple total-return sample for both risks.

    Market impact always uses lagged vol_daily_20. Legacy mode is unchanged.
    """
    from backtesting.historical_execution import windows, risk_metrics
    from execution.schedule import evaluate_schedule
    from execution.reinvestment import reinvest_60_40
    economic = realized_y is not None or fees_bps != 0.
    realized_y = y if realized_y is None else realized_y
    if not all(math.isfinite(v) and v >= 0 for v in (fees_bps, realized_y)):
        raise ValueError('Invalid economic cost assumptions')
    if origins is None:
        origins = windows(data, evaluation_days=evaluation_days)
    if not origins or any(not 1 <= d <= evaluation_days for d in horizons):
        raise ValueError('No eligible windows or invalid horizons')
    rows = []
    for i, (j, split) in enumerate(origins):
        risk = estimate_risk(data,j,lookback,equity_weight)
        market = data.iloc[j:j+evaluation_days]
        if len(market) != evaluation_days:
            raise ValueError('Incomplete evaluation window')
        price = float(data.stock_close.iloc[j-1])
        adv, sigma = (float(market[k].iloc[0]) for k in ('adv_20','vol_daily_20'))
        absolute_sigma = risk.stock_sigma if matched else sigma
        absolute_model = 'M3plus_matched' if matched else 'M3plus'
        target = target_path(market,equity_weight)
        target_terminal = float(np.prod(1+target)-1)
        blocks = [(f'USD {v:g}',v/price) for v in fixed_blocks]+[(f'{m:g} ADV',m*adv) for m in adv_blocks]
        for block, q in blocks:
            for days in horizons:
                for rho in rhos:
                    for model in (absolute_model,'M3R'):
                        sigma_used = risk.relative_sigma if model=='M3R' else absolute_sigma
                        meta = dict(start=market.index[0],end=market.index[-1],split=split,block=block,
                            model=model,days=days,parameter=rho,lookback=lookback,estimate_end=risk.last_date,
                            initial_wealth=q*price,start_adv=adv,sigma_impact=sigma,
                            sigma_stock_sample=risk.stock_sigma,sigma_target=risk.target_sigma,
                            sigma_relative=risk.relative_sigma,stock_target_corr=risk.correlation,
                            y=y,average_factor=factor,cap=cap,target_terminal_return=target_terminal)
                        if economic:
                            meta.update(realized_y=realized_y,fees_bps=fees_bps)
                        if matched:
                            meta.update(sigma_absolute=absolute_sigma, sigma_risk_used=sigma_used,
                                        matched_risk=True,
                                        matched_variance_ratio=(risk.relative_sigma/absolute_sigma)**2 if absolute_sigma>0 else np.nan)
                        try:
                            opt = optimize_relative(q,days,price,adv,sigma,
                                sigma_used,rho,y,
                                average_factor=factor,participation_limit=cap)
                        except InfeasibleSchedule:
                            rows.append({**meta,'status':'infeasible','forecast_feasible':False})
                            continue
                        f = forecast_metrics(opt.sales,price,adv,sigma,risk.relative_sigma,rho,y,factor,
                                             sigma_absolute=absolute_sigma)
                        objective = f['objective_relative_usd' if model=='M3R' else 'objective_absolute_usd']
                        if not np.isclose(objective,opt.objective_usd,rtol=1e-9,atol=1e-6):
                            raise RuntimeError('Forecast objective mismatch')
                        m = market.iloc[:days]
                        ledger, ex = evaluate_schedule(opt.sales,price,m.stock_close,m.adv_20,m.vol_daily_20,realized_y,
                            average_factor=factor,fees_bps=fees_bps,participation_limit=cap,allow_extrapolation=True,risk_sigma=sigma)
                        path,s = reinvest_60_40(ledger,market,price,equity_weight=equity_weight)
                        active = path.wealth_return-target
                        rows.append({**meta,**f,**s,**risk_metrics(path.wealth_return,market.risk_free_cc_prev),
                            'status':'ok','forecast_feasible':True,'above_limit':bool(ex['max_participation']>cap+1e-10),
                            'extrapolated':ex['extrapolated'],'max_participation':ex['max_participation'],
                            'shortfall_bps':ex['shortfall_bps'],'impact_cost_bps':ex['impact_cost_bps'],
                            'optimality_gap_usd':opt.optimality_gap_usd,
                            'tracking_error_annual':float(active.std(ddof=1)*np.sqrt(252)),
                            'active_terminal_return':s['total_return']-target_terminal})
        if progress and ((i+1)%12==0 or i+1==len(origins)):
            print(f'Completed {i+1}/{len(origins)} origins',flush=True)
    return pd.DataFrame(rows)


KEYS = ['block','model','days','parameter']


def summarize(results, gamma=3.):
    """Separate calibration by model; freeze selection on complete training cohorts."""
    from backtesting.historical_execution import certainty_equivalent, tail_loss
    rows = []
    for keys,g in results.groupby(['split']+KEYS):
        ok = g.loc[g.status.eq('ok')]
        row = dict(zip(['split']+KEYS,keys),windows=len(g),completed=len(ok),
                   lagged_cap_breaches=int(ok.above_limit.eq(True).sum()) if 'above_limit' in ok else 0)
        if len(ok):
            r = ok.total_return.to_numpy()
            row.update(ce=certainty_equivalent(r,gamma),mean_return=r.mean(),
                       mean_vol=ok.annualized_vol.mean(),mean_drawdown=ok.max_drawdown.mean(),
                       mean_tracking_error=ok.tracking_error_annual.mean(),
                       mean_active_terminal_return=ok.active_terminal_return.mean(),
                       mean_impact_bps=ok.impact_cost_bps.mean(),terminal_es95=tail_loss(r,.95)[1])
        rows.append(row)
    out = pd.DataFrame(rows)
    train = out.loc[out.split.eq('calibration') & out.completed.eq(out.windows)].copy()
    if 'ce' not in train:
        out['selected_on_calibration'] = False
        return out
    chosen = (train.dropna(subset=['ce']).sort_values(['ce','days','parameter'],ascending=[False,True,True])
              .drop_duplicates(['block','model'])[KEYS].assign(selected_on_calibration=True))
    out = out.merge(chosen,on=KEYS,how='left',validate='many_to_one')
    out['selected_on_calibration'] = out.selected_on_calibration.eq(True)
    return out


def main():
    import argparse
    from pathlib import Path
    from config.parameters import TICKER,HORIZONS,EQUITY_WEIGHT,BLOCK_ADV_MULTIPLE
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lookback',type=int,default=63)
    p.add_argument('--grid',action='store_true',help='Recalibrate each family on 16 settings')
    p.add_argument('--matched',action='store_true',help='Use matched risk estimation windows and total returns')
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    data = pd.read_csv(root/'data'/'processed'/f'{TICKER}_clean.csv',parse_dates=['Date']).set_index('Date').sort_index()
    result = run(data,lookback=args.lookback,horizons=HORIZONS if args.grid else (252,),
                 rhos=(.01,.1,1.,10.) if args.grid else (.01,),adv_blocks=(BLOCK_ADV_MULTIPLE,),
                 equity_weight=EQUITY_WEIGHT,progress=True,matched=args.matched)
    summary = summarize(result)
    suffix = f'L{args.lookback}'+('_grid' if args.grid else '_fixed')
    if args.matched:
        suffix += '_matched'
        summary['lookback'] = args.lookback
        summary['matched_risk'] = True
    target = root/'results'/'csv'; target.mkdir(parents=True,exist_ok=True)
    result.to_csv(target/f'{TICKER}_relative_windows_{suffix}.csv',index=False)
    summary.to_csv(target/f'{TICKER}_relative_summary_{suffix}.csv',index=False)
    print(summary.loc[summary.selected_on_calibration].to_string(index=False))
    print(f'Saved {len(result)} scenarios to {target}')


if __name__ == '__main__':
    main()
