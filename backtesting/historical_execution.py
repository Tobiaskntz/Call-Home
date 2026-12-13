"""Monthly historical execution study. Run python -m backtesting.historical_execution.
Static plans, lagged inputs, common 252-session wealth horizon, no options.
Forecast cap and subsequent lagged-ADV breaches are distinct. Infeasible plans
are retained as status rows; extrapolated benchmarks are not recommendations.
"""
import argparse
import math
from pathlib import Path
import numpy as np
import pandas as pd
from config.parameters import (TICKER, WINDOW_START, WINDOW_END, CALIBRATION_YEARS,
    VALIDATION_YEARS, HORIZONS, KAPPA_T, BLOCK_ADV_MULTIPLE, BLOCK_ADV_SENSITIVITIES,
    EQUITY_WEIGHT, CVAR_LEVELS)
from execution.immediate_sale import immediate_sale
from execution.twap import twap
from execution.almgren_chriss import almgren_chriss
from execution.nonlinear_execution import optimize_execution, InfeasibleSchedule
from execution.schedule import evaluate_schedule
from execution.reinvestment import reinvest_60_40


def windows(data, start=WINDOW_START, end=WINDOW_END, calibration=CALIBRATION_YEARS,
            validation=VALIDATION_YEARS, evaluation_days=252):
    idx = data.index
    if not isinstance(idx, pd.DatetimeIndex) or idx.hasnans or not idx.is_unique or not idx.is_monotonic_increasing:
        raise ValueError('Expected unique chronological session dates')
    if evaluation_days < 2 or calibration[1] >= validation[0]:
        raise ValueError('Invalid horizon or overlapping split')
    months = pd.period_range(start, end, freq='M')
    rows = []
    for month in months:
        year = month.year
        split = ('calibration' if calibration[0] <= year <= calibration[1] else
                 'validation' if validation[0] <= year <= validation[1] else None)
        if split is None:
            continue
        j = int(idx.searchsorted(max(month.start_time, pd.Timestamp(start))))
        if j == 0 or j+evaluation_days > len(idx) or idx[j].to_period('M') != month or idx[j] > pd.Timestamp(end):
            continue
        last = idx[j+evaluation_days-1]
        if split == 'calibration' and last >= pd.Timestamp(f'{validation[0]}-01-01'):
            continue
        rows.append((j, split))
    return rows


def tail_loss(returns, level):
    """Empirical inverse-CDF VaR and integrated-quantile ES on signed losses."""
    loss = np.sort(-np.asarray(returns, dtype=float))
    if loss.ndim != 1 or not loss.size or not np.isfinite(loss).all() or not 0 < level < 1:
        raise ValueError('Invalid tail sample or level')
    n = len(loss)
    mass = (1-level)*n
    k = min(n-1, max(0, math.ceil(level*n)-1))
    full = min(n, int(math.floor(mass)))
    remainder = mass-full
    es = (loss[n-full:].sum() if full else 0.)
    if remainder > 0 and full < n:
        es += remainder*loss[n-full-1]
    return float(loss[k]), float(es/mass)


def risk_metrics(returns, risk_free_cc):
    r = np.asarray(returns, dtype=float)
    rf = np.asarray(risk_free_cc, dtype=float)
    if r.shape != rf.shape or not np.isfinite(r).all() or not np.isfinite(rf).all() or len(r) < 2:
        raise ValueError('Invalid daily returns or risk-free inputs')
    excess = r-np.expm1(rf/252)
    sd = excess.std(ddof=1)
    out = {'sharpe': float(np.sqrt(252)*excess.mean()/sd) if sd > 0 else np.nan}
    for level in CVAR_LEVELS:
        tag = str(round(level*100))
        out['daily_var_'+tag], out['daily_es_'+tag] = tail_loss(r, level)
    return out


def plan(quantity, days, price, adv, sigma, model, parameter, y, factor, cap):
    if model == 'M1':
        return immediate_sale(quantity, 1)
    if model == 'M2':
        return twap(quantity, days)
    if model == 'M3':
        return almgren_chriss(quantity, days, parameter)
    if model == 'M3plus':
        return optimize_execution(quantity, days, price, adv, sigma, parameter, y,
                                  average_factor=factor, participation_limit=cap).sales
    raise ValueError('Unknown model')


def buy_hold(market, arrival, gross):
    """Buy & hold AAPL with dividends reinvested in AAPL, no sale or costs."""
    prior = np.r_[arrival, market.stock_close.to_numpy()[:-1]]
    r = (market.stock_close.to_numpy()+market.stock_dividend.to_numpy())/prior-1
    wealth = gross*np.cumprod(1+r)
    w = np.r_[gross, wealth]
    return dict(initial_wealth=gross, final_wealth=wealth[-1], total_return=wealth[-1]/gross-1,
                annualized_vol=r.std(ddof=1)*np.sqrt(252),
                max_drawdown=(w/np.maximum.accumulate(w)-1).min()), r


def run(data, origins=None, *, horizons=HORIZONS, evaluation_days=252,
        fixed_blocks=(1e6, 1e9), adv_blocks=(BLOCK_ADV_MULTIPLE,),
        rhos=(.01,.1,1.,10.), y=.5, factor=2/3, fees_bps=0., cap=.10):
    """Return one row per window/block/model; no automatic deletion of failures."""
    if origins is None:
        origins = windows(data, evaluation_days=evaluation_days)
    if not origins or any(d < 1 or d > evaluation_days for d in horizons):
        raise ValueError('No eligible windows or invalid execution horizons')
    if not 0 < cap <= 1 or y < 0 or not 0 <= factor <= 1 or fees_bps < 0:
        raise ValueError('Invalid cost or cap assumptions')
    rows = []
    models = [('M1',1,0.), ('BH',0,0.)]
    for days in horizons:
        models += [('M2',days,0.)]+[('M3',days,float(k)) for k in KAPPA_T]
        models += [('M3plus',days,float(r)) for r in rhos]
    cols = ['stock_close','stock_dividend','equity_return','bond_return','adv_20',
            'vol_daily_20','risk_free_cc_prev']
    for j, split in origins:
        market = data.iloc[j:j+evaluation_days]
        if j < 1 or len(market) != evaluation_days or not np.isfinite(market[cols].to_numpy(dtype=float)).all():
            raise ValueError('Insufficient or invalid market observations')
        if (market.stock_close <= 0).any() or (market.adv_20 <= 0).any() or (market.vol_daily_20 < 0).any() or (market.stock_dividend < 0).any():
            raise ValueError('Invalid prices, volatility, volume or dividends')
        price = float(data.stock_close.iloc[j-1])
        adv, sigma = float(market.adv_20.iloc[0]), float(market.vol_daily_20.iloc[0])
        blocks = [(f'USD {v:g}', v/price) for v in fixed_blocks]+[(f'{m:g} ADV',m*adv) for m in adv_blocks]
        rf = market.risk_free_cc_prev.to_numpy()
        for block, quantity in blocks:
            gross = price*quantity
            for model, days, parameter in models:
                meta = dict(start=market.index[0], end=market.index[-1], split=split,
                            block=block, model=model, days=days, parameter=parameter,
                            initial_wealth=gross, arrival_price=price, start_adv=adv,
                            start_sigma=sigma, y=y, average_factor=factor, fees_bps=fees_bps, cap=cap)
                if model == 'BH':
                    s, r = buy_hold(market, price, gross)
                    rows.append({**meta, **s, **risk_metrics(r,rf), 'status':'ok',
                                 'forecast_feasible':True,'above_limit':False,'extrapolated':False})
                    continue
                try:
                    q = plan(quantity,days,price,adv,sigma,model,parameter,y,factor,cap)
                except InfeasibleSchedule:
                    rows.append({**meta,'status':'infeasible','forecast_feasible':False})
                    continue
                inputs = market.iloc[:days]
                ledger, ex = evaluate_schedule(q,price,inputs.stock_close,inputs.adv_20,
                    inputs.vol_daily_20,y,average_factor=factor,fees_bps=fees_bps,
                    participation_limit=cap,allow_extrapolation=True)
                path,s = reinvest_60_40(ledger,market,price,equity_weight=EQUITY_WEIGHT)
                rows.append({**meta, **s, **risk_metrics(path.wealth_return,rf), 'status':'ok',
                    'forecast_feasible':bool(np.max(q/adv)<=cap+1e-10),
                    'above_limit':bool(ex['max_participation']>cap+1e-10),
                    'extrapolated':ex['extrapolated'], 'max_participation':ex['max_participation'],
                    'shortfall_bps':ex['shortfall_bps'],'timing_cost_bps':ex['timing_cost_bps'],
                    'impact_cost_bps':ex['impact_cost_bps'],'other_cost_bps':ex['other_cost_bps'],
                    'timing_risk_usd':ex['timing_risk_usd']})
    result = pd.DataFrame(rows)
    for model, tag in [('M1','m1'),('BH','bh')]:
        bench = result.loc[result.model.eq(model), ['start','split','block','total_return']].rename(columns={'total_return':'return_'+tag})
        result = result.merge(bench,on=['start','split','block'],how='left',validate='many_to_one')
        result['excess_vs_'+tag] = result.total_return-result['return_'+tag]
    return result


KEYS = ['block','model','days','parameter']


def certainty_equivalent(returns, gamma=3.):
    wealth = 1+np.asarray(returns,dtype=float)
    if not np.isfinite(wealth).all() or (wealth<=0).any() or not wealth.size or gamma<0:
        raise ValueError('Invalid CRRA inputs')
    if gamma == 1:
        return float(np.exp(np.log(wealth).mean())-1)
    return float(np.mean(wealth**(1-gamma))**(1/(1-gamma))-1)


def calibrate(results, gamma=3.):
    """Select M3+ only on complete calibration cohorts and forecast feasibility."""
    train = results.loc[results.split.eq('calibration')]
    rows = []
    for block, group in train.groupby('block'):
        starts = set(group.start)
        for keys,g in group.loc[group.model.eq('M3plus')].groupby(KEYS):
            eligible = (len(g)==len(starts) and set(g.start)==starts and
                        g.status.eq('ok').all() and g.forecast_feasible.eq(True).all())
            ce = certainty_equivalent(g.total_return,gamma) if eligible else np.nan
            rows.append(dict(zip(KEYS,keys), gamma=gamma, eligible=eligible,
                             calibration_windows=len(g), ce=ce, selected=False))
    scores = pd.DataFrame(rows,columns=KEYS+['gamma','eligible','calibration_windows','ce','selected'])
    for _,g in scores.loc[scores.eligible.eq(True)].groupby('block'):
        winner = g.sort_values(['ce','days','parameter'],ascending=[False,True,True]).index[0]
        scores.loc[winner,'selected'] = True
    return scores


def aggregate(results):
    rows = []
    for keys,g in results.groupby(['split']+KEYS):
        ok = g.loc[g.status.eq('ok')]
        row = dict(zip(['split']+KEYS,keys), windows=len(g), completed=len(ok),
                   forecast_feasible=int(g.forecast_feasible.eq(True).sum()),
                   lagged_cap_breaches=int(ok.above_limit.eq(True).sum()),
                   extrapolations=int(ok.extrapolated.eq(True).sum()))
        if len(ok):
            r = ok.total_return.to_numpy()
            row.update(mean_return=r.mean(), median_return=np.median(r),
                       ce_gamma3=certainty_equivalent(r), loss_frequency=(r<0).mean(),
                       mean_vol=ok.annualized_vol.mean(), mean_drawdown=ok.max_drawdown.mean(),
                       mean_sharpe=ok.sharpe.mean(), mean_is_bps=ok.shortfall_bps.mean() if 'shortfall_bps' in ok else np.nan,
                       mean_excess_vs_m1=ok.excess_vs_m1.mean(), mean_excess_vs_bh=ok.excess_vs_bh.mean(),
                       win_vs_m1=(ok.excess_vs_m1>0).mean(), win_vs_bh=(ok.excess_vs_bh>0).mean())
            for level in CVAR_LEVELS:
                tag = str(round(100*level))
                row['terminal_var_'+tag],row['terminal_es_'+tag] = tail_loss(r,level)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--y',type=float,default=.5)
    parser.add_argument('--factor',type=float,default=2/3)
    parser.add_argument('--fees-bps',type=float,default=0.)
    parser.add_argument('--extended-blocks',action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    data = pd.read_csv(root/'data'/'processed'/f'{TICKER}_clean.csv',parse_dates=['Date']).set_index('Date').sort_index()
    results = run(data,fixed_blocks=(1e6,1e8,1e9) if args.extended_blocks else (1e6,1e9),
                  adv_blocks=tuple(sorted(set((2,BLOCK_ADV_MULTIPLE,*BLOCK_ADV_SENSITIVITIES)))) if args.extended_blocks else (BLOCK_ADV_MULTIPLE,),
                  y=args.y,factor=args.factor,fees_bps=args.fees_bps)
    scores = calibrate(results)
    chosen = scores.loc[scores.selected,KEYS].assign(calibrated_choice=True)
    results = results.merge(chosen,on=KEYS,how='left',validate='many_to_one')
    results['calibrated_choice'] = results.calibrated_choice.eq(True)
    target = root/'results'/'csv'
    target.mkdir(parents=True,exist_ok=True)
    suffix = f'y{args.y:g}_a{args.factor:.6g}_fees{args.fees_bps:g}'+('_extended' if args.extended_blocks else '')
    for name,frame in [('windows',results),('calibration',scores),('summary',aggregate(results))]:
        frame.to_csv(target/f'{TICKER}_backtest_{name}_{suffix}.csv',index=False)
    print(results.groupby(['split','status']).size().to_string())
    print('Calibration choices (forecast-feasible only; actual lagged-cap breaches reported separately):')
    print(scores.loc[scores.selected].to_string(index=False))
    print(f'Saved results to {target}')


if __name__ == '__main__':
    main()
