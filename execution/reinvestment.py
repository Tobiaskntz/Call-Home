"""Self-financing 60/40 transition ledger, USD, pre-tax.
Close-to-close ETF total returns; stock Close plus separate ex-date dividends.
Same-day settlement and immediate dividend reinvestment are approximations.
Run from repository root: python -m execution.reinvestment
"""
import numpy as np
import pandas as pd


def reinvest_60_40(ledger, market, arrival_price, *, equity_weight=.60,
                   rebalance='monthly'):
    """Evaluate a full liquidation ledger on an equal-length or longer path.

    market: ordered DatetimeIndex; stock_close, stock_dividend, equity_return,
    bond_return. First return is from arrival close to first session close.
    ledger: evaluate_schedule output, sessions 1..n in market order.
    Initial wealth is the concentrated block only. New money is split 60/40
    (or equity_weight); rebalance at the first session of a new month/year.
    No external cash flows, ETF trading costs, interest, taxes or options.
    """
    if not np.isfinite(arrival_price) or arrival_price <= 0:
        raise ValueError('Invalid arrival price')
    if not np.isfinite(equity_weight) or not 0 <= equity_weight <= 1:
        raise ValueError('Invalid equity weight')
    if rebalance not in ('monthly', 'annual', 'none'):
        raise ValueError('Invalid rebalancing rule')
    dates = market.index
    if (not isinstance(dates, pd.DatetimeIndex) or dates.hasnans or
            not dates.is_unique or not dates.is_monotonic_increasing or
            len(ledger) == 0 or len(ledger) > len(market)):
        raise ValueError('Invalid dates or ledger length')
    mcols = ['stock_close', 'stock_dividend', 'equity_return', 'bond_return']
    lcols = ['session', 'shares_before', 'shares_sold', 'shares_remaining',
             'close', 'net_proceeds', 'impact_cost', 'other_cost']
    m = market[mcols].astype(float)
    l = ledger[lcols].astype(float).reset_index(drop=True)
    if not np.isfinite(m.to_numpy()).all() or not np.isfinite(l.to_numpy()).all():
        raise ValueError('Nonfinite market or ledger inputs')
    if ((m.stock_close <= 0).any() or (m.stock_dividend < 0).any() or
            (m[['equity_return', 'bond_return']] <= -1).any().any() or
            (l[lcols[1:]] < 0).any().any()):
        raise ValueError('Invalid prices, dividends, returns or ledger amounts')
    n = len(l)
    if not np.array_equal(l.session.to_numpy(), np.arange(1, n+1)):
        raise ValueError('Ledger sessions must be 1..n')
    if not np.allclose(l.close, m.stock_close.iloc[:n], rtol=1e-10, atol=1e-10):
        raise ValueError('Ledger and market closes differ')
    shares = float(l.shares_before.iloc[0])
    if shares <= 0:
        raise ValueError('Initial shares must be positive')
    if (not np.allclose(l.shares_before-l.shares_sold, l.shares_remaining, rtol=1e-10, atol=1e-8) or
            not np.allclose(l.shares_before.iloc[1:], l.shares_remaining.iloc[:-1], rtol=1e-10, atol=1e-8) or
            abs(l.shares_remaining.iloc[-1]) > 1e-8 or
            not np.allclose(l.net_proceeds+l.impact_cost+l.other_cost, l.close*l.shares_sold,
                            rtol=1e-10, atol=1e-8)):
        raise ValueError('Inconsistent liquidation or sale accounting')
    initial = shares*arrival_price
    equity = bond = 0.
    prev_price, prev_wealth, prev_date = arrival_price, initial, None
    rows = []
    for i, (date, (price, div, er, br)) in enumerate(zip(dates, m.to_numpy())):
        stock_pnl = shares*(price-prev_price)
        dividend = shares*div  # held at prior close; today's sales are at close
        etf_pnl = equity*er+bond*br  # only previously invested capital earns today's return
        equity *= 1+er
        bond *= 1+br
        sold = proceeds = impact = fees = 0.
        if i < n:
            sale = l.iloc[i]
            sold, proceeds, impact, fees = (sale[k] for k in ('shares_sold', 'net_proceeds', 'impact_cost', 'other_cost'))
            shares = float(sale.shares_remaining)
        flow = proceeds+dividend
        equity += equity_weight*flow
        bond += (1-equity_weight)*flow
        change = prev_date is not None and (
            (rebalance == 'monthly' and (date.year, date.month) != (prev_date.year, prev_date.month)) or
            (rebalance == 'annual' and date.year != prev_date.year))
        transfer = 0.
        if change:
            target = equity_weight*(equity+bond)
            transfer = target-equity  # signed: positive = bonds to equities
            equity, bond = target, equity+bond-target
        etf = equity+bond
        stock = shares*price
        wealth = stock+etf
        pnl = stock_pnl+dividend+etf_pnl-impact-fees
        if not np.isclose(wealth-prev_wealth, pnl, rtol=1e-8, atol=1e-8*max(1., prev_wealth)):
            raise RuntimeError('Self-financing identity failed')
        rows.append(dict(date=date, shares_sold=sold, shares_remaining=shares,
                         net_proceeds=proceeds, stock_dividend_cash=dividend,
                         impact_cost=impact, other_cost=fees, stock_price_pnl=stock_pnl,
                         etf_pnl=etf_pnl, equity_value=equity, bond_value=bond,
                         etf_value=etf, stock_value=stock, cash_value=0., wealth=wealth,
                         equity_weight_etf=equity/etf if etf else np.nan,
                         stock_weight_total=stock/wealth if wealth else np.nan,
                         rebalance=change, rebalance_transfer=transfer,
                         wealth_return=wealth/prev_wealth-1))
        prev_price, prev_wealth, prev_date = price, wealth, date
    out = pd.DataFrame(rows).set_index('date')
    w = np.r_[initial, out.wealth.to_numpy()]
    drawdown = w/np.maximum.accumulate(w)-1
    summary = dict(initial_wealth=initial, final_wealth=float(w[-1]),
                   total_return=float(w[-1]/initial-1), max_drawdown=float(drawdown.min()),
                   annualized_vol=float(out.wealth_return.std(ddof=1)*np.sqrt(252)) if len(out)>1 else np.nan,
                   evaluation_days=len(out), liquidation_days=int(l.loc[l.shares_sold>0, 'session'].max()),
                   rebalance_rule=rebalance, target_equity_weight=equity_weight,
                   rebalance_turnover_usd=float(out.rebalance_transfer.abs().sum()))
    for col in ('net_proceeds', 'stock_dividend_cash', 'stock_price_pnl', 'etf_pnl', 'impact_cost', 'other_cost'):
        summary[col+'_total'] = float(out[col].sum())
    return out, summary


def run_demo(data, starts=('2020-01-01', '2022-01-01', '2024-01-01')):
    """Illustrative historical paths, not the full calibration/validation study."""
    from config.parameters import EQUITY_WEIGHT, BOND_WEIGHT, KAPPA_T
    from execution.immediate_sale import immediate_sale
    from execution.twap import twap
    from execution.almgren_chriss import almgren_chriss
    from execution.nonlinear_execution import optimize_execution
    from execution.schedule import evaluate_schedule
    if not np.isclose(EQUITY_WEIGHT+BOND_WEIGHT, 1.):
        raise ValueError('ETF weights must sum to one')
    if not isinstance(data.index, pd.DatetimeIndex) or not data.index.is_unique or not data.index.is_monotonic_increasing:
        raise ValueError('Data must have unique ordered dates')
    summaries, paths = [], []
    for start in starts:
        j = data.index.searchsorted(pd.Timestamp(start))
        if j < 1 or j+252 > len(data):
            raise ValueError(f'Insufficient observations for {start}')
        market = data.iloc[j:j+252]
        price = float(data.stock_close.iloc[j-1])
        adv, sigma = (float(market[k].iloc[0]) for k in ('adv_20', 'vol_daily_20'))
        quantity = 1e9/price
        for days in (21, 126):
            inputs = market.iloc[:days]
            models = [('M1', immediate_sale(quantity, days)), ('M2', twap(quantity, days))]
            models += [(f'M3_kT_{k:g}', almgren_chriss(quantity, days, k)) for k in KAPPA_T]
            opt = optimize_execution(quantity, days, price, adv, sigma, 1., .5, average_factor=2/3)
            models.append(('M3plus_rho_1', opt.sales))
            for model, sales in models:
                ledger, execution = evaluate_schedule(sales, price, inputs.stock_close,
                    inputs.adv_20, inputs.vol_daily_20, .5, average_factor=2/3,
                    allow_extrapolation=True)
                for rule in ('monthly', 'none'):
                    path, s = reinvest_60_40(ledger, market, price, equity_weight=EQUITY_WEIGHT, rebalance=rule)
                    meta = dict(start=market.index[0].date().isoformat(), model=model,
                                planned_days=days, rebalance_rule=rule, y=.5, average_factor=2/3,
                                above_limit=execution['above_limit'], extrapolated=execution['extrapolated'],
                                max_participation=execution['max_participation'],
                                execution_shortfall_usd=execution['shortfall_usd'])
                    summaries.append({**s, **meta})
                    paths.append(path.reset_index().assign(**meta))
    return pd.DataFrame(summaries), pd.concat(paths, ignore_index=True)


def main():
    from pathlib import Path
    from config.parameters import TICKER
    root = Path(__file__).resolve().parents[1]
    data = pd.read_csv(root/'data'/'processed'/f'{TICKER}_clean.csv', parse_dates=['Date']).set_index('Date').sort_index()
    summary, paths = run_demo(data)
    target = root/'results'/'csv'
    target.mkdir(parents=True, exist_ok=True)
    summary.to_csv(target/f'{TICKER}_reinvestment_comparison.csv', index=False)
    paths.to_csv(target/f'{TICKER}_reinvestment_paths.csv', index=False)
    print(f'{TICKER}: {len(summary)} illustrative scenarios; {len(paths)} daily rows')
    print(summary.loc[(summary.start.str.startswith('2024')) & (summary.planned_days==21) & (summary.rebalance_rule=='monthly'),
        ['model', 'final_wealth', 'total_return', 'max_drawdown', 'above_limit']].to_string(index=False))
    print(f'Saved results to {target}')


if __name__ == '__main__':
    main()
