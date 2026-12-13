import numpy as np
import pandas as pd
import pytest
from execution.reinvestment import reinvest_60_40, run_demo
from execution.schedule import evaluate_schedule


def market(prices=(100.,100.,100.), dividends=(0.,0.,0.), er=(0.,0.,0.), br=(0.,0.,0.)):
    return pd.DataFrame(dict(stock_close=prices, stock_dividend=dividends,
                             equity_return=er, bond_return=br),
                        index=pd.to_datetime(['2024-01-30','2024-01-31','2024-02-01']))


def run(m, q=(10.,0.,0.), **kwargs):
    l,_ = evaluate_schedule(q, 100., m.stock_close.iloc[:len(q)], 10000., .02, y=0.)
    return reinvest_60_40(l,m,100.,**kwargs)


def test_flat_self_financing():
    p,s = run(market(),(3.,3.,4.))
    np.testing.assert_allclose(p.wealth, 1000.)
    assert p.equity_value.iloc[-1] == pytest.approx(600.)
    assert p.bond_value.iloc[-1] == pytest.approx(400.)
    assert s['total_return'] == pytest.approx(0.)


def test_no_same_day_etf_return():
    p,_ = run(market(er=(.50,.10,0.),br=(.50,0.,0.)), rebalance='none')
    assert p.wealth.iloc[0] == pytest.approx(1000.)
    assert p.wealth.iloc[1] == pytest.approx(1060.)


def test_dividend_before_sale_and_no_double_count():
    p,s = run(market(prices=(99.,99.,99.),dividends=(1.,1.,1.)), (5.,5.,0.))
    assert p.stock_dividend_cash.tolist() == [10.,5.,0.]
    assert s['final_wealth'] == pytest.approx(1005.)


def test_monthly_rebalance_preserves_wealth():
    m = market(er=(0.,.20,0.))
    p,_ = run(m,rebalance='monthly')
    n,_ = run(m,rebalance='none')
    assert p.equity_weight_etf.iloc[1] > .60
    assert p.equity_weight_etf.iloc[2] == pytest.approx(.60)
    assert p.rebalance.tolist() == [False,False,True]
    assert p.rebalance_transfer.iloc[2] < 0
    assert p.wealth.iloc[-1] == pytest.approx(n.wealth.iloc[-1])


def test_annual_boundary():
    m = market(er=(0.,.20,0.))
    m.index = pd.to_datetime(['2023-12-28','2023-12-29','2024-01-02'])
    p,_ = run(m,rebalance='annual')
    assert p.equity_weight_etf.iloc[-1] == pytest.approx(.60)


def test_costs_once_and_common_horizon():
    m = market(er=(0.,.10,.10))
    l,_ = evaluate_schedule([10.],100.,100.,1000.,.02,y=.5,fees_bps=5)
    p,s = reinvest_60_40(l,m,100.,rebalance='none')
    assert len(p) == 3 and s['liquidation_days'] == 1
    assert p.wealth.iloc[0] == pytest.approx(l.net_proceeds.iloc[0])
    assert p.wealth.iloc[-1] > p.wealth.iloc[0]
    assert s['final_wealth']-s['initial_wealth'] == pytest.approx(s['etf_pnl_total']-s['impact_cost_total']-s['other_cost_total'])


def test_drawdown_includes_initial_wealth():
    p,s = run(market(prices=(90.,90.,90.)))
    assert s['max_drawdown'] == pytest.approx(-.10)
    assert p.wealth_return.iloc[0] == pytest.approx(-.10)


@pytest.mark.parametrize('column,value', [('stock_dividend',-1),('equity_return',-1),('stock_close',np.nan)])
def test_bad_market(column,value):
    m = market()
    l,_ = evaluate_schedule([10.],100.,100.,1000.,.02)
    m.loc[m.index[-1],column] = value
    with pytest.raises(ValueError):
        reinvest_60_40(l,m,100.)


@pytest.mark.parametrize('column', ['net_proceeds','shares_remaining','close','session'])
def test_bad_ledger(column):
    l,_ = evaluate_schedule([10.],100.,100.,1000.,.02)
    l.loc[0,column] += 1.
    with pytest.raises(ValueError):
        reinvest_60_40(l,market(),100.)


def test_demo():
    dates = pd.bdate_range('2019-12-01', '2025-12-31')
    rng = np.random.default_rng(42)
    p = 100*np.exp(np.cumsum(rng.normal(0,.01,len(dates))))
    d = pd.DataFrame(dict(stock_close=p, stock_dividend=0., equity_return=.0003,
                          bond_return=.0001, adv_20=1e8, vol_daily_20=.02), index=dates)
    summary, paths = run_demo(d)
    assert len(summary) == 60 and len(paths) == 15120
    assert (summary.evaluation_days == 252).all()
    assert np.isfinite(summary.final_wealth).all()
    assert (paths.groupby(['start','model','planned_days','rebalance_rule']).shares_remaining.last()==0).all()
