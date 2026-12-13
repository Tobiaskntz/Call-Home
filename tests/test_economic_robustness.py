import numpy as np
import pandas as pd
import pytest
from backtesting.economic_robustness import A, R, Scenario, scenarios, run, summarize
from execution.relative_execution import run as relative_run


def market_data():
    rng=np.random.default_rng(42)
    e,b=rng.normal(.0002,.009,330),rng.normal(.0001,.003,330)
    a=.7*e+.3*b+rng.normal(.0003,.012,330)
    return pd.DataFrame(dict(stock_total_log_return=np.log1p(a),equity_return=e,bond_return=b,
        stock_close=100*np.cumprod(1+a),stock_dividend=0.,adv_20=1e7,vol_daily_20=.02,
        risk_free_cc_prev=0.),index=pd.bdate_range('2020-01-01',periods=330))


@pytest.fixture(scope='module')
def study():
    cases=scenarios()+[Scenario('infeasible_test',cap=.001)]
    return run(market_data(),[(70,'validation')],cases=cases)


def test_grid():
    s=scenarios()
    assert len(s)==14 and len({v.name for v in s})==14
    assert s[0]==Scenario()
    for case in s:
        if case.name.startswith('surprise'):
            assert case.y==.5 and case.realized_y>.5


@pytest.mark.parametrize('kwargs',[{'y':-1},{'realized_y':np.nan},{'fees_bps':-1},{'cap':0},{'equity_weight':1.1}])
def test_invalid(kwargs):
    with pytest.raises(ValueError): Scenario(**kwargs)


def select(detail,scenario):
    return detail.loc[detail.scenario.eq(scenario)].set_index(['start','block','model']).sort_index()


def test_baseline_legacy(study):
    d,_=study
    baseline=select(d,'base')
    old=relative_run(market_data(),[(70,'validation')],matched=True).set_index(['start','block','model']).sort_index()
    pd.testing.assert_frame_equal(baseline[old.columns],old,check_dtype=False)


def test_fees(study):
    d,_=study; a,b=select(d,'base'),select(d,'fees10')
    for k in ('inventory_days','forecast_impact_usd','impact_cost_total','stock_price_pnl_total'):
        np.testing.assert_allclose(a[k],b[k])
    np.testing.assert_allclose(b.other_cost_total,(b.net_proceeds_total+b.impact_cost_total+b.other_cost_total)*.001)
    assert (b.final_wealth<a.final_wealth).all()


def test_surprise(study):
    d,_=study; a,b=select(d,'base'),select(d,'surprise2')
    np.testing.assert_allclose(a.inventory_days,b.inventory_days)
    np.testing.assert_allclose(a.forecast_impact_usd,b.forecast_impact_usd)
    np.testing.assert_allclose(4*a.impact_cost_total,b.impact_cost_total)
    assert (b.final_wealth<a.final_wealth).all()


def test_y_structural(study):
    d,_=study; a,b=select(d,'base'),select(d,'y2')
    assert (b.inventory_days>=a.inventory_days-1e-8).all()
    assert (b.inventory_days>a.inventory_days+1e-8).any()


def test_target(study):
    d,_=study; a,b=select(d,'base'),select(d,'equity0.8')
    aa=a.xs(A,level='model'); bb=b.xs(A,level='model')
    np.testing.assert_allclose(aa.inventory_days,bb.inventory_days)
    np.testing.assert_allclose(aa.impact_cost_total,bb.impact_cost_total)
    assert not np.allclose(a.sigma_relative,b.sigma_relative)
    assert not np.allclose(a.target_terminal_return,b.target_terminal_return)


def test_cap_and_infeasible(study):
    d,s=study
    ok=d.loc[d.status.eq('ok')]
    assert (ok.max_participation<=ok.cap+1e-9).all()
    z=s.loc[s.scenario.eq('infeasible_test') & s.block.eq('10 ADV')].iloc[0]
    assert not z.complete and z.paired_completed==0 and np.isnan(z.delta_ce)


def test_accounting_and_summary(study):
    d,s=study; ok=d.loc[d.status.eq('ok')]
    np.testing.assert_allclose(ok.final_wealth,ok.initial_wealth+ok.stock_price_pnl_total+
        ok.stock_dividend_cash_total+ok.etf_pnl_total-ok.impact_cost_total-ok.other_cost_total,rtol=1e-10)
    assert len(d)==90 and len(s)==45
    assert (s.loc[s.scenario.eq('base'),'change_delta_ce']==0).all()
    np.testing.assert_allclose(s.loc[s.complete,'delta_ce'],s.loc[s.complete,'rel_ce']-s.loc[s.complete,'abs_ce'])


@pytest.mark.parametrize('problem',['duplicate','missing'])
def test_reject_incomplete_calendar(study,problem):
    d,_=study
    broken=pd.concat([d,d.iloc[:1]]) if problem=='duplicate' else d.iloc[:-1]
    with pytest.raises(ValueError): summarize(broken)
