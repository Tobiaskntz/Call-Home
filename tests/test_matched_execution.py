import numpy as np
import pandas as pd
import pytest
from execution.relative_execution import estimate_risk, forecast_metrics, optimize_relative, run, summarize


def market_data():
    rng = np.random.default_rng(42)
    e, b = rng.normal(0, .01, 340), rng.normal(0, .004, 340)
    a = .6*e + .4*b + rng.normal(0, .006, 340)
    return pd.DataFrame(dict(stock_total_log_return=np.log1p(a), equity_return=e,
        bond_return=b, stock_close=100*np.cumprod(1+a), stock_dividend=0.,
        adv_20=10000., vol_daily_20=.02, risk_free_cc_prev=0.),
        index=pd.bdate_range('2020-01-01', periods=340))


def experiment(data, matched, lookback=63):
    return run(data, [(260, 'calibration'), (300, 'validation')], lookback=lookback,
               horizons=(5,), rhos=(.01, 1.), fixed_blocks=(100000.,), adv_blocks=(10,),
               evaluation_days=10, matched=matched)


def test_impact_independent_of_risk_sigma():
    q = np.array([400., 600.])
    old = forecast_metrics(q, 100, 10000, .02, .012, .1)
    new = forecast_metrics(q, 100, 10000, .02, .012, .1, sigma_absolute=.015)
    assert new['forecast_impact_usd'] == old['forecast_impact_usd']
    assert new['objective_relative_usd'] == old['objective_relative_usd']
    assert new['forecast_absolute_risk_usd'] == pytest.approx(old['forecast_absolute_risk_usd']*.75)
    assert new['objective_absolute_usd'] == pytest.approx(new['forecast_impact_usd'] + .1/100000*new['forecast_absolute_risk_usd']**2)


@pytest.mark.parametrize('lookback', [20, 63, 252])
def test_matched_pair_and_legacy_invariance(lookback):
    d = market_data()
    old, new = experiment(d, False, lookback), experiment(d, True, lookback)
    assert len(new) == 16
    assert new.status.eq('infeasible').sum() == 8
    assert set(new.model) == {'M3plus_matched', 'M3R'}
    assert set(old.model) == {'M3plus', 'M3R'}
    assert new.sigma_impact.eq(.02).all()
    assert new.matched_risk.all()
    assert (new.estimate_end < new.start).all()
    for j in (260, 300):
        r = estimate_risk(d, j, lookback)
        subset = new.loc[new.start.eq(d.index[j])]
        np.testing.assert_allclose(subset.sigma_absolute, r.stock_sigma)
        np.testing.assert_allclose(subset.loc[subset.model.eq('M3plus_matched'), 'sigma_risk_used'], r.stock_sigma)
        np.testing.assert_allclose(subset.loc[subset.model.eq('M3R'), 'sigma_risk_used'], r.relative_sigma)
        np.testing.assert_allclose(subset.matched_variance_ratio, (r.relative_sigma/r.stock_sigma)**2)
    # Only the absolute comparator and absolute cross-objective may change.
    fields = ['total_return', 'final_wealth', 'impact_cost_bps', 'inventory_days',
              'tracking_error_annual', 'objective_relative_usd', 'forecast_impact_usd']
    pd.testing.assert_frame_equal(old.loc[old.model.eq('M3R'), fields].reset_index(drop=True),
                                  new.loc[new.model.eq('M3R'), fields].reset_index(drop=True))
    for _, pair in new.loc[new.status.eq('ok')].groupby(['start','block','days','parameter']):
        a, r = (pair.loc[pair.model.eq(m)].iloc[0] for m in ('M3plus_matched','M3R'))
        assert a.objective_absolute_usd <= r.objective_absolute_usd + a.optimality_gap_usd + 1e-6
        assert r.objective_relative_usd <= a.objective_relative_usd + r.optimality_gap_usd + 1e-6
        for row in (a, r):
            assert row.final_wealth == pytest.approx(row.initial_wealth + row.stock_price_pnl_total +
                row.stock_dividend_cash_total + row.etf_pnl_total - row.impact_cost_total - row.other_cost_total)


def test_equal_risk_and_zero_impact():
    for impact in (.02, 0.):
        a = optimize_relative(1000, 5, 100, 10000, impact, .01, .1)
        b = optimize_relative(1000, 5, 100, 10000, impact, .01, .1)
        np.testing.assert_array_equal(a.sales, b.sales)
        m = forecast_metrics(a.sales, 100, 10000, impact, .01, .1, y=1., factor=1., sigma_absolute=.01)
        assert m['objective_absolute_usd'] == pytest.approx(m['objective_relative_usd'])
        assert m['objective_absolute_usd'] == pytest.approx(a.objective_usd)


def test_future_data_does_not_change_forecast():
    d = market_data()
    a = experiment(d, True)
    d.loc[d.index[260:270], 'stock_total_log_return'] = .2
    d.loc[d.index[260:270], 'stock_close'] *= 1.1
    b = experiment(d, True)
    fields = ['sigma_absolute','sigma_relative','sigma_risk_used','forecast_impact_usd','inventory_days']
    pd.testing.assert_frame_equal(a.loc[a.start.eq(d.index[260]), fields].reset_index(drop=True),
                                  b.loc[b.start.eq(d.index[260]), fields].reset_index(drop=True))


def test_calibration_ignores_validation():
    r = experiment(market_data(), True)
    scores = summarize(r)
    keys = ['split','block','model','days','parameter']
    selected = scores.loc[scores.selected_on_calibration, keys].reset_index(drop=True)
    assert len(selected) == 4
    r.loc[r.split.eq('validation') & r.status.eq('ok'), 'total_return'] = .9
    s = summarize(r)
    pd.testing.assert_frame_equal(selected, s.loc[s.selected_on_calibration, keys].reset_index(drop=True))
