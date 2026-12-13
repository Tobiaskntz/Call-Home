import numpy as np
import pytest
from execution.nonlinear_execution import optimize_execution, snapshot, InfeasibleSchedule, _terms
from execution.compare_schedules import compare_snapshot


@pytest.mark.parametrize('days', [1, 21, 63, 126, 252])
def test_zero_risk_twap(days):
    o = optimize_execution(1000, days, 100, 10000, .02, 0.)
    np.testing.assert_allclose(o.sales, 1000/days)
    assert o.optimality_gap_usd < 1e-7


def test_variable_forecast():
    o = optimize_execution(1000, 3, 100, [10000, 20000, 30000], .02, 0.)
    np.testing.assert_allclose(o.sales, [1000/6, 2000/6, 3000/6])


def test_gradient():
    z = np.array([.2,.3,.5])
    c = np.array([.01,.02,.03])
    _, g = _terms(z,c,.02)
    for j in range(len(z)):
        d = np.eye(len(z))[j]*1e-6
        assert g[j] == pytest.approx((_terms(z+d,c,.02)[0]-_terms(z-d,c,.02)[0])/2e-6)


@pytest.mark.parametrize('rho', [.01, .1, 1., 10.])
def test_feasible_dominates_benchmarks(rho):
    s,l = snapshot(250,4e7,.02,4e6,21,rho)
    baseline,_ = compare_snapshot(250,4e7,.02,4e6,21,.5,2/3)
    base = baseline.loc[~baseline.above_limit]
    best = (base.impact_cost_usd + rho/1e9 * base.timing_risk_usd**2).min()
    assert s['objective_usd'] <= best + .01
    assert l.shares_sold.sum() == pytest.approx(4e6)
    assert l.shares_remaining.iloc[-1] == 0
    assert not s['above_limit']
    assert s['optimality_gap_usd'] <= .001*s['objective_usd']


def test_binding_and_infeasible():
    with pytest.raises(InfeasibleSchedule):
        optimize_execution(10000,9,100,10000,.02,1.)
    o = optimize_execution(10000,10,100,10000,.02,10.)
    np.testing.assert_allclose(o.sales,1000)
    o = optimize_execution(10000,12,100,10000,.02,10.)
    assert o.sales.max() == pytest.approx(1000)
    assert o.sales.sum() == pytest.approx(10000)
    assert np.all(o.sales <= 1000+1e-6)


def test_risk_monotonicity():
    a,_ = snapshot(250,4e7,.02,4e6,21,.01)
    b,_ = snapshot(250,4e7,.02,4e6,21,10.)
    assert a['impact_cost_usd'] < b['impact_cost_usd']
    assert a['timing_risk_usd'] > b['timing_risk_usd']


@pytest.mark.parametrize('args', [(0,2,100,1000,.02,1), (100,2,100,0,.02,1),
                                 (100,2,100,1000,.02,-1), (100,2,100,[1000],.02,1)])
def test_invalid(args):
    with pytest.raises(ValueError):
        optimize_execution(*args)


def test_zero_impact():
    o = optimize_execution(1500,3,100,10000,.02,1.,y=0)
    np.testing.assert_allclose(o.sales,[1000,500,0],atol=1e-8)


def test_variable_forecast_positive_risk():
    adv = np.array([10000.,20000.,5000.,15000.])
    o = optimize_execution(2500,4,100,adv,.02,2.)
    assert o.sales.sum() == pytest.approx(2500)
    assert np.all(o.sales <= .1*adv+1e-7)
    assert o.optimality_gap_usd < .001


def test_two_day_grid():
    o = optimize_execution(1000,2,100,10000,.02,.1)
    z = np.linspace(0,1,10001)
    c = .02*np.sqrt(.1)
    values = c*(z**1.5+(1-z)**1.5)+.1*.02**2*(1+(1-z)**2)
    assert o.objective_usd <= 1e5*values.min()+1e-6


@pytest.mark.parametrize('days', [63,126,252])
def test_long_horizon(days):
    o = optimize_execution(1e6/273,days,273,42532375,.00683,10.,y=.5,average_factor=2/3)
    assert o.sales.sum() == pytest.approx(1e6/273)
    assert o.optimality_gap_usd < .01
