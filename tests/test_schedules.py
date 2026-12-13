import numpy as np
import pytest
from execution.immediate_sale import immediate_sale
from execution.twap import twap
from execution.almgren_chriss import almgren_chriss
from execution.schedule import evaluate_schedule
from execution.compare_schedules import compare_snapshot


@pytest.mark.parametrize('maker', [immediate_sale, twap, lambda x,t: almgren_chriss(x,t,1), lambda x,t: almgren_chriss(x,t,3)])
@pytest.mark.parametrize('days', [1,21,252])
def test_conservation(maker, days):
    q = maker(1e6, days)
    assert len(q) == days and (q >= 0).all()
    assert q.sum() == pytest.approx(1e6)
    ledger, summary = evaluate_schedule(q, 250, 250, 1e8, .02)
    assert ledger.shares_remaining.iloc[-1] == 0
    assert summary['net_proceeds_usd']+summary['shortfall_usd'] == pytest.approx(250e6)


def test_urgency():
    np.testing.assert_allclose(almgren_chriss(100,21,0),twap(100,21))
    q1,q3 = (almgren_chriss(100,21,k) for k in (1,3))
    assert q3[0] > q1[0] > 100/21
    assert np.all(np.diff(q3) <= 1e-10)
    assert almgren_chriss(100,21,1000).sum() == pytest.approx(100)


def test_cost_risk_order():
    df,_ = compare_snapshot(250,4e7,.02,4e6,21,.5,2/3)
    d = df.set_index('model')
    order = ['M1','M3_kT_3','M3_kT_1','M2']
    assert np.all(np.diff(d.loc[order,'impact_cost_usd']) < 0)
    assert np.all(np.diff(d.loc[order,'timing_risk_usd']) > 0)
    assert d.loc['M1','timing_risk_usd'] == pytest.approx(4e6*250*.02)
    assert d.loc['M2','impact_cost_usd'] == pytest.approx(1e9*(2/3)*.5*.02*np.sqrt(.1/21))


def test_realized_accounting():
    ledger,s = evaluate_schedule([40,60],100,[90,110],[1000,1000],[.02,.03],fees_bps=2)
    assert s['timing_cost_usd'] == pytest.approx(-200)
    assert s['shortfall_usd'] == pytest.approx(10000-s['net_proceeds_usd'])
    assert s['shortfall_usd'] == pytest.approx(s['timing_cost_usd']+s['impact_cost_usd']+s['other_cost_usd'])
    assert s['timing_risk_usd'] == pytest.approx(2*np.sqrt(100**2+60**2))


def test_flags():
    with pytest.raises(ValueError,match='extrapolation'):
        evaluate_schedule([2000],100,100,1000,.02)
    _,s = evaluate_schedule([2000],100,100,1000,.02,allow_extrapolation=True)
    assert s['above_limit'] and s['extrapolated']


@pytest.mark.parametrize('args',[(-1,21),(100,0),(100,2.5)])
def test_invalid(args):
    with pytest.raises(ValueError):
        twap(*args)


def test_invalid_path():
    with pytest.raises(ValueError):
        evaluate_schedule([1,2],100,[100],1000,.02)
    with pytest.raises(ValueError):
        almgren_chriss(100,21,-1)
