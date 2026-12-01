import numpy as np
import pandas as pd
import pytest
from execution.relative_execution import (estimate_risk, optimize_relative,
    forecast_metrics, target_path)
from execution.nonlinear_execution import optimize_execution, InfeasibleSchedule


def data():
    rng = np.random.default_rng(42)
    e,b = rng.normal(0,.01,100),rng.normal(0,.004,100)
    a = .6*e+.4*b+rng.normal(0,.006,100)
    return pd.DataFrame(dict(stock_total_log_return=np.log1p(a),equity_return=e,bond_return=b),
                        index=pd.bdate_range('2020-01-01',periods=100))


def test_covariance_identity():
    r=estimate_risk(data(),70)
    w=np.array([1.,-.6,-.4])
    assert r.relative_sigma**2 == pytest.approx(w@r.covariance@w,abs=1e-15)
    assert r.observations==63
    assert r.last_date==data().index[69]
    assert np.linalg.eigvalsh(r.covariance).min()>=-1e-14


def test_no_lookahead():
    d=data(); a=estimate_risk(d,70)
    d.iloc[70:]=100.
    b=estimate_risk(d,70)
    np.testing.assert_array_equal(a.covariance,b.covariance)
    assert a.relative_sigma==b.relative_sigma


def test_identical_target():
    d=data(); d['stock_total_log_return']=np.log1p(.6*d.equity_return+.4*d.bond_return)
    assert estimate_risk(d,70).relative_sigma<1e-16


@pytest.mark.parametrize('bad',[np.nan,np.inf,-100.])
def test_bad_returns(bad):
    d=data(); d.iloc[60,0]=bad
    with pytest.raises(ValueError): estimate_risk(d,70)


def test_equal_sigma_recovers_m3plus():
    a=optimize_execution(1000,21,100,10000,.02,.1,.5,average_factor=2/3)
    b=optimize_relative(1000,21,100,10000,.02,.02,.1,.5,average_factor=2/3)
    np.testing.assert_allclose(a.sales,b.sales)
    assert a.objective_usd==b.objective_usd


@pytest.mark.parametrize('sr',[0.,.005,.02,.04])
def test_objective_and_cap(sr):
    o=optimize_relative(5000,21,100,10000,.02,sr,1.,.5,average_factor=2/3)
    m=forecast_metrics(o.sales,100,10000,.02,sr,1.)
    assert o.sales.sum()==pytest.approx(5000)
    assert o.sales.max()<=1000+1e-7
    assert o.objective_usd==pytest.approx(m['objective_relative_usd'])
    assert o.optimality_gap_usd<.01
    if sr==0: np.testing.assert_allclose(o.sales,5000/21)


def test_risk_monotonicity():
    low=optimize_relative(5000,21,100,10000,.02,.005,1.)
    high=optimize_relative(5000,21,100,10000,.02,.04,1.)
    assert high.sales[0]>low.sales[0]
    assert forecast_metrics(high.sales,100,10000,.02,.04,1.)['inventory_days'] < forecast_metrics(low.sales,100,10000,.02,.04,1.)['inventory_days']


def test_zero_impact_volatility():
    o=optimize_relative(1500,3,100,10000,0.,.02,1.)
    np.testing.assert_allclose(o.sales,[1000,500,0],atol=1e-8)
    assert o.objective_usd==pytest.approx(forecast_metrics(o.sales,100,10000,0.,.02,1.)['objective_relative_usd'])


def test_infeasible():
    with pytest.raises(InfeasibleSchedule): optimize_relative(10000,9,100,10000,.02,.01,1.)


def test_two_day_grid():
    o=optimize_relative(1000,2,100,10000,.02,.035,.1,.5,average_factor=2/3)
    z=np.linspace(0,1,10001)
    values=1e5*((2/3)*.5*.02*np.sqrt(.1)*(z**1.5+(1-z)**1.5)+.1*.035**2*(1+(1-z)**2))
    assert o.objective_usd<=values.min()+1e-6


def test_monthly_target():
    m=pd.DataFrame(dict(equity_return=[.2,0.,0.,.1],bond_return=[0.,0.,0.,0.]),
                   index=pd.to_datetime(['2024-01-30','2024-01-31','2024-02-01','2024-02-02']))
    np.testing.assert_allclose(target_path(m),[.12,0,0,.06],atol=1e-14)


def test_paired_run_and_calibration():
    from execution.relative_execution import run, summarize
    d=data(); d['stock_close']=100*np.exp(d.stock_total_log_return.cumsum()); d['stock_dividend']=0.
    d['adv_20']=10000.; d['vol_daily_20']=.02; d['risk_free_cc_prev']=0.
    result=run(d,[(65,'calibration'),(80,'validation')],lookback=20,horizons=(5,),rhos=(.01,1.),
               fixed_blocks=(1000.,),adv_blocks=(10,),evaluation_days=10)
    assert len(result)==16
    assert result.status.eq('infeasible').sum()==8
    ok=result[result.status.eq('ok')]
    assert np.isfinite(ok.tracking_error_annual).all()
    assert (ok.estimate_end<ok.start).all()
    assert not ok.above_limit.any()
    scores=summarize(result)
    selected=scores.loc[scores.selected_on_calibration,['split','block','model','days','parameter']]
    assert len(selected)==4
    result.loc[result.split.eq('validation') & result.status.eq('ok'),'total_return']=.9
    pd.testing.assert_frame_equal(selected.reset_index(drop=True),summarize(result).loc[lambda x:x.selected_on_calibration,['split','block','model','days','parameter']].reset_index(drop=True))
