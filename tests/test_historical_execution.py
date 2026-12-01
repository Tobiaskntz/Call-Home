import numpy as np
import pandas as pd
import pytest
from backtesting.historical_execution import (windows, tail_loss, run, calibrate,
    aggregate, plan, certainty_equivalent)


def data():
    idx = pd.bdate_range('2011-01-01','2020-12-31')
    return pd.DataFrame(dict(stock_close=100.,stock_dividend=0.,equity_return=0.,
        bond_return=0.,adv_20=1e7,vol_daily_20=.02,risk_free_cc_prev=0.),index=idx)


def test_windows():
    d=data(); w=windows(d,start='2012-01-01',end='2019-12-31')
    assert len(w)==84
    assert all(d.index[j].year!=2018 for j,_ in w)
    assert max(d.index[j+251] for j,s in w if s=='calibration') < min(d.index[j] for j,s in w if s=='validation')


def test_purge_crossing_outcomes():
    d=data(); w=windows(d,start='2012-01-01',end='2019-12-31',evaluation_days=520)
    assert all(d.index[j+519]<pd.Timestamp('2019-01-01') for j,s in w if s=='calibration')


def test_tail_fractional():
    assert tail_loss([-.4,-.2,0.,.1],.75)==pytest.approx((.2,.4))
    assert tail_loss([-.4,-.2,0.,.1],.625)==pytest.approx((.2,1/3))


def test_flat_and_costs():
    d=data(); result=run(d,[(300,'calibration'),(2100,'validation')],horizons=(5,),evaluation_days=10,
        fixed_blocks=(1e6,),adv_blocks=(),rhos=(0.,1.))
    assert len(result)==14
    assert result.status.eq('ok').all()
    bh=result.loc[result.model.eq('BH')]; assert np.allclose(bh.total_return,0)
    sold=result.loc[~result.model.eq('BH')]
    np.testing.assert_allclose(sold.total_return,-sold.impact_cost_bps/1e4,atol=1e-10)
    assert calibrate(result).selected.sum()==1
    assert aggregate(result).windows.sum()==len(result)


def test_infeasible_and_breaches_retained():
    result=run(data(),[(300,'calibration')],horizons=(5,),evaluation_days=10,
        fixed_blocks=(),adv_blocks=(10,),rhos=(1.,))
    assert result.loc[result.model.eq('M3plus'),'status'].item()=='infeasible'
    assert result.loc[result.model.eq('M1'),'extrapolated'].item()
    assert not calibrate(result).selected.any()


def test_selection_ignores_validation():
    d=data(); result=run(d,[(300,'calibration'),(2100,'validation')],horizons=(5,),evaluation_days=10,
        fixed_blocks=(1e6,),adv_blocks=(),rhos=(.1,1.))
    a=calibrate(result)
    result.loc[result.split.eq('validation'),'total_return']=100.
    pd.testing.assert_frame_equal(a,calibrate(result))


def test_plan_and_future_market_separation():
    d=data(); j=300
    a=plan(1000,5,d.stock_close.iloc[j-1],d.adv_20.iloc[j],d.vol_daily_20.iloc[j],'M3plus',1.,.5,2/3,.1)
    d.iloc[j+1:,d.columns.get_loc('stock_close')]=500.
    d.iloc[j+1:,d.columns.get_loc('adv_20')]=1.
    b=plan(1000,5,d.stock_close.iloc[j-1],d.adv_20.iloc[j],d.vol_daily_20.iloc[j],'M3plus',1.,.5,2/3,.1)
    np.testing.assert_array_equal(a,b)


def test_ce():
    assert certainty_equivalent([.1,.1],3)==pytest.approx(.1)
    assert certainty_equivalent([-.2,.2],3)<0
    assert certainty_equivalent([-.2,.2],1)==pytest.approx(np.sqrt(.96)-1)
