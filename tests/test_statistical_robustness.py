import numpy as np
import pandas as pd
import pytest
from backtesting.statistical_robustness import (A,R,METRICS,paired,block_indices,
    certainty_equivalent,ce_influence,hac,holm,analyze)


def fixture_frame(n=30):
    rng=np.random.default_rng(42)
    rows=[]
    for start in pd.date_range('2019-01-01',periods=n,freq='MS'):
        base=rng.normal(.10,.10)
        for model in (A,R):
            row=dict(start=start,end=start+pd.DateOffset(years=1),estimate_end=start-pd.Timedelta(days=1),
                     split='validation',block='USD 1e+09',lookback=63,model=model,status='ok',
                     matched_risk=True,days=252,evaluation_days=252,parameter=.01,y=.5,
                     average_factor=2/3,cap=.1,target_equity_weight=.6,initial_wealth=1e9,
                     sigma_impact=.02,sigma_absolute=.02,sigma_relative=.015,start_adv=1e7)
            row.update({m:1. for m in METRICS})
            row['total_return']=base+(rng.normal(.01,.015) if model==R else 0)
            rows.append(row)
    return pd.DataFrame(rows)


@pytest.mark.parametrize('method',['moving','circular'])
def test_blocks(method):
    i=block_indices(30,7,100,123,method)
    np.testing.assert_array_equal(i,block_indices(30,7,100,123,method))
    assert i.shape==(100,30) and i.min()>=0 and i.max()<30
    for j in range(30-1):
        if (j+1)%7:
            assert np.all((i[:,j+1]-i[:,j])%30==1)
    if method=='moving':
        assert np.all(i[:,1]-i[:,0]==1)


@pytest.mark.parametrize('g',[1,3,5,10])
def test_ce(g):
    assert certainty_equivalent(np.full(20,.1),g)==pytest.approx(.1)
    x=np.array([-.2,.1,.4])
    expected=np.exp(np.log1p(x).mean())-1 if g==1 else np.mean((1+x)**(1-g))**(1/(1-g))-1
    assert certainty_equivalent(x,g)==pytest.approx(expected)
    eps=1e-6
    k=1-g
    moment=(np.log1p(x) if g==1 else (1+x)**k)
    perturbed=(1-eps)*moment.mean()+eps*moment[0]
    new=np.exp(perturbed)-1 if g==1 else perturbed**(1/k)-1
    assert (new-expected)/eps==pytest.approx(ce_influence(x,g)[0],rel=1e-5)


def test_hac_independent_matrix():
    x=np.arange(20.)
    z=x-x.mean(); lag=5
    w=np.maximum(0,1-np.abs(np.arange(20)[:,None]-np.arange(20))/(lag+1))
    assert hac(x.mean(),x,lag)['se']==pytest.approx(np.sqrt(z@w@z)/20)
    assert hac(x.mean(),x,lag)['se']>hac(x.mean(),x,0)['se']
    assert np.isnan(hac(0,np.zeros(20),5)['p_value'])


def test_holm():
    np.testing.assert_allclose(holm([.03,.01,.04]),[.06,.03,.06])


@pytest.mark.parametrize('problem',['duplicate','missing','failure','unmatched','gap','different_cost'])
def test_pair_rejects(problem):
    d=fixture_frame()
    if problem=='duplicate': d.iloc[0]=d.iloc[2]
    if problem=='missing': d=d.iloc[1:]
    if problem=='failure': d.loc[0,'status']='infeasible'
    if problem=='unmatched': d.loc[0,'matched_risk']=False
    if problem=='gap': d.loc[0:1,'start']=pd.Timestamp('2018-12-01')
    if problem=='different_cost': d.loc[0,'y']=.8
    with pytest.raises(ValueError): paired(d,63,'USD 1e+09',expected_n=30)


def test_paired_analysis():
    a,r=paired(fixture_frame().sample(frac=1,random_state=1),63,'USD 1e+09',expected_n=30)
    b,h,d,n=map(pd.DataFrame,analyze(a,r,{},reps=200,lengths=(3,12),lags=(0,11)))
    assert len(b)==36 and len(h)==18 and len(d)==225 and len(n)==108
    assert np.allclose(b.loc[b.metric.eq('total_return'),'estimate'],(r.total_return-a.total_return).mean())
    assert np.allclose(b.loc[b.metric.eq('ce_gamma3'),'estimate'],certainty_equivalent(r.total_return,3)-certainty_equivalent(a.total_return,3))
    assert (n.n<=3).all()
    b2=analyze(a,a,{},reps=20,lengths=(3,),lags=(0,))[0]
    assert all(abs(row['estimate'])<1e-14 and abs(row['ci_low'])<1e-14 and abs(row['ci_high'])<1e-14 for row in b2)
