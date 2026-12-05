"""Paired inference on monthly-origin, overlapping Call-Home matched backtests.
Run: python -m backtesting.statistical_robustness
No reoptimization: inference is conditional on the fixed strategies and observed regimes.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import norm, ttest_1samp

A, R = 'M3plus_matched', 'M3R'
METRICS = ('total_return', 'tracking_error_annual', 'annualized_vol',
           'impact_cost_bps', 'inventory_days')
BLOCKS = ('USD 1e+06', 'USD 1e+09', '10 ADV')


def paired(frame, lookback, block, split='validation', expected_n=72):
    """Fail on missing/duplicate/nonconsecutive origins; never silently drop failures."""
    d = frame.loc[(frame['split']==split) & (frame['block']==block) &
                  (frame['lookback']==lookback)].copy()
    if len(d) != 2*expected_n or set(d.model) != {A,R}:
        raise ValueError('Incomplete cohort or unexpected model')
    if not (d.status.eq('ok').all() and d.matched_risk.eq(True).all() and
            d.days.eq(252).all() and d.evaluation_days.eq(252).all() and
            np.allclose(d.parameter,.01,rtol=0,atol=1e-12)):
        raise ValueError('Expected complete fixed matched experiment')
    for key in ('start','end','estimate_end'):
        d[key] = pd.to_datetime(d[key], errors='raise')
        if d[key].isna().any():
            raise ValueError('Missing date')
    a,r = [d.loc[d.model.eq(m)].set_index('start').sort_index() for m in (A,R)]
    if not a.index.is_unique or not r.index.is_unique or not a.index.equals(r.index):
        raise ValueError('Unpaired or duplicate dates')
    months = a.index.to_period('M').asi8
    if not np.all(np.diff(months)==1):
        raise ValueError('Origins must be consecutive months')
    for k in ('end','estimate_end','y','average_factor','cap','target_equity_weight',
              'initial_wealth','sigma_impact','sigma_absolute','sigma_relative','start_adv'):
        if not (a[k].equals(r[k]) if k in ('end','estimate_end') else
                np.allclose(a[k],r[k],rtol=1e-12,atol=1e-12)):
            raise ValueError('Mismatched paired field: '+k)
    if not ((a.estimate_end<a.index).all() and (a.end>=a.index).all()):
        raise ValueError('Invalid chronology')
    for x in (a,r):
        if not np.isfinite(x[list(METRICS)].to_numpy(float)).all() or (x.total_return<=-1).any():
            raise ValueError('Nonfinite metric or nonpositive wealth')
    return a,r


def block_indices(n, length, reps, seed, method='circular'):
    if not (1<=length<n and reps>=1 and method in ('moving','circular')):
        raise ValueError('Invalid bootstrap settings')
    rng = np.random.default_rng(seed)
    high = n if method=='circular' else n-length+1
    starts = rng.integers(0,high,size=(reps,(n+length-1)//length))
    idx = starts[:,:,None]+np.arange(length)
    if method=='circular':
        idx %= n
    return idx.reshape(reps,-1)[:,:n]


def certainty_equivalent(x, gamma, axis=-1):
    x = np.asarray(x,float)
    if gamma<0 or not np.isfinite(gamma) or not np.isfinite(x).all() or (x<=-1).any():
        raise ValueError('Invalid CRRA input')
    logs = np.log1p(x)
    if gamma==1:
        return np.expm1(logs.mean(axis=axis))
    k = 1-gamma
    return np.expm1((logsumexp(k*logs,axis=axis)-np.log(x.shape[axis]))/k)


def ce_influence(x,gamma):
    """Empirical influence values for CE; centered, in return units."""
    c = certainty_equivalent(x,gamma)
    logs = np.log1p(x)
    if gamma==1:
        return (1+c)*(logs-logs.mean())
    k = 1-gamma
    w = np.exp(k*(logs-np.log1p(c)))
    return (1+c)*(w-w.mean())/k


def hac(estimate, influence, lag, alpha=.05):
    """Bartlett Newey-West variance of a mean, no finite-sample multiplier."""
    x = np.asarray(influence,float)
    n = len(x)
    if not (0<=lag<n and 0<alpha<1) or not np.isfinite(x).all():
        raise ValueError('Invalid HAC input')
    z = x-x.mean()
    v = np.dot(z,z)/n
    for k in range(1,lag+1):
        v += 2*(1-k/(lag+1))*np.dot(z[k:],z[:-k])/n
    se = np.sqrt(max(0.,v)/n)
    q = norm.ppf(1-alpha/2)
    p = 2*norm.sf(abs(estimate/se)) if se>0 else np.nan
    return dict(estimate=estimate,se=se,ci_low=estimate-q*se,ci_high=estimate+q*se,p_value=p)


def holm(p):
    p = np.asarray(p,float)
    out = np.full(p.shape,np.nan)
    idx = np.flatnonzero(np.isfinite(p))
    order = idx[np.argsort(p[idx])]
    out[order] = np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(order)))*p[order]))
    return out


def analyze(a,r,meta,reps=10000,seed=20261205,lengths=(3,6,12,18,24),lags=(0,3,6,11,18,24)):
    """All differences are R minus A; positive cost/TE means an increase."""
    n = len(a)
    x,y = a.total_return.to_numpy(),r.total_return.to_numpy()
    series = [(m,r[m].to_numpy()-a[m].to_numpy(),None) for m in METRICS]
    series += [(f'ce_gamma{g}',ce_influence(y,g)-ce_influence(x,g),g) for g in (1,3,5,10)]
    b_rows,h_rows,diag,nonoverlap = [],[],[],[]
    indices = {(method,l):block_indices(n,l,reps,seed,method)
               for method in ('moving','circular') for l in lengths}
    for name,d,g in series:
        est = float(d.mean() if g is None else certainty_equivalent(y,g)-certainty_equivalent(x,g))
        z = d-d.mean()
        for k in range(min(n,25)):
            den = np.dot(z,z)
            diag.append(dict(**meta,metric=name,lag=k,acf=np.dot(z[k:],z[:n-k])/den if den else np.nan))
        for lag in lags:
            h_rows.append(dict(**meta,metric=name,n=n,lag=lag,**hac(est,d,lag),
                               iid_p_value=float(ttest_1samp(d,0).pvalue) if g is None and np.std(d)>0 else np.nan))
        for (method,l),idx in indices.items():
            bs = d[idx].mean(axis=1) if g is None else certainty_equivalent(y[idx],g)-certainty_equivalent(x[idx],g)
            lo,hi = np.quantile(bs,[.025,.975])
            b_rows.append(dict(**meta,metric=name,n=n,method=method,block_length=l,reps=reps,seed=seed,
                               estimate=est,se=bs.std(ddof=1),ci_low=lo,ci_high=hi,bootstrap_bias=bs.mean()-est))
        for phase in range(min(12,n)):
            keep=[]
            for i in range(phase,n):
                if not keep or a.index[i]>a.end.iloc[keep[-1]]:
                    keep.append(i)
            val=d[keep].mean() if g is None else certainty_equivalent(y[keep],g)-certainty_equivalent(x[keep],g)
            nonoverlap.append(dict(**meta,metric=name,phase=phase,n=len(keep),estimate=val))
    return b_rows,h_rows,diag,nonoverlap


def run(input_dir,ticker='AAPL',split='validation',reps=10000,seed=20261205):
    """Nine cohorts, same resampling indices across cohorts; no pooling of repeats."""
    if reps<2 or split not in ('calibration','validation'):
        raise ValueError('Invalid run settings')
    output=[[],[],[],[]]
    reference=None
    for l in (20,63,252):
        d=pd.read_csv(Path(input_dir)/f'{ticker}_relative_windows_L{l}_fixed_matched.csv')
        for block in BLOCKS:
            a,r=paired(d,l,block,split)
            if reference is None:
                reference=a.index
            if not reference.equals(a.index):
                raise ValueError('Different origin calendars across cohorts')
            result=analyze(a,r,dict(split=split,lookback=l,block=block),reps,seed)
            for dest,rows in zip(output,result):
                dest.extend(rows)
    b,h,d,n=map(pd.DataFrame,output)
    # Exploratory multiplicity control: 18 HAC tests (2 endpoints x 9 cohorts).
    mask=h.lag.eq(11)&h.metric.isin(['total_return','ce_gamma3'])
    h['holm_p_18']=np.nan
    h.loc[mask,'holm_p_18']=holm(h.loc[mask,'p_value'])
    return dict(bootstrap=b,hac=h,acf=d,nonoverlap=n)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path,default=Path(__file__).resolve().parents[1]/'results'/'csv')
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--ticker',default='AAPL')
    p.add_argument('--split',choices=['calibration','validation'],default='validation')
    p.add_argument('--reps',type=int,default=10000)
    p.add_argument('--seed',type=int,default=20261205)
    args=p.parse_args()
    result=run(args.input_dir,args.ticker,args.split,args.reps,args.seed)
    target=args.output_dir or args.input_dir
    target.mkdir(parents=True,exist_ok=True)
    for name,frame in result.items():
        file=target/f'{args.ticker}_robustness_{args.split}_{name}.csv'
        frame.to_csv(file,index=False)
        print(f'{len(frame)} rows: {file}')
    b=result['bootstrap']
    print(b.loc[b.method.eq('circular') & b.block_length.eq(12) & b.lookback.eq(63) &
                b.block.eq('USD 1e+09') & b.metric.isin(['total_return','ce_gamma3'])].to_string(index=False))


if __name__=='__main__':
    main()
