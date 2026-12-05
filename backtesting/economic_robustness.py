"""One-factor economic stresses on the matched M3+/M3-R comparison.
All monetary fees are on stock sales only; no ETF fees or taxes.
Run: python -m backtesting.economic_robustness
"""
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import argparse
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Scenario:
    name: str = 'base'
    y: float = .5
    realized_y: float = .5
    fees_bps: float = 0.
    cap: float = .10
    equity_weight: float = .60

    def __post_init__(self):
        if (not self.name or not np.isfinite([self.y, self.realized_y, self.fees_bps,
                self.cap, self.equity_weight]).all() or min(self.y, self.realized_y, self.fees_bps)<0
                or not 0<self.cap<=1 or not 0<=self.equity_weight<=1):
            raise ValueError('Invalid economic scenario')


def scenarios():
    b = Scenario()
    return [b]+[replace(b,name=f'y{y:g}',y=y,realized_y=y) for y in (.25,1.,2.)]+[
        replace(b,name=f'fees{f:g}',fees_bps=f) for f in (1.,5.,10.)]+[
        replace(b,name=f'cap{c:g}',cap=c) for c in (.05,.20)]+[
        replace(b,name=f'equity{w:g}',equity_weight=w) for w in (.40,.80)]+[
        replace(b,name=f'surprise{y:g}',realized_y=y) for y in (1.,2.)]+[
        replace(b,name='joint_stress',y=1.,realized_y=2.,fees_bps=10.,cap=.05)]


KEYS = ['split','block','model','start']
METRICS = ['total_return','tracking_error_annual','annualized_vol','impact_cost_bps',
           'other_cost_bps','inventory_days','max_drawdown']
A,R = 'M3plus_matched','M3R'


def summarize(rows, gamma=3.):
    from backtesting.historical_execution import certainty_equivalent, tail_loss
    if rows.duplicated(['scenario']+KEYS).any():
        raise ValueError('Duplicate scenario window')
    if set(rows.model)!={A,R} or set(rows.status)-{'ok','infeasible'}:
        raise ValueError('Unexpected model or status')
    # Compare only fully paired cohorts, never silently delete infeasible outcomes.
    base = rows.loc[rows.scenario.eq('base')]
    if base.empty:
        raise ValueError('Baseline required')
    expected = set(base[KEYS].itertuples(index=False,name=None))
    for _,g in rows.groupby('scenario'):
        if set(g[KEYS].itertuples(index=False,name=None))!=expected:
            raise ValueError('Scenario calendars differ')
    output=[]
    for (scenario,split,block),g in rows.groupby(['scenario','split','block'],sort=False):
        a,r = [g.loc[g.model.eq(m)].set_index('start').sort_index() for m in (A,R)]
        if not len(a) or not a.index.equals(r.index):
            raise ValueError('Unpaired models')
        both = a.status.eq('ok') & r.status.eq('ok')
        if not a.status.equals(r.status):
            raise ValueError('Different feasibility for identical constraints')
        out = dict(scenario=scenario,split=split,block=block,windows=len(a),
                   paired_completed=int(both.sum()),complete=bool(both.all()))
        for k in ('y','realized_y','fees_bps','cap','equity_weight','lookback','days','parameter'):
            if g[k].nunique()!=1:
                raise ValueError('Mixed assumptions: '+k)
            out[k]=g[k].iloc[0]
        for label,x in [('abs',a),('rel',r)]:
            out[label+'_infeasible']=int(x.status.eq('infeasible').sum())
            ok=x.loc[both]
            out[label+'_breaches']=int(ok.above_limit.eq(True).sum()) if len(ok) else 0
            out[label+'_extrapolated']=int(ok.extrapolated.eq(True).sum()) if len(ok) else 0
            if both.all():
                if not np.isfinite(ok[METRICS].to_numpy(float)).all():
                    raise ValueError('Nonfinite completed metrics')
                for m in METRICS:
                    out[label+'_'+m]=float(ok[m].mean())
                out[label+'_ce']=certainty_equivalent(ok.total_return,gamma)
                out[label+'_terminal_es95']=tail_loss(ok.total_return,.95)[1]
        if both.all():
            for m in (*METRICS,'ce','terminal_es95'):
                out['delta_'+m]=out['rel_'+m]-out['abs_'+m]
            out['win_rate']=float((r.total_return>a.total_return).mean())
        output.append(out)
    result=pd.DataFrame(output)
    for m in ('delta_ce','delta_total_return'):
        if m not in result:
            result[m]=np.nan
    b=result.loc[result.scenario.eq('base'),['split','block','delta_ce','delta_total_return']].rename(
        columns={'delta_ce':'base_delta_ce','delta_total_return':'base_delta_return'})
    result=result.merge(b,on=['split','block'],validate='many_to_one')
    result['change_delta_ce']=result.delta_ce-result.base_delta_ce
    result['change_delta_return']=result.delta_total_return-result.base_delta_return
    return result


def run(data, origins=None, *, lookback=63, cases=None, progress=False, engine=None):
    """Fixed T=252, rho=.01, matched risks. Engine injection for unit testing."""
    if engine is None:
        from execution.relative_execution import run as engine
    if origins is None:
        from backtesting.historical_execution import windows
        origins=windows(data,evaluation_days=252)
    cases=scenarios() if cases is None else list(cases)
    if not cases or len({s.name for s in cases})!=len(cases) or 'base' not in {s.name for s in cases}:
        raise ValueError('Unique cases including base required')
    results=[]
    for i,s in enumerate(cases):
        frame=engine(data,origins,lookback=lookback,horizons=(252,),rhos=(.01,),
            evaluation_days=252,matched=True,y=s.y,realized_y=s.realized_y,
            fees_bps=s.fees_bps,cap=s.cap,equity_weight=s.equity_weight)
        frame=frame.assign(scenario=s.name,equity_weight=s.equity_weight,
                           realized_y=s.realized_y,fees_bps=s.fees_bps)
        frame['other_cost_bps'] = frame['other_cost_total']/frame.initial_wealth*1e4 if 'other_cost_total' in frame else np.nan
        results.append(frame)
        if progress:
            print(f'Completed {i+1}/{len(cases)} cases: {s.name}',flush=True)
    detail=pd.concat(results,ignore_index=True)
    return detail,summarize(detail)


def main():
    from config.parameters import TICKER
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lookback',type=int,default=63)
    p.add_argument('--split',choices=['both','calibration','validation'],default='both')
    p.add_argument('--output-dir',type=Path)
    args=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    data=pd.read_csv(root/'data'/'processed'/f'{TICKER}_clean.csv',parse_dates=['Date']).set_index('Date').sort_index()
    from backtesting.historical_execution import windows
    origins=[(j,s) for j,s in windows(data) if args.split=='both' or s==args.split]
    detail,summary=run(data,origins,lookback=args.lookback,progress=True)
    target=args.output_dir or root/'results'/'csv'
    target.mkdir(parents=True,exist_ok=True)
    for name,frame in [('windows',detail),('summary',summary)]:
        path=target/f'{TICKER}_economic_{name}_L{args.lookback}_{args.split}.csv'
        frame.to_csv(path,index=False)
        print(f'{len(frame)} rows: {path}')


if __name__=='__main__':
    main()
