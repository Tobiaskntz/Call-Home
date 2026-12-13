"""Layer 2 (Person B): historical backtest of M4 and M5 on A's sale schedules.

Uses A's cleaned dataset (data/processed/{TICKER}_clean.csv), A's window rule
(backtesting.historical_execution.windows), A's block rule (BLOCK_ADV_MULTIPLE x adv_20)
and A's schedules (M2 TWAP, M3 Almgren-Chriss for each KAPPA_T). M1 needs no hedge.

Outputs one summary row per window x horizon x schedule x hedge model x skew scenario,
and optionally one daily CSV per combination in B's exchange format.
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

from config.parameters import BLOCK_ADV_MULTIPLE, BASE_PUT_RATIO, CVAR_LEVELS, HORIZONS, KAPPA_T, TICKER
from execution.almgren_chriss import almgren_chriss
from execution.twap import twap
from options.assumptions import (FALLBACK_REL_SPREAD, FALLBACK_SMILE, FALLBACK_STEP_PCT,
                                 LAYER2_TARGET_DAYS)
from options.hedge_engine import HedgeParams, Smile, simulate
from options.rates import trailing_dividend_yield_series
from options.vol_proxy import implied_vol_proxy

EVALUATION_DAYS = 252
SCHEDULES = [("M2", 0.0)] + [("M3", float(k)) for k in KAPPA_T]


# --------------------------------------------------------------------------- inputs
def load_layer1(csv_dir: Path, ticker: str = TICKER, target_days: int = LAYER2_TARGET_DAYS) -> dict:
    """Smile shape per scenario, spreads and strike step from the latest layer-1 run."""
    def latest(name):
        files = sorted(glob.glob(str(Path(csv_dir) / f"socle1_{name}_{ticker}_*.csv")))
        return pd.read_csv(files[-1]) if files else None

    scen, spreads, steps = latest("skew_scenarios"), latest("spreads"), latest("strike_steps")
    out = {"source": "layer1" if scen is not None else "fallback"}
    if scen is not None:
        d = scen.loc[(scen["days"] - target_days).abs().idxmin(), "days"]
        s = scen[scen["days"] == d]
        out["smiles"] = {r.scenario: (float(r.b), float(r.c)) for r in s.itertuples()}
        out["smile_days"] = int(d)
    else:
        out["smiles"] = dict(FALLBACK_SMILE)
    if spreads is not None:
        d = spreads.loc[(spreads["days"] - target_days).abs().idxmin(), "days"]
        sp = spreads[spreads["days"] == d].set_index("type")["median"]
        out["rel_spread"] = {t: float(sp.get(t, FALLBACK_REL_SPREAD[t])) for t in ("put", "call")}
    else:
        out["rel_spread"] = dict(FALLBACK_REL_SPREAD)
    if steps is not None:
        out["step_pct"] = float(steps.loc[(steps["days"] - target_days).abs().idxmin(), "step_pct_spot"]) / 100
    else:
        out["step_pct"] = FALLBACK_STEP_PCT
    return out


def prepare_market(data: pd.DataFrame) -> pd.DataFrame:
    """Pricing inputs aligned on A's calendar; every value at t uses closes up to t."""
    proxy = implied_vol_proxy(data["stock_close"], data["vix"], data["market_close"], lag=0)
    m = pd.DataFrame(index=data.index)
    m["close"] = data["stock_close"]
    m["atm_vol"] = proxy["iv_proxy"].reindex(data.index)
    m["q"] = trailing_dividend_yield_series(data["stock_dividend"], data["stock_close"])
    m["r_price"] = data["risk_free_cc"]
    m["r_accrual"] = data["risk_free_cc_prev"]
    m["adv_20"] = data["adv_20"]
    return m


def schedule(model: str, quantity: float, days: int, kappa_t: float) -> np.ndarray:
    return twap(quantity, days) if model == "M2" else almgren_chriss(quantity, days, kappa_t)


def daily_name(ticker, hedge, sched, kappa, days, start, scenario) -> str:
    tag = "M2" if sched == "M2" else f"M3k{kappa:g}"
    return f"{ticker}_{hedge}_{tag}_h{days}_{pd.Timestamp(start):%Y-%m-%d}_{scenario}.csv"


# --------------------------------------------------------------------------- backtest
def run(data: pd.DataFrame, layer1: dict, origins=None, *, horizons=HORIZONS, schedules=SCHEDULES,
        models=("M4", "M5"), scenarios=None, put_ratio=BASE_PUT_RATIO,
        daily_dir: Path | None = None, daily_scenarios=("central",), ticker=TICKER) -> pd.DataFrame:
    from backtesting.historical_execution import windows

    market = prepare_market(data)
    if origins is None:
        origins = windows(data, evaluation_days=EVALUATION_DAYS)
    scenarios = scenarios or list(layer1["smiles"])
    if daily_dir is not None:
        Path(daily_dir).mkdir(parents=True, exist_ok=True)

    rows = []
    for j, split in origins:
        path = market.iloc[j - 1:j + EVALUATION_DAYS]
        if len(path) != EVALUATION_DAYS + 1 or path[["close", "atm_vol", "q", "r_price", "r_accrual"]].isna().any().any():
            rows.append(dict(start=market.index[j], split=split, status="insufficient_data"))
            continue
        quantity = BLOCK_ADV_MULTIPLE * float(path["adv_20"].iloc[1])
        arrays = {c: path[c].to_numpy(float) for c in ("close", "atm_vol", "r_price", "r_accrual", "q")}
        for days in horizons:
            for sched, kappa in schedules:
                sales = schedule(sched, quantity, days, kappa)
                for scen in scenarios:
                    b, c = layer1["smiles"][scen]
                    for model in models:
                        p = HedgeParams(model=model, smile=Smile(b, c), put_ratio=put_ratio,
                                        put_rel_spread=layer1["rel_spread"]["put"],
                                        call_rel_spread=layer1["rel_spread"]["call"],
                                        step_pct=layer1["step_pct"])
                        daily, s = simulate(path.index, arrays["close"], sales, arrays["atm_vol"],
                                            arrays["r_price"], arrays["r_accrual"], arrays["q"], p)
                        rows.append(dict(start=market.index[j], split=split, status="ok", block=f"{BLOCK_ADV_MULTIPLE:g} ADV",
                                         model=sched, days=days, parameter=kappa, hedge=model,
                                         scenario=scen, **s))
                        if daily_dir is not None and scen in daily_scenarios:
                            daily.assign(date=daily["date"].dt.strftime("%Y-%m-%d")).to_csv(
                                Path(daily_dir) / daily_name(ticker, model, sched, kappa, days,
                                                             market.index[j], scen), index=False)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- summaries
KEYS = ["split", "model", "days", "parameter", "hedge", "scenario"]


def expected_shortfall(x: np.ndarray, level: float) -> float:
    """Mean of the worst (1 - level) share of costs (upper tail of a cost variable)."""
    x = np.sort(np.asarray(x, float))
    k = max(1, int(np.ceil((1 - level) * len(x))))
    return float(x[-k:].mean())


def aggregate_hedges(results: pd.DataFrame) -> pd.DataFrame:
    ok = results[results["status"] == "ok"]
    g = ok.groupby(KEYS)
    out = g.agg(windows=("hedge_gain_bps", "size"),
                gain_mean_bps=("hedge_gain_bps", "mean"), gain_median_bps=("hedge_gain_bps", "median"),
                gain_std_bps=("hedge_gain_bps", "std"), gain_positive=("hedge_gain_bps", lambda s: (s > 0).mean()),
                put_bought_bps=("put_bought_bps", "mean"), call_sold_bps=("call_sold_bps", "mean"),
                fees_bps=("fees_bps", "mean"), rolls=("rolls", "mean"),
                put_itm=("put_itm_settlements", "mean"), call_itm=("call_itm_settlements", "mean"))
    return out.reset_index()


def combine_with_execution(hedges: pd.DataFrame, execution: pd.DataFrame) -> pd.DataFrame:
    """Hedged IS per window: IS_hedged = IS_A - hedge gain (bps of the initial block).

    `execution` is A's results/csv/{TICKER}_backtest_windows_*.csv. Unhedged rows are
    added with hedge = 'none' so each schedule can be compared with and without overlay.
    """
    a = execution[(execution["status"] == "ok") & execution["model"].isin(["M2", "M3"])].copy()
    a["start"] = pd.to_datetime(a["start"])
    keys = ["start", "split", "block", "model", "days", "parameter"]
    h = hedges[hedges["status"] == "ok"].copy()
    h["start"] = pd.to_datetime(h["start"])
    # same block definition on both sides (A also reports fixed-USD blocks)
    a = a[a["block"].isin(h["block"].unique())][keys + ["shortfall_bps"]]
    m = h.merge(a, on=keys, how="inner", validate="many_to_one")
    m["is_bps"] = m["shortfall_bps"] - m["hedge_gain_bps"]
    # unhedged baseline on exactly the windows / schedules that were hedged
    base = a.merge(h[keys].drop_duplicates(), on=keys, how="inner")
    base = base.assign(hedge="none", is_bps=base["shortfall_bps"], hedge_gain_bps=0.0)
    base = pd.concat([base.assign(scenario=s) for s in h["scenario"].unique()], ignore_index=True)
    return pd.concat([base, m[base.columns]], ignore_index=True)


def is_frontier(combined: pd.DataFrame, lambdas=(0.0, 1e-4, 1e-3)) -> pd.DataFrame:
    """E[IS], sd, ES of IS and the Almgren-Chriss criterion E + lambda Var, per key."""
    rows = []
    for keys, g in combined.groupby(KEYS):
        x = g["is_bps"].to_numpy(float)
        row = dict(zip(KEYS, keys), windows=len(x), is_mean_bps=x.mean(), is_std_bps=x.std(ddof=1),
                   is_median_bps=np.median(x))
        for lvl in CVAR_LEVELS:
            row[f"is_es{round(lvl * 100)}_bps"] = expected_shortfall(x, lvl)
        for lam in lambdas:
            row[f"ac_lambda_{lam:g}"] = x.mean() + lam * x.var(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)
