"""Layer 3 (Person B): M5* (optimised constant put strike), M6 (dynamic collar),
ratchet variant and binomial check of the Black-Scholes approximation.

Selection rule (project plan): minimise the Almgren-Chriss criterion E[IS] + lambda Var[IS]
of the hedged IS (A's IS - B's hedge gain, bps of the block) on calibration windows
(2012-2017 starts), then report the chosen variants out of sample on validation windows
(2019-2024 starts). Calibration and validation outcome periods do not overlap (A's windows).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from config.parameters import BLOCK_ADV_MULTIPLE, CALIBRATION_YEARS, HORIZONS, PUT_RATIO_GRID
from backtesting.hedge_backtest import (EVALUATION_DAYS, SCHEDULES, combine_with_execution,
                                        is_frontier, prepare_market, schedule)
from options.binomial import crr_price
from options.dynamic_collar import ILLUSTRATIVE, DynamicRule, rule_grid
from options.hedge_engine import HedgeParams, Smile, bs, collar_strikes, simulate

LAMBDAS = (0.0, 1e-4, 1e-3)
Variant = Callable[[Smile, dict], HedgeParams]


def _common(layer1: dict) -> dict:
    return dict(put_rel_spread=layer1["rel_spread"]["put"], call_rel_spread=layer1["rel_spread"]["call"],
                step_pct=layer1["step_pct"])


def m5_variant(ratio: float, ratchet: bool = False) -> Variant:
    return lambda smile, l1: HedgeParams(model="M5", smile=smile, put_ratio=ratio, ratchet=ratchet, **_common(l1))


def m6_variant(rule: DynamicRule, ratchet: bool = False) -> Variant:
    return lambda smile, l1: HedgeParams(model="M5", smile=smile, rule=rule, ratchet=ratchet, **_common(l1))


def run_variants(data: pd.DataFrame, layer1: dict, origins, variants: dict[str, Variant], *,
                 scenario: str = "central", horizons=HORIZONS, schedules=SCHEDULES,
                 market: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per window x horizon x schedule x variant (hedge column = variant label)."""
    market = prepare_market(data) if market is None else market
    b, c = layer1["smiles"][scenario]
    smile = Smile(b, c)
    params = {label: make(smile, layer1) for label, make in variants.items()}
    rows = []
    for j, split in origins:
        path = market.iloc[j - 1:j + EVALUATION_DAYS]
        if len(path) != EVALUATION_DAYS + 1 or path[["close", "atm_vol", "q", "r_price", "r_accrual"]].isna().any().any():
            continue
        quantity = BLOCK_ADV_MULTIPLE * float(path["adv_20"].iloc[1])
        arr = {k: path[k].to_numpy(float) for k in ("close", "atm_vol", "r_price", "r_accrual", "q")}
        for days in horizons:
            for sched, kappa in schedules:
                sales = schedule(sched, quantity, days, kappa)
                for label, p in params.items():
                    _, s = simulate(path.index, arr["close"], sales, arr["atm_vol"], arr["r_price"],
                                    arr["r_accrual"], arr["q"], p)
                    rows.append(dict(start=market.index[j], split=split, status="ok",
                                     block=f"{BLOCK_ADV_MULTIPLE:g} ADV", model=sched, days=days,
                                     parameter=kappa, hedge=label, scenario=scenario, **s))
    return pd.DataFrame(rows)


def calibration_vol_threshold(data: pd.DataFrame, years=CALIBRATION_YEARS) -> float:
    """Median of the implied-vol proxy over calibration years (fixed before validation)."""
    m = prepare_market(data)
    sel = m.loc[str(years[0]):str(years[1]), "atm_vol"].dropna()
    return float(sel.median())


# --------------------------------------------------------------------------- selection
def frontier_for(hedges: pd.DataFrame, execution: pd.DataFrame) -> pd.DataFrame:
    return is_frontier(combine_with_execution(hedges, execution), lambdas=LAMBDAS)


def select_m5star(front: pd.DataFrame) -> pd.DataFrame:
    """Best constant put ratio per schedule, horizon and lambda on calibration."""
    cal = front[(front["split"] == "calibration") & front["hedge"].str.startswith("M5*")]
    rows = []
    for lam in LAMBDAS:
        col = f"ac_lambda_{lam:g}"
        best = cal.loc[cal.groupby(["model", "parameter", "days"])[col].idxmin()]
        for _, r in best.iterrows():
            rows.append(dict(model=r["model"], parameter=r["parameter"], days=r["days"], lam=lam,
                             hedge=r["hedge"], put_ratio=float(r["hedge"].split("_")[1]),
                             criterion_cal=r[col]))
    return pd.DataFrame(rows)


def select_m6(front: pd.DataFrame) -> pd.DataFrame:
    """One rule per lambda for all schedules and horizons: minimise the average improvement
    of the criterion over the unhedged schedule, scaled by the unhedged IS dispersion."""
    cal = front[front["split"] == "calibration"]
    none = cal[cal["hedge"] == "none"].set_index(["model", "parameter", "days"])
    rows = []
    for lam in LAMBDAS:
        col = f"ac_lambda_{lam:g}"
        scores = {}
        grid = cal[cal["hedge"].str.startswith("M6_") & (cal["hedge"] != "M6_illustrative")]
        for rule, g in grid.groupby("hedge"):
            g = g.set_index(["model", "parameter", "days"])
            rel = (g[col] - none.loc[g.index, col]) / none.loc[g.index, "is_std_bps"]
            scores[rule] = rel.mean()
        best = min(scores, key=scores.get)
        rows.append(dict(lam=lam, hedge=best, score=scores[best], n_rules=len(scores)))
    return pd.DataFrame(rows)


def out_of_sample(front: pd.DataFrame, chosen_m5star: pd.DataFrame, chosen_m6: pd.DataFrame) -> pd.DataFrame:
    """Validation results of the chosen variants vs unhedged and the layer-2 M5 (85 %)."""
    val = front[front["split"] == "validation"].set_index(["model", "parameter", "days", "hedge"])
    rows = []
    for lam in LAMBDAS:
        col = f"ac_lambda_{lam:g}"
        m6 = chosen_m6.loc[chosen_m6["lam"] == lam, "hedge"].iloc[0]
        for _, r in chosen_m5star[chosen_m5star["lam"] == lam].iterrows():
            key = (r["model"], r["parameter"], r["days"])
            for name, hedge in (("none", "none"), ("M5 85%", "M5*_0.85"), ("M5*", r["hedge"]), ("M6", m6)):
                if key + (hedge,) not in val.index:
                    continue
                v = val.loc[key + (hedge,)]
                rows.append(dict(lam=lam, model=key[0], parameter=key[1], days=key[2], variant=name,
                                 hedge=hedge, is_mean_bps=v["is_mean_bps"], is_std_bps=v["is_std_bps"],
                                 is_es95_bps=v["is_es95_bps"], criterion_val=v[col]))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- binomial check
def binomial_check(data: pd.DataFrame, layer1: dict, n: int = 300, seed: int = 0,
                   put_ratio: float = 0.85, steps: int = 400) -> pd.DataFrame:
    """European BS vs American CRR on random roll situations (1-month zero-cost collar)."""
    m = prepare_market(data).dropna(subset=["close", "atm_vol", "q", "r_price"])
    m = m.loc["2012":"2024"]
    rng = np.random.default_rng(seed)
    b, c = layer1["smiles"]["central"]
    p = HedgeParams(model="M5", smile=Smile(b, c), put_ratio=put_ratio, step_pct=layer1["step_pct"])
    rows = []
    for idx in rng.choice(len(m), size=min(n, len(m)), replace=False):
        d = m.iloc[idx]
        S, vol, r, q, T = d["close"], d["atm_vol"], d["r_price"], d["q"], 29 / 365
        kp, kc, put, call = collar_strikes(S, T, r, q, vol, p)
        F = S * np.exp((r - q) * T)
        vp, vc = p.smile.vol(kp, F, vol), p.smile.vol(kc, F, vol)
        put_am = crr_price(S, kp, T, r, q, vp, call=False, steps=steps)
        call_am = crr_price(S, kc, T, r, q, vc, call=True, steps=steps)
        put_eu = crr_price(S, kp, T, r, q, vp, call=False, american=False, steps=steps)
        call_eu = crr_price(S, kc, T, r, q, vc, call=True, american=False, steps=steps)
        rows.append(dict(date=m.index[idx], spot=S, vol=vol, r=r, q=q, put_strike=kp, call_strike=kc,
                         put_bs=put, put_tree_eu=put_eu, put_tree_am=put_am,
                         call_bs=call, call_tree_eu=call_eu, call_tree_am=call_am,
                         # early-exercise premium (same tree, so no discretisation error)
                         put_early_ex_pct=(put_am / put_eu - 1) * 100 if put_eu > 0 else np.nan,
                         call_early_ex_pct=(call_am / call_eu - 1) * 100 if call_eu > 0 else np.nan,
                         # tree discretisation error vs Black-Scholes
                         put_tree_error_pct=(put_eu / put - 1) * 100 if put > 0 else np.nan,
                         net_early_ex_bps_spot=((call_am - put_am) - (call_eu - put_eu)) / S * 1e4))
    return pd.DataFrame(rows)


def variants_m5star(grid=PUT_RATIO_GRID) -> dict[str, Variant]:
    return {f"M5*_{r:.3f}".rstrip("0").rstrip("."): m5_variant(r) for r in grid}


def variants_m6(threshold: float) -> dict[str, Variant]:
    return {f"M6_{rule.label()}": m6_variant(rule) for rule in rule_grid(threshold)}


def rule_from_label(label: str, threshold: float) -> DynamicRule:
    parts = dict((p[0], float(p[1:])) for p in label.replace("M6_", "").split("_"))
    return DynamicRule(base=parts["b"], vol_addon=parts["v"], rem_step=parts["r"],
                       dd_addon=parts["d"], vol_threshold=threshold)


def illustrative_variants(threshold: float) -> dict[str, Variant]:
    rule = DynamicRule(**{**ILLUSTRATIVE.as_dict(), "vol_threshold": threshold})
    return {"M6_illustrative": m6_variant(rule)}
