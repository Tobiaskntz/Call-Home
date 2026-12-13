"""Tests for the layer-2 option overlay (M4, M5). Offline, synthetic data."""
import math

import numpy as np
import pandas as pd
import pytest

from backtesting.hedge_backtest import (aggregate_hedges, combine_with_execution, is_frontier,
                                        load_layer1, run)
from options.black_scholes import bs_price
from options.hedge_engine import HedgeParams, Smile, bs, collar_strikes, nice_step, simulate

FLAT = Smile(0.0, 0.0)


def path(n=60, s0=100.0, drift=0.0, vol=0.3, r=0.0):
    dates = pd.bdate_range("2020-01-01", periods=n + 1)
    close = s0 * np.exp(drift * np.arange(n + 1))
    return dates, close, np.full(n + 1, vol), np.full(n + 1, r), np.full(n + 1, r), np.zeros(n + 1)


def params(model, **kw):
    kw.setdefault("put_rel_spread", 0.0)
    kw.setdefault("call_rel_spread", 0.0)
    kw.setdefault("step_pct", 1e-4)
    return HedgeParams(model=model, smile=kw.pop("smile", FLAT), **kw)


def test_scalar_bs_matches_vectorised():
    for call in (True, False):
        assert bs(100, 90, 0.3, 0.03, 0.01, 0.25, call) == pytest.approx(
            bs_price(100, 90, 0.3, 0.03, 0.25, 0.01, "call" if call else "put"), rel=1e-10)


def test_nice_step():
    assert nice_step(250, 0.02) == 5
    assert nice_step(100, 0.025) == 2.5
    assert nice_step(30, 0.03) == 1


def test_collar_is_zero_cost_before_rounding():
    kp, kc, put, call = collar_strikes(100, 30 / 365, 0.03, 0.0, 0.3, params("M5"))
    assert kp == pytest.approx(85, abs=0.01) and kc > 100
    assert call == pytest.approx(put, rel=0.02)


def test_m5_flat_market_costs_almost_nothing():
    d, c, v, rp, ra, q = path()
    sales = np.full(40, 1000.0)
    _, s = simulate(d, c, sales, v, rp, ra, q, params("M5"))
    assert abs(s["hedge_gain_bps"]) < 5
    assert s["fees_bps"] == 0


def test_m4_flat_market_loses_premium():
    d, c, v, rp, ra, q = path()
    _, s = simulate(d, c, np.full(40, 1000.0), v, rp, ra, q, params("M4"))
    assert s["hedge_gain_bps"] < 0
    assert s["call_sold_bps"] == 0


def test_m4_pays_off_in_crash():
    # -45 % over 60 sessions; monthly 85 % puts only pay the part of each month's fall
    # beyond 15 % (~19 % per month here), so the gain is far below the total loss.
    d, c, v, rp, ra, q = path(drift=-0.01)
    _, s = simulate(d, c, np.r_[np.zeros(59), 1000.0], v, rp, ra, q, params("M4"))
    assert 500 < s["hedge_gain_bps"] < 4500
    assert s["put_itm_settlements"] >= 1


def test_m5_gives_up_upside_in_rally():
    d, c, v, rp, ra, q = path(drift=0.01)
    _, s = simulate(d, c, np.r_[np.zeros(59), 1000.0], v, rp, ra, q, params("M5"))
    assert s["hedge_gain_bps"] < -500
    assert s["call_itm_settlements"] >= 1


def test_positions_follow_schedule_and_roll_monthly():
    d, c, v, rp, ra, q = path(n=80)
    sales = np.full(60, 100.0)
    daily, s = simulate(d, c, sales, v, rp, ra, q, params("M5"))
    assert daily["actions_restantes"].iloc[0] == 6000
    assert daily["actions_restantes"].iloc[60] == pytest.approx(0, abs=1e-9)
    assert (daily["valeur_options"].iloc[61:] == 0).all()
    assert s["rolls"] == 3                      # sessions 0, 21, 42
    assert len(daily) == 81


def test_interest_accrues_on_cash():
    d, c, v, rp, ra, q = path(n=60, r=0.05)
    daily, s = simulate(d, c, np.full(10, 100.0), v, rp, ra, q, params("M4"))
    cash_after = daily["poche_cash"].iloc[10]
    days = (d[-1] - d[10]).days
    assert s["hedge_value_end_usd"] == pytest.approx(cash_after * math.exp(0.05 * days / 365), rel=1e-9)


def test_fees_reduce_gain():
    d, c, v, rp, ra, q = path()
    sales = np.full(40, 1000.0)
    _, s0 = simulate(d, c, sales, v, rp, ra, q, params("M5"))
    _, s1 = simulate(d, c, sales, v, rp, ra, q, params("M5", put_rel_spread=0.1, call_rel_spread=0.1))
    assert s1["fees_bps"] > 0
    assert s1["hedge_gain_bps"] == pytest.approx(s0["hedge_gain_bps"] - s1["fees_bps"], abs=0.5)


def test_skew_lowers_the_cap():
    smile = Smile(-0.4, 0.5)
    _, kc_flat, _, _ = collar_strikes(100, 30 / 365, 0.03, 0.0, 0.3, params("M5"))
    _, kc_skew, _, _ = collar_strikes(100, 30 / 365, 0.03, 0.0, 0.3, params("M5", smile=smile))
    assert kc_skew < kc_flat


# --------------------------------------------------------------------------- backtest
def synthetic_clean(seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-04", "2025-12-31")
    n = len(idx)
    stock = 30 * np.exp(np.cumsum(rng.normal(0.0003, 0.018, n)))
    mkt = 1500 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, n)))
    div = np.zeros(n); div[::63] = 0.1
    r = np.full(n, 0.02)
    return pd.DataFrame({"stock_close": stock, "stock_dividend": div, "vix": 18.0, "market_close": mkt,
                         "risk_free_cc": r, "risk_free_cc_prev": np.r_[np.nan, r[:-1]],
                         "adv_20": 1e6}, index=pd.DatetimeIndex(idx, name="Date"))


def test_backtest_and_combination(tmp_path):
    from backtesting.historical_execution import windows

    data = synthetic_clean()
    origins = windows(data, evaluation_days=252)[:3]
    layer1 = load_layer1(tmp_path)                    # no layer-1 files -> fallback
    assert layer1["source"] == "fallback"
    res = run(data, layer1, origins, horizons=(21, 63), daily_dir=tmp_path / "daily")
    ok = res[res["status"] == "ok"]
    assert len(ok) == 3 * 2 * 3 * 3 * 2              # windows x horizons x schedules x scenarios x models
    assert len(list((tmp_path / "daily").glob("*.csv"))) == 3 * 2 * 3 * 2
    agg = aggregate_hedges(res)
    assert set(agg["hedge"]) == {"M4", "M5"}

    a = ok[["start", "split", "block", "model", "days", "parameter"]].drop_duplicates().assign(
        status="ok", shortfall_bps=10.0)
    other_block = a.assign(block="USD 1e+09", shortfall_bps=999.0)   # must be ignored
    comb = combine_with_execution(res, pd.concat([a, other_block]))
    assert (comb["is_bps"] != 999.0).all()
    m4 = comb[(comb["hedge"] == "M4")]
    assert np.allclose(m4["is_bps"], 10.0 - m4["hedge_gain_bps"])
    assert (comb["hedge"] == "none").any()
    front = is_frontier(comb)
    assert {"is_mean_bps", "is_es95_bps", "ac_lambda_0.001"} <= set(front.columns)


def test_load_layer1_reads_files(tmp_path):
    pd.DataFrame({"days": [30, 91, 30, 91], "scenario": ["central", "central", "fort", "fort"],
                  "b": [-0.3, -0.2, -0.45, -0.3], "c": [0.5, 0.4, 0.75, 0.6]}).to_csv(
        tmp_path / "socle1_skew_scenarios_AAPL_2026-12-14.csv", index=False)
    pd.DataFrame({"days": [30, 30], "type": ["put", "call"], "median": [0.04, 0.06]}).to_csv(
        tmp_path / "socle1_spreads_AAPL_2026-12-14.csv", index=False)
    pd.DataFrame({"days": [30], "step_pct_spot": [2.0]}).to_csv(
        tmp_path / "socle1_strike_steps_AAPL_2026-12-14.csv", index=False)
    l1 = load_layer1(tmp_path, "AAPL")
    assert l1["smiles"]["central"] == (-0.3, 0.5)
    assert l1["rel_spread"] == {"put": 0.04, "call": 0.06}
    assert l1["step_pct"] == pytest.approx(0.02)


def test_fair_pricing_gives_zero_mean_gain():
    """Priced vol = realised vol, r = q = 0, no costs: E[gain] = 0 (within 3 standard errors)."""
    rng = np.random.default_rng(7)
    n, sig = 252, 0.3
    dates = pd.bdate_range("2020-01-01", periods=n + 1)
    dt = np.r_[0, np.diff(dates.values).astype("timedelta64[D]").astype(float)] / 365
    p = params("M4")
    gains = []
    for _ in range(600):
        z = rng.standard_normal(n + 1); z[0] = 0
        S = 100 * np.exp(np.cumsum(-0.5 * sig**2 * dt + sig * np.sqrt(dt) * z))
        _, s = simulate(dates, S, np.r_[np.zeros(n - 1), 1000.0], np.full(n + 1, sig),
                        np.zeros(n + 1), np.zeros(n + 1), np.zeros(n + 1), p)
        gains.append(s["hedge_gain_bps"])
    g = np.array(gains)
    assert abs(g.mean()) < 3 * g.std() / np.sqrt(len(g))
