"""Tests for layer 3 (Person B): M6 rule, ratchet, selection and binomial check."""
import numpy as np
import pandas as pd
import pytest

from backtesting.hedge_layer3 import (binomial_check, rule_from_label, select_m5star, select_m6,
                                      variants_m5star)
from options.binomial import crr_price
from options.black_scholes import bs_price
from options.dynamic_collar import ILLUSTRATIVE, DynamicRule, rule_grid
from options.hedge_engine import HedgeParams, RollState, Smile, simulate


def state(rem=0.8, vol=0.2, dd=0.0):
    return RollState(spot=100, atm_vol=vol, remaining_share=rem, drawdown=dd, session=0)


def test_illustrative_rule_matches_plan_table():
    r = DynamicRule(vol_threshold=0.3)
    assert r(state(0.8, 0.2)) == pytest.approx(0.85) and r(state(0.8, 0.4)) == pytest.approx(0.95)
    assert r(state(0.4, 0.2)) == pytest.approx(0.80) and r(state(0.4, 0.4)) == pytest.approx(0.90)
    assert r(state(0.1, 0.2)) == pytest.approx(0.75) and r(state(0.1, 0.4)) == pytest.approx(0.85)


def test_drawdown_addon_and_bounds():
    r = DynamicRule(base=0.95, vol_addon=0.1, rem_step=0, dd_addon=0.05, vol_threshold=0.3)
    assert r(state(0.8, 0.4, -0.2)) == 1.0                  # capped
    assert DynamicRule(base=0.70, rem_step=0.05, vol_addon=0)(state(0.1)) == 0.70


def test_rule_label_round_trip():
    for rule in rule_grid(0.27):
        assert rule_from_label("M6_" + rule.label(), 0.27) == rule
    assert len(rule_grid(0.27)) == 36
    assert "M5*_0.85" in variants_m5star() and "M5*_0.775" in variants_m5star()


def falling_path(n=80, drop=-0.15, every=21):
    """Stock falls 15 % each month: plain monthly puts at 85 % expire at the money."""
    dates = pd.bdate_range("2020-01-01", periods=n + 1)
    close = np.array([100 * (1 + drop) ** (i // every) for i in range(n + 1)], float)
    z = np.zeros(n + 1)
    return dates, close, np.full(n + 1, 0.3), z, z, z


def test_ratchet_protects_against_staircase_decline():
    d, c, v, rp, ra, q = falling_path()
    sales = np.r_[np.zeros(79), 1000.0]
    common = dict(smile=Smile(0, 0), put_ratio=0.85, put_rel_spread=0, call_rel_spread=0, step_pct=1e-4)
    _, plain = simulate(d, c, sales, v, rp, ra, q, HedgeParams(model="M5", **common))
    _, ratch = simulate(d, c, sales, v, rp, ra, q, HedgeParams(model="M5", ratchet=True, **common))
    assert plain["put_itm_settlements"] == 0              # each put expires exactly at its strike
    assert ratch["put_itm_settlements"] >= 2
    assert ratch["hedge_gain_bps"] > plain["hedge_gain_bps"] + 1000
    assert ratch["ratchet_binding"] >= 2
    assert ratch["unfinanced_rolls"] >= 1                 # old strike above spot: cannot be zero cost
    assert ratch["unfinanced_cost_bps"] > 0


def test_dynamic_rule_used_at_rolls():
    d, c, v, rp, ra, q = falling_path(drop=0.0)
    sales = np.full(80, 10.0)
    rule = DynamicRule(base=0.90, vol_addon=0, rem_step=0.05, vol_threshold=1.0)
    _, s = simulate(d, c, sales, v, rp, ra, q,
                    HedgeParams(model="M5", smile=Smile(0, 0), rule=rule, step_pct=1e-4,
                                put_rel_spread=0, call_rel_spread=0))
    # rolls at 100 %, 74 %, 48 % (and 21 % at session 63) of the block remaining
    assert s["first_put_strike_pct"] == pytest.approx(0.90, abs=1e-3)
    assert s["mean_put_ratio"] == pytest.approx((0.90 + 0.90 + 0.85 + 0.80) / 4, abs=1e-3)


def test_selection_functions():
    rows = []
    for split in ("calibration", "validation"):
        for days in (21, 63):
            for hedge, crit in (("none", 50), ("M5*_0.75", 40), ("M5*_0.85", 30),
                                ("M6_b0.80_v0.00_r0.00_d0.00", 20), ("M6_b0.85_v0.05_r0.00_d0.00", 25),
                                ("M6_illustrative", 0)):
                rows.append({"split": split, "model": "M2", "parameter": 0.0, "days": days, "hedge": hedge,
                             "is_mean_bps": crit, "is_std_bps": 100.0, "is_es95_bps": crit + 100,
                             **{f"ac_lambda_{l:g}": crit for l in (0.0, 1e-4, 1e-3)}})
    front = pd.DataFrame(rows)
    m5 = select_m5star(front)
    assert (m5["put_ratio"] == 0.85).all()
    m6 = select_m6(front)
    assert (m6["hedge"] == "M6_b0.80_v0.00_r0.00_d0.00").all()     # illustrative excluded


def test_binomial_tree():
    assert crr_price(100, 90, 0.25, 0.03, 0.01, 0.3, False, american=False, steps=800) == pytest.approx(
        bs_price(100, 90, 0.25, 0.03, 0.3, 0.01, "put"), rel=2e-3)
    am = crr_price(100, 120, 0.5, 0.05, 0.0, 0.3, False)
    eu = crr_price(100, 120, 0.5, 0.05, 0.0, 0.3, False, american=False)
    assert am > eu                                          # deep ITM put: early exercise valuable
    assert crr_price(100, 110, 0.5, 0.05, 0.0, 0.3, True) == pytest.approx(
        crr_price(100, 110, 0.5, 0.05, 0.0, 0.3, True, american=False))   # no dividend: never early


def test_binomial_check_runs():
    import sys
    sys.path.insert(0, "tests")
    from test_hedging import synthetic_clean
    from backtesting.hedge_backtest import load_layer1
    from pathlib import Path

    out = binomial_check(synthetic_clean(), load_layer1(Path("/nonexistent")), n=10, steps=100)
    assert len(out) == 10
    assert (out["put_early_ex_pct"] >= -1e-9).all()
