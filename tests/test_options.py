"""Tests for the option tools (Person B, layer 1). Offline: synthetic data only."""
import numpy as np
import pandas as pd
import pytest

from options.black_scholes import bs_greeks, bs_price, forward, implied_vol
from options.collar import (close_out_cashflow, collar_payoff, market_collar, prorata_close,
                            round_to_listed, transaction_cost, zero_cost_call_strike, zero_cost_collar)
from options.option_chain import (add_implied_vols, clean_chain, fit_smiles, otm_quotes,
                                  select_expiries, skew_scenarios, smile_vol, spread_stats, strike_steps)
from options.rates import irx_to_continuous, trailing_dividend_yield
from options.vol_proxy import implied_vol_proxy, realized_vol

S, R, Q = 100.0, 0.04, 0.01
ATM, B, C = 0.30, -0.40, 0.50
ASOF = "2026-11-30"


def synthetic_chain(spread=0.06):
    rows = []
    for days in (30, 91, 182, 365):
        T = days / 365
        F = float(forward(S, T, R, Q))
        for K in np.arange(60, 142.5, 2.5):
            vol = smile_vol(K, F, ATM, B, C)
            for typ in ("call", "put"):
                mid = bs_price(S, K, T, R, vol, Q, typ)
                rows.append({"asof": ASOF, "expiry": str((pd.Timestamp(ASOF) + pd.Timedelta(days=days)).date()),
                             "days": days, "T": T, "type": typ, "strike": K,
                             "bid": mid * (1 - spread / 2), "ask": mid * (1 + spread / 2), "last": mid,
                             "volume": 10.0, "open_interest": 100.0, "yahoo_iv": vol, "spot": S})
    return pd.DataFrame(rows)


def synthetic_histories(seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-01", ASOF)
    n = len(idx)
    mkt = 1000 * np.exp(np.cumsum(rng.normal(0, 0.15 / np.sqrt(252), n)))
    stock = 50 * np.exp(np.cumsum(rng.normal(0, 0.30 / np.sqrt(252), n)))
    div = pd.Series(0.0, index=idx)
    div[idx[::63]] = 0.25
    return {"close": pd.Series(stock, idx), "dividends": div, "vix": pd.Series(18.0, idx),
            "market": pd.Series(mkt, idx), "irx": pd.Series(4.0, idx)}


# ------------------------------------------------------------------ pricing
def test_put_call_parity():
    for K in (80, 100, 120):
        c = bs_price(S, K, 0.5, R, 0.25, Q, "call")
        p = bs_price(S, K, 0.5, R, 0.25, Q, "put")
        assert c - p == pytest.approx(S * np.exp(-Q * 0.5) - K * np.exp(-R * 0.5), abs=1e-10)


def test_implied_vol_round_trip():
    for typ in ("call", "put"):
        price = bs_price(S, 90, 0.25, R, 0.37, Q, typ)
        assert implied_vol(price, S, 90, 0.25, R, Q, typ) == pytest.approx(0.37, abs=1e-6)


def test_implied_vol_outside_bounds_is_nan():
    assert np.isnan(implied_vol(0.0, S, 100, 0.25, R, Q, "call"))
    assert np.isnan(implied_vol(S * 2, S, 100, 0.25, R, Q, "call"))


def test_expiry_gives_intrinsic():
    assert bs_price(S, 90, 0.0, R, 0.3, Q, "call") == pytest.approx(10.0)
    assert bs_price(S, 90, 0.0, R, 0.3, Q, "put") == pytest.approx(0.0)


def test_delta_matches_finite_difference():
    h = 1e-3
    fd = (bs_price(S + h, 95, 0.3, R, 0.3, Q, "put") - bs_price(S - h, 95, 0.3, R, 0.3, Q, "put")) / (2 * h)
    assert bs_greeks(S, 95, 0.3, R, 0.3, Q, "put")["delta"] == pytest.approx(fd, abs=1e-6)


def test_irx_conversion():
    # 5 % discount yield over 91 days -> slightly above 5 % continuous
    r = irx_to_continuous(5.0)
    assert 0.0505 < r < 0.052
    assert irx_to_continuous(0.0) == pytest.approx(0.0)


def test_dividend_yield_no_lookahead():
    h = synthetic_histories()
    asof = pd.Timestamp("2015-06-30")
    q = trailing_dividend_yield(h["dividends"], h["close"], asof)
    future_div = h["dividends"].copy()
    future_div[future_div.index > asof] *= 100
    assert trailing_dividend_yield(future_div, h["close"], asof) == pytest.approx(q)


# ------------------------------------------------------------------ chain and skew
def test_select_expiries():
    exps = ["2026-12-05", "2026-12-31", "2027-02-26", "2027-05-28", "2027-12-17"]
    assert select_expiries(exps, ASOF) == ["2026-12-31", "2027-02-26", "2027-05-28", "2027-12-17"]


def test_smile_fit_recovers_parameters():
    chain = add_implied_vols(clean_chain(synthetic_chain()), R, Q)
    fits = fit_smiles(otm_quotes(chain))
    assert len(fits) == 4
    assert np.allclose(fits["atm"], ATM, atol=1e-3)
    assert np.allclose(fits["b"], B, atol=5e-3)
    assert np.allclose(fits["c"], C, atol=2e-2)


def test_skew_scenarios_are_ordered():
    chain = add_implied_vols(clean_chain(synthetic_chain()), R, Q)
    scen = skew_scenarios(fit_smiles(otm_quotes(chain)), 0.85)
    one = scen[scen["days"] == 91].set_index("scenario")["put_call_spread_pts"]
    assert one["faible"] < one["central"] < one["fort"]
    assert one["central"] > 0


def test_spreads_and_steps():
    raw = synthetic_chain(spread=0.06)
    assert np.allclose(spread_stats(clean_chain(raw))["median"], 0.06)
    assert np.allclose(strike_steps(raw)["step"], 2.5)


# ------------------------------------------------------------------ collar
def flat(v):
    return lambda k: v


def test_zero_cost_strike_finances_put():
    kp, T = 85.0, 0.25
    kc = zero_cost_call_strike(S, T, R, Q, kp, flat(0.3))
    assert kc > S
    assert bs_price(S, kc, T, R, 0.3, Q, "call") == pytest.approx(bs_price(S, kp, T, R, 0.3, Q, "put"), abs=1e-6)


def test_skew_lowers_the_cap():
    T, kp = 0.25, 85.0
    F = float(forward(S, T, R, Q))
    kc_flat = zero_cost_call_strike(S, T, R, Q, kp, flat(ATM))
    kc_skew = zero_cost_call_strike(S, T, R, Q, kp, lambda k: smile_vol(k, F, ATM, B, C))
    assert kc_skew < kc_flat


def test_costs_lower_the_cap():
    kc0 = zero_cost_call_strike(S, 0.25, R, Q, 85, flat(0.3))
    kc1 = zero_cost_call_strike(S, 0.25, R, Q, 85, flat(0.3), 0.1, 0.1)
    assert kc1 < kc0


def test_rounding():
    listed = np.arange(80, 131, 5.0)
    assert round_to_listed(112.4, listed) == 110
    assert round_to_listed(112.4, listed, "up") == 115
    assert round_to_listed(112.6, listed, "down") == 110


def test_collar_residual_goes_to_cash():
    listed = np.arange(60, 141, 5.0)
    q = zero_cost_collar(S, 0.25, R, Q, 0.85, flat(0.3), shares=1000, listed_puts=listed, listed_calls=listed)
    assert q.put_strike == 85
    assert q.call_strike in listed
    assert q.net_premium == pytest.approx(q.call_premium - q.put_premium)
    assert q.total_net_premium == pytest.approx(q.net_premium * 1000)
    assert q.n_contracts == pytest.approx(10)


def test_transaction_cost_and_prorata():
    assert transaction_cost(2.0, 0.10, 3) == pytest.approx(0.5 * 0.1 * 2 * 300)
    assert prorata_close(10, 1000, 250) == pytest.approx(2.5)
    assert prorata_close(10, 1000, 2000) == pytest.approx(10)
    cf = close_out_cashflow(2.0, put_value=1.5, call_value=0.5, put_rel_spread=0.1, call_rel_spread=0.1)
    assert cf["gross_value"] == pytest.approx(200 * 1.0)
    assert cf["net_cash"] == pytest.approx(cf["gross_value"] - cf["fees"])


def test_collar_payoff_bounds():
    ST = np.linspace(20, 200, 50)
    v = collar_payoff(ST, 85, 115)
    assert v.min() == pytest.approx(85) and v.max() == pytest.approx(115)


def test_market_collar():
    chain = clean_chain(synthetic_chain())
    exp = chain["expiry"].iloc[0]
    m = market_collar(chain, exp, 0.85)
    assert m["put_strike"] == 85 and m["call_strike"] > S


# ------------------------------------------------------------------ vol proxy
def test_proxy_no_lookahead_and_level():
    h = synthetic_histories()
    full = implied_vol_proxy(h["close"], h["vix"], h["market"])
    cut = pd.Timestamp("2018-01-02")
    shocked = h["close"].copy()
    shocked[shocked.index > cut] *= np.linspace(1, 3, (shocked.index > cut).sum())
    partial = implied_vol_proxy(shocked, h["vix"], h["market"])
    assert full.loc[:cut, "iv_proxy"].equals(partial.loc[:cut, "iv_proxy"])
    # stock vol 30 %, market 15 %, VIX 18 -> proxy ≈ 0.30 * 0.18 / 0.15 = 0.36
    assert full["iv_proxy"].median() == pytest.approx(0.36, rel=0.1)


def test_realized_vol_level():
    h = synthetic_histories()
    assert realized_vol(h["close"]).median() == pytest.approx(0.30, rel=0.1)


# ------------------------------------------------------------------ end to end
def test_run_analysis_end_to_end(tmp_path):
    from scripts.socle1_options import run_analysis

    out = run_analysis(synthetic_chain(), synthetic_histories(), "TEST", ASOF,
                       csv_dir=tmp_path / "csv", fig_dir=tmp_path / "fig")
    assert len(list((tmp_path / "csv").glob("*.csv"))) == 9
    assert len(list((tmp_path / "fig").glob("*.png"))) == 4
    model = out["collars"][out["collars"]["source"] == "model"]
    assert set(model["scenario"]) == {"faible", "central", "fort"}
    # the fitted smile prices the synthetic chain almost exactly
    assert out["bs_vs_market"]["err_smile_pct"].abs().median() < 1.0


def test_proxy_lag_shifts_by_one_session():
    h = synthetic_histories()
    p0 = implied_vol_proxy(h["close"], h["vix"], h["market"], lag=0)
    p1 = implied_vol_proxy(h["close"], h["vix"], h["market"], lag=1)
    d = p1.index[10]
    assert p1.loc[d, "iv_proxy"] == pytest.approx(p0["iv_proxy"].shift(1).loc[d])


def test_report_written(tmp_path):
    from scripts.socle1_options import run_analysis

    run_analysis(synthetic_chain(), synthetic_histories(), "TEST", ASOF,
                 csv_dir=tmp_path / "csv", fig_dir=None)
    text = (tmp_path / "socle1_report_TEST_2026-11-30.md").read_text()
    assert "Zero-cost collar" in text and "| days |" in text
