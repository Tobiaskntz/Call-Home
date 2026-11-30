"""Today's option chain: download, cleaning, implied vols, skew, spreads and strike steps.

The chain is a snapshot at the download date. Its skew is used as a *scenario*
assumption in the historical backtests, never as historical information.

Smile parametrisation (per maturity), on log-moneyness k = ln(K / F):
    sigma(k) = atm + b * k + c * k**2
fitted on out-of-the-money quotes (puts for K < F, calls for K >= F).
Skew scenarios scale (b, c) and keep the ATM level free, so that layer 2 can
plug the historical ATM proxy (options/vol_proxy.py) into the same smile.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from options.assumptions import (CHAIN_MAX_REL_SPREAD, CHAIN_MIN_BID, SKEW_FIT_MONEYNESS,
                                 SKEW_SCENARIOS, SPREAD_MONEYNESS, TARGET_EXPIRY_DAYS)
from options.black_scholes import forward, implied_vols

CHAIN_COLUMNS = ["asof", "expiry", "days", "T", "type", "strike", "bid", "ask", "last",
                 "volume", "open_interest", "yahoo_iv", "spot"]


# --------------------------------------------------------------------------- download
def select_expiries(expiries, asof, targets=TARGET_EXPIRY_DAYS) -> list[str]:
    """Listed expiry closest to each target (calendar days), without duplicates."""
    asof = pd.Timestamp(asof).normalize()
    exp = pd.to_datetime(pd.Series(list(expiries)))
    days = (exp - asof).dt.days
    valid = days > 0
    exp, days = exp[valid], days[valid]
    chosen: list[str] = []
    for target in targets:
        if exp.empty:
            break
        best = exp.iloc[int(np.argmin(np.abs(days.to_numpy() - target)))].strftime("%Y-%m-%d")
        if best not in chosen:
            chosen.append(best)
    return chosen


def fetch_chain(ticker: str, spot: float, asof=None, targets=TARGET_EXPIRY_DAYS) -> pd.DataFrame:
    """Download calls and puts for the expiries closest to the targets (needs network + yfinance)."""
    import yfinance as yf

    asof = pd.Timestamp(asof or date.today()).normalize()
    tk = yf.Ticker(ticker)
    frames = []
    for expiry in select_expiries(tk.options, asof, targets):
        chain = tk.option_chain(expiry)
        for opt_type, df in (("call", chain.calls), ("put", chain.puts)):
            frames.append(pd.DataFrame({
                "asof": asof.strftime("%Y-%m-%d"),
                "expiry": expiry,
                "type": opt_type,
                "strike": df["strike"].astype(float),
                "bid": df["bid"].astype(float),
                "ask": df["ask"].astype(float),
                "last": df["lastPrice"].astype(float),
                "volume": df["volume"].fillna(0).astype(float),
                "open_interest": df["openInterest"].fillna(0).astype(float),
                "yahoo_iv": df["impliedVolatility"].astype(float),
            }))
    out = pd.concat(frames, ignore_index=True)
    out["days"] = (pd.to_datetime(out["expiry"]) - asof).dt.days
    out["T"] = out["days"] / 365.0
    out["spot"] = float(spot)
    return out[CHAIN_COLUMNS]


# --------------------------------------------------------------------------- cleaning
def clean_chain(chain: pd.DataFrame, min_bid: float = CHAIN_MIN_BID,
                max_rel_spread: float = CHAIN_MAX_REL_SPREAD) -> pd.DataFrame:
    """Keep two-sided quotes with a sensible spread; add mid and relative spread."""
    df = chain.copy()
    df = df[(df["bid"] >= min_bid) & (df["ask"] > df["bid"]) & (df["T"] > 0)]
    df["mid"] = 0.5 * (df["bid"] + df["ask"])
    df["rel_spread"] = (df["ask"] - df["bid"]) / df["mid"]
    df = df[df["rel_spread"] <= max_rel_spread]
    return df.reset_index(drop=True)


def add_implied_vols(chain: pd.DataFrame, r: float, q: float) -> pd.DataFrame:
    """Own implied vols from mid prices (Yahoo's IV column is kept only for reference)."""
    df = chain.copy()
    df["forward"] = forward(df["spot"], df["T"], r, q)
    df["moneyness"] = df["strike"] / df["spot"]
    df["log_moneyness"] = np.log(df["strike"] / df["forward"])
    df["iv"] = implied_vols(df["mid"], df["spot"], df["strike"], df["T"], r, q, df["type"].to_numpy())
    return df


def otm_quotes(chain_iv: pd.DataFrame) -> pd.DataFrame:
    """Out-of-the-money side only: puts below the forward, calls at or above it."""
    puts = (chain_iv["type"] == "put") & (chain_iv["strike"] < chain_iv["forward"])
    calls = (chain_iv["type"] == "call") & (chain_iv["strike"] >= chain_iv["forward"])
    return chain_iv[(puts | calls) & chain_iv["iv"].notna()].reset_index(drop=True)


# --------------------------------------------------------------------------- smile / skew
def smile_vol(K, F, atm: float, b: float, c: float, floor: float = 0.01):
    """Quadratic smile in log-moneyness, floored to stay positive."""
    k = np.log(np.asarray(K, float) / np.asarray(F, float))
    vol = np.maximum(atm + b * k + c * k**2, floor)
    return vol.item() if vol.ndim == 0 else vol


def fit_smiles(otm: pd.DataFrame, moneyness_range=SKEW_FIT_MONEYNESS) -> pd.DataFrame:
    """Weighted quadratic fit per expiry. Tighter quotes get more weight (w = 1 / rel_spread)."""
    lo, hi = moneyness_range
    rows = []
    for (expiry, days), g in otm.groupby(["expiry", "days"]):
        g = g[(g["moneyness"] >= lo) & (g["moneyness"] <= hi)]
        if len(g) < 4:
            continue
        w = 1.0 / np.clip(g["rel_spread"].to_numpy(), 0.01, None)
        c, b, atm = np.polyfit(g["log_moneyness"], g["iv"], deg=2, w=np.sqrt(w))
        fitted = atm + b * g["log_moneyness"] + c * g["log_moneyness"] ** 2
        F = g["forward"].iloc[0]
        rows.append({
            "expiry": expiry, "days": int(days), "T": g["T"].iloc[0], "forward": F,
            "atm": atm, "b": b, "c": c, "n_quotes": len(g),
            "rmse_vol_pts": float(np.sqrt(np.mean((fitted - g["iv"]) ** 2)) * 100),
            "skew_90_110_pts": (smile_vol(0.9 * F, F, atm, b, c) - smile_vol(1.1 * F, F, atm, b, c)) * 100,
        })
    return pd.DataFrame(rows).sort_values("days").reset_index(drop=True)


def skew_scenarios(fits: pd.DataFrame, put_ratio: float, scenarios=SKEW_SCENARIOS) -> pd.DataFrame:
    """Scale the observed smile shape (b, c) to define low / central / strong skew scenarios.

    Also reports the put-call vol spread for the given put strike ratio and a symmetric
    call (1/put_ratio of forward), in vol points, as a simple summary of the scenario.
    """
    rows = []
    for _, f in fits.iterrows():
        for name, mult in scenarios.items():
            b, c = f["b"] * mult, f["c"] * mult
            F = f["forward"]
            put_vol = smile_vol(put_ratio * F, F, f["atm"], b, c)
            call_vol = smile_vol(F / put_ratio, F, f["atm"], b, c)
            rows.append({
                "expiry": f["expiry"], "days": f["days"], "scenario": name, "multiplier": mult,
                "atm": f["atm"], "b": b, "c": c,
                "put_vol": put_vol, "call_vol": call_vol,
                "put_call_spread_pts": (put_vol - call_vol) * 100,
                "skew_90_110_pts": f["skew_90_110_pts"] * mult,
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- market frictions
def spread_stats(chain_clean: pd.DataFrame, moneyness_range=SPREAD_MONEYNESS) -> pd.DataFrame:
    """Median and mean relative bid-ask spread (as % of mid premium) per expiry and type."""
    lo, hi = moneyness_range
    m = chain_clean["strike"] / chain_clean["spot"]
    g = chain_clean[(m >= lo) & (m <= hi)].groupby(["expiry", "days", "type"])["rel_spread"]
    return g.agg(median="median", mean="mean", n="count").reset_index()


def strike_steps(chain: pd.DataFrame, moneyness_range=SPREAD_MONEYNESS) -> pd.DataFrame:
    """Most frequent strike increment near the money, per expiry."""
    lo, hi = moneyness_range
    rows = []
    for (expiry, days), g in chain.groupby(["expiry", "days"]):
        spot = g["spot"].iloc[0]
        strikes = np.sort(g["strike"].unique())
        near = strikes[(strikes >= lo * spot) & (strikes <= hi * spot)]
        diffs = np.round(np.diff(near), 4)
        step = float(pd.Series(diffs).mode().iloc[0]) if len(diffs) else np.nan
        rows.append({"expiry": expiry, "days": int(days), "step": step,
                     "step_pct_spot": step / spot * 100, "n_strikes": len(strikes)})
    return pd.DataFrame(rows).sort_values("days").reset_index(drop=True)


def listed_strikes(chain: pd.DataFrame, expiry: str, opt_type: str | None = None) -> np.ndarray:
    g = chain[chain["expiry"] == expiry]
    if opt_type:
        g = g[g["type"] == opt_type]
    return np.sort(g["strike"].unique())
