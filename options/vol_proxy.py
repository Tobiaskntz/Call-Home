"""Historical implied-volatility proxy (no look-ahead).

Yahoo provides no option history. The proxy scales the stock's realised volatility
by the market's implied/realised ratio, observed on the same day:

    proxy_t = sigma_hist(stock)_t * VIX_t / sigma_hist(S&P 500)_t

With lag=1 (default, same point-in-time convention as data/clean_data.py), the value
at session t uses closes up to t-1 only. lag=0 uses closes up to and including t.
Fixed-premium scenarios (sigma_hist * (1 + premium)) are provided as a robustness check.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from options.assumptions import FIXED_VOL_PREMIA, VOL_WINDOW

TRADING_DAYS = 252


def realized_vol(close: pd.Series, window: int = VOL_WINDOW) -> pd.Series:
    """Annualised rolling close-to-close volatility of log returns (split-consistent prices)."""
    rets = np.log(close.astype(float)).diff()
    return (rets.rolling(window, min_periods=window).std() * np.sqrt(TRADING_DAYS)).rename("realized_vol")


def implied_vol_proxy(stock_close: pd.Series, vix: pd.Series, market_close: pd.Series,
                      window: int = VOL_WINDOW, lag: int = 1) -> pd.DataFrame:
    """Daily proxy of the stock's implied vol, with its components."""
    df = pd.concat({"stock": stock_close, "vix": vix, "market": market_close}, axis=1).dropna()
    out = pd.DataFrame(index=df.index)
    out["stock_rv"] = realized_vol(df["stock"], window)
    out["market_rv"] = realized_vol(df["market"], window)
    out["vix"] = df["vix"] / 100.0
    out["vol_premium_ratio"] = out["vix"] / out["market_rv"]
    out["iv_proxy"] = out["stock_rv"] * out["vol_premium_ratio"]
    return out.shift(lag).dropna()


def fixed_premium_scenarios(stock_rv: pd.Series, premia=FIXED_VOL_PREMIA) -> pd.DataFrame:
    """sigma_hist * (1 + premium) for each fixed premium."""
    return pd.DataFrame({f"rv_plus_{int(p * 100)}pct": stock_rv * (1 + p) for p in premia})


def compare_to_today(proxy: pd.DataFrame, atm_iv_today: float) -> dict:
    """Where today's market ATM vol sits relative to the proxy and its history."""
    last = proxy.iloc[-1]
    hist = proxy["iv_proxy"]
    return {
        "date": proxy.index[-1].strftime("%Y-%m-%d"),
        "atm_iv_market": atm_iv_today,
        "iv_proxy_today": float(last["iv_proxy"]),
        "stock_rv_today": float(last["stock_rv"]),
        "proxy_error_pts": (float(last["iv_proxy"]) - atm_iv_today) * 100,
        "market_iv_over_rv": atm_iv_today / float(last["stock_rv"]),
        "proxy_percentile_of_market_iv": float((hist < atm_iv_today).mean()),
    }
