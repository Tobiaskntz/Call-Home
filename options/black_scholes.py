"""Theoretical European option pricing (Black-Scholes-Merton with continuous dividend yield).

Listed US single-stock options are American. Black-Scholes is used as an
approximation (documented in docs/options_socle1.md); a binomial check is planned
for layer 3.

Conventions
-----------
- S, K in the same share units (unadjusted Close, consistent with listed strikes).
- T in years (calendar days / 365).
- r, q continuously compounded annual rates.
- sigma annualised volatility.
- option: "call" or "put".
All pricing functions are vectorised with numpy broadcasting.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

_EPS_T = 1e-10


def _is_call(option: str) -> bool:
    option = option.lower()
    if option in ("call", "c"):
        return True
    if option in ("put", "p"):
        return False
    raise ValueError(f"option must be 'call' or 'put', got {option!r}")


def forward(S, T, r, q=0.0):
    """Forward price F = S exp((r - q) T)."""
    return np.asarray(S, float) * np.exp((np.asarray(r, float) - np.asarray(q, float)) * np.asarray(T, float))


def _d1_d2(S, K, T, r, sigma, q):
    S, K, T, r, sigma, q = (np.asarray(x, float) for x in (S, K, T, r, sigma, q))
    sqrt_t = np.sqrt(np.maximum(T, _EPS_T))
    vol = np.maximum(sigma, 1e-12) * sqrt_t
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / vol
    return d1, d1 - vol


def bs_price(S, K, T, r, sigma, q=0.0, option: str = "call"):
    """Black-Scholes-Merton price per share. T <= 0 returns intrinsic value."""
    S, K, T, r, sigma, q = (np.asarray(x, float) for x in (S, K, T, r, sigma, q))
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    disc_q, disc_r = np.exp(-q * T), np.exp(-r * T)
    if _is_call(option):
        price = S * disc_q * norm.cdf(d1) - K * disc_r * norm.cdf(d2)
        intrinsic = np.maximum(S - K, 0.0)
    else:
        price = K * disc_r * norm.cdf(-d2) - S * disc_q * norm.cdf(-d1)
        intrinsic = np.maximum(K - S, 0.0)
    out = np.where(T > _EPS_T, price, intrinsic)
    return out.item() if out.ndim == 0 else out


def bs_greeks(S, K, T, r, sigma, q=0.0, option: str = "call") -> dict:
    """Delta, gamma, vega (per 1.00 of vol), theta (per year) and rho, per share."""
    S, K, T, r, sigma, q = (np.asarray(x, float) for x in (S, K, T, r, sigma, q))
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    sqrt_t = np.sqrt(np.maximum(T, _EPS_T))
    disc_q, disc_r = np.exp(-q * T), np.exp(-r * T)
    pdf = norm.pdf(d1)
    gamma = disc_q * pdf / (S * np.maximum(sigma, 1e-12) * sqrt_t)
    vega = S * disc_q * pdf * sqrt_t
    common_theta = -S * disc_q * pdf * sigma / (2 * sqrt_t)
    if _is_call(option):
        delta = disc_q * norm.cdf(d1)
        theta = common_theta - r * K * disc_r * norm.cdf(d2) + q * S * disc_q * norm.cdf(d1)
        rho = K * T * disc_r * norm.cdf(d2)
    else:
        delta = -disc_q * norm.cdf(-d1)
        theta = common_theta + r * K * disc_r * norm.cdf(-d2) - q * S * disc_q * norm.cdf(-d1)
        rho = -K * T * disc_r * norm.cdf(-d2)
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}


def implied_vol(price, S, K, T, r, q=0.0, option: str = "call",
                lo: float = 1e-4, hi: float = 5.0) -> float:
    """Implied volatility of one option price; NaN if the price breaks no-arbitrage bounds."""
    price, S, K, T, r, q = (float(x) for x in (price, S, K, T, r, q))
    if not np.isfinite(price) or price <= 0 or T <= 0:
        return np.nan
    disc_q, disc_r = np.exp(-q * T), np.exp(-r * T)
    if _is_call(option):
        lower, upper = max(S * disc_q - K * disc_r, 0.0), S * disc_q
    else:
        lower, upper = max(K * disc_r - S * disc_q, 0.0), K * disc_r
    if price <= lower + 1e-10 or price >= upper:
        return np.nan

    def f(sig):
        return bs_price(S, K, T, r, sig, q, option) - price

    if f(lo) * f(hi) > 0:
        return np.nan
    return brentq(f, lo, hi, xtol=1e-8, maxiter=200)


def implied_vols(prices, S, K, T, r, q=0.0, options="call") -> np.ndarray:
    """Element-wise implied_vol over arrays (options may be a scalar or an array of 'call'/'put')."""
    prices, S, K, T, r, q = np.broadcast_arrays(*(np.asarray(x, float) for x in (prices, S, K, T, r, q)))
    opts = np.broadcast_to(np.asarray(options, dtype=object), prices.shape)
    out = np.full(prices.shape, np.nan)
    for idx in np.ndindex(prices.shape):
        out[idx] = implied_vol(prices[idx], S[idx], K[idx], T[idx], r[idx], q[idx], opts[idx])
    return out
