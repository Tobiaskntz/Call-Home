"""Zero-cost collar building blocks: strike solving, listed-strike rounding, costs,
proportional close-out and payoff at expiry.

A collar on one share = long put (strike Kp) + short call (strike Kc > S).
Zero-cost: the call premium received finances the put premium paid.
Option quantities are expressed in *shares covered* (1 contract = CONTRACT_SIZE shares).
Cash settlement is theoretical: options never change the number of shares sold.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from options.assumptions import COMMISSION_PER_CONTRACT, CONTRACT_SIZE, FRACTIONAL_CONTRACTS
from options.black_scholes import bs_price, forward

VolFn = Callable[[float], float]  # strike -> volatility


# --------------------------------------------------------------------------- strikes
def zero_cost_call_strike(S: float, T: float, r: float, q: float, put_strike: float,
                          vol_fn: VolFn, put_rel_spread: float = 0.0, call_rel_spread: float = 0.0,
                          k_max_mult: float = 4.0) -> float:
    """Call strike whose premium exactly finances the put.

    With spreads > 0 the condition is executed at quotes: the put is bought at
    mid * (1 + s_put / 2) and the call sold at mid * (1 - s_call / 2).
    Searches strikes above max(S, put_strike). Returns NaN if even an at-the-money
    call cannot finance the put (very strong skew / high put strike).
    """
    put_paid = bs_price(S, put_strike, T, r, vol_fn(put_strike), q, "put") * (1 + put_rel_spread / 2)

    def gap(k):
        return bs_price(S, k, T, r, vol_fn(k), q, "call") * (1 - call_rel_spread / 2) - put_paid

    lo, hi = max(S, put_strike), S * k_max_mult
    if gap(lo) < 0:
        return np.nan
    if gap(hi) > 0:
        return hi
    return brentq(gap, lo, hi, xtol=1e-8)


def round_to_listed(strike: float, listed: np.ndarray, mode: str = "nearest") -> float:
    """Round a theoretical strike to a listed strike ('nearest', 'down' or 'up')."""
    listed = np.sort(np.asarray(listed, float))
    if not np.isfinite(strike) or listed.size == 0:
        return np.nan
    if mode == "nearest":
        return float(listed[np.argmin(np.abs(listed - strike))])
    if mode == "down":
        below = listed[listed <= strike + 1e-9]
        return float(below[-1]) if below.size else float(listed[0])
    if mode == "up":
        above = listed[listed >= strike - 1e-9]
        return float(above[0]) if above.size else float(listed[-1])
    raise ValueError("mode must be 'nearest', 'down' or 'up'")


# --------------------------------------------------------------------------- quantities and costs
def contracts_for_shares(shares: float, contract_size: int = CONTRACT_SIZE,
                         fractional: bool = FRACTIONAL_CONTRACTS) -> float:
    n = shares / contract_size
    return float(n) if fractional else float(np.floor(n))


def transaction_cost(premium: float, rel_spread: float, n_contracts: float,
                     contract_size: int = CONTRACT_SIZE,
                     commission: float = COMMISSION_PER_CONTRACT) -> float:
    """Cost of trading at the quote instead of the mid: half-spread on the premium + commission."""
    return 0.5 * rel_spread * premium * n_contracts * contract_size + commission * abs(n_contracts)


def prorata_close(contracts_outstanding: float, shares_before: float, shares_sold: float) -> float:
    """Contracts to close when shares are sold, keeping coverage proportional to remaining shares."""
    if shares_before <= 0:
        return 0.0
    frac = min(max(shares_sold / shares_before, 0.0), 1.0)
    return contracts_outstanding * frac


def close_out_cashflow(contracts_closed: float, put_value: float, call_value: float,
                       put_rel_spread: float = 0.0, call_rel_spread: float = 0.0,
                       contract_size: int = CONTRACT_SIZE,
                       commission: float = COMMISSION_PER_CONTRACT) -> dict:
    """Cash from unwinding part of a collar: sell the long puts, buy back the short calls.

    put_value / call_value are per-share mid values at the close-out date.
    Returns the gross value transferred to the cash pocket and the fees (separately,
    to match the B exchange schema: valeur_options, poche_cash, frais_options).
    """
    shares = contracts_closed * contract_size
    gross = shares * (put_value - call_value)
    fees = (transaction_cost(put_value, put_rel_spread, contracts_closed, contract_size, 0.0)
            + transaction_cost(call_value, call_rel_spread, contracts_closed, contract_size, 0.0)
            + 2 * commission * abs(contracts_closed))
    return {"gross_value": gross, "fees": fees, "net_cash": gross - fees}


# --------------------------------------------------------------------------- collar quote
@dataclass
class CollarQuote:
    T: float
    spot: float
    forward: float
    put_strike: float
    call_strike_theoretical: float
    call_strike: float
    put_vol: float
    call_vol: float
    put_premium: float          # per share, model mid
    call_premium: float         # per share, model mid
    net_premium: float          # call - put per share at mid; > 0 goes to the cash pocket
    cost_per_share: float       # spreads + commissions, per share covered
    cap_pct: float              # call strike / spot - 1
    floor_pct: float            # put strike / spot - 1
    n_contracts: float
    total_net_premium: float
    total_cost: float

    def as_dict(self) -> dict:
        return asdict(self)


def zero_cost_collar(S: float, T: float, r: float, q: float, put_ratio: float, vol_fn: VolFn,
                     shares: float = CONTRACT_SIZE, listed_puts=None, listed_calls=None,
                     put_rel_spread: float = 0.0, call_rel_spread: float = 0.0,
                     solve_with_costs: bool = False, rounding: str = "nearest",
                     commission: float = COMMISSION_PER_CONTRACT,
                     contract_size: int = CONTRACT_SIZE) -> CollarQuote:
    """Build a zero-cost collar for `shares` shares.

    1. Put strike = put_ratio * S, rounded to a listed put strike if given.
    2. Call strike solved so that the call finances the put (optionally net of spreads).
    3. Call strike rounded to a listed strike; the premium residual goes to the cash pocket.
    """
    kp = put_ratio * S
    if listed_puts is not None:
        kp = round_to_listed(kp, listed_puts, "nearest")
    s_p, s_c = (put_rel_spread, call_rel_spread) if solve_with_costs else (0.0, 0.0)
    kc_theo = zero_cost_call_strike(S, T, r, q, kp, vol_fn, s_p, s_c)
    kc = round_to_listed(kc_theo, listed_calls, rounding) if listed_calls is not None else kc_theo

    vp, vc = vol_fn(kp), (vol_fn(kc) if np.isfinite(kc) else np.nan)
    p = float(bs_price(S, kp, T, r, vp, q, "put"))
    c = float(bs_price(S, kc, T, r, vc, q, "call")) if np.isfinite(kc) else np.nan
    n = contracts_for_shares(shares, contract_size)
    cost = (transaction_cost(p, put_rel_spread, n, contract_size, commission)
            + transaction_cost(c, call_rel_spread, n, contract_size, commission))
    covered = n * contract_size
    return CollarQuote(
        T=T, spot=S, forward=float(forward(S, T, r, q)), put_strike=kp,
        call_strike_theoretical=kc_theo, call_strike=kc, put_vol=float(vp), call_vol=float(vc),
        put_premium=p, call_premium=c, net_premium=c - p,
        cost_per_share=cost / covered if covered else np.nan,
        cap_pct=kc / S - 1, floor_pct=kp / S - 1, n_contracts=n,
        total_net_premium=(c - p) * covered, total_cost=cost,
    )


def market_collar(chain_clean: pd.DataFrame, expiry: str, put_ratio: float) -> dict:
    """Zero-cost collar built directly from today's quotes (no model).

    Buy the listed put closest to put_ratio * S at the ask; sell the listed OTM call
    whose bid is closest to that ask. The net (bid - ask) goes to the cash pocket.
    """
    g = chain_clean[chain_clean["expiry"] == expiry]
    spot = g["spot"].iloc[0]
    puts, calls = g[g["type"] == "put"], g[(g["type"] == "call") & (g["strike"] >= spot)]
    if puts.empty or calls.empty:
        return {}
    put = puts.iloc[int(np.argmin(np.abs(puts["strike"].to_numpy() - put_ratio * spot)))]
    call = calls.iloc[int(np.argmin(np.abs(calls["bid"].to_numpy() - put["ask"])))]
    return {
        "expiry": expiry, "days": int(g["days"].iloc[0]), "spot": spot,
        "put_strike": put["strike"], "put_ask": put["ask"],
        "call_strike": call["strike"], "call_bid": call["bid"],
        "net_premium": call["bid"] - put["ask"],
        "floor_pct": put["strike"] / spot - 1, "cap_pct": call["strike"] / spot - 1,
    }


# --------------------------------------------------------------------------- payoff
def collar_payoff(ST, put_strike: float, call_strike: float, net_premium: float = 0.0):
    """Value per share at expiry of share + long put + short call + premium residual (no interest)."""
    ST = np.asarray(ST, float)
    return ST + np.maximum(put_strike - ST, 0.0) - np.maximum(ST - call_strike, 0.0) + net_premium
