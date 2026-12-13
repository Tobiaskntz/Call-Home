"""Daily simulation of an option overlay on a block being sold (M4, M5).

Conventions (docs/conventions.md, docs/options_socle2.md)
-----------------------------------------------------------
- Path index 0 is the arrival close (session j-1); indices 1..N are the evaluation sessions.
- Options are 1-month contracts (ROLL_SESSIONS sessions), renewed at expiry on the shares
  still held, closed pro rata the same day shares are sold (A's schedule, at the close).
- Theoretical cash settlement: options never change the quantities sold.
- B owns an option cash pocket: premiums, close-outs, expiry settlements and fees go
  through it; it accrues interest at risk_free_cc_prev (same rate field as A uses).
  Dividends stay with A. `frais_options` is a memo column: fees are already in the pocket.
- Pricing at the close of session i uses closes up to i (no look-ahead): ATM vol = proxy,
  smile shape (b, c) from a skew scenario, r = risk_free_cc, q = trailing dividend yield.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from options.assumptions import COMMISSION_PER_CONTRACT, CONTRACT_SIZE

ROLL_SESSIONS = 21          # ~1 month of trading sessions
FALLBACK_CALENDAR_DAYS = 30  # expiry date when the roll date + 21 sessions is beyond the path
VOL_FLOOR = 0.01


# --------------------------------------------------------------------------- fast scalar pricing
def _ncdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def bs(S: float, K: float, T: float, r: float, q: float, sig: float, call: bool) -> float:
    """Scalar Black-Scholes-Merton (same formula as options.black_scholes.bs_price)."""
    if T <= 0:
        return max(S - K, 0.0) if call else max(K - S, 0.0)
    sq = sig * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sig * sig) * T) / sq
    d2 = d1 - sq
    if call:
        return S * math.exp(-q * T) * _ncdf(d1) - K * math.exp(-r * T) * _ncdf(d2)
    return K * math.exp(-r * T) * _ncdf(-d2) - S * math.exp(-q * T) * _ncdf(-d1)


@dataclass(frozen=True)
class Smile:
    """sigma(K) = atm + b k + c k^2 with k = ln(K / F), floored."""
    b: float
    c: float

    def vol(self, K: float, F: float, atm: float) -> float:
        k = math.log(K / F)
        return max(atm + self.b * k + self.c * k * k, VOL_FLOOR)


def nice_step(spot: float, step_pct: float) -> float:
    """Listed-strike increment: the 1 / 2.5 / 5 x 10^n value closest to step_pct * spot."""
    raw = step_pct * spot
    base = 10 ** math.floor(math.log10(raw))
    cands = [m * base for m in (1, 2.5, 5, 10)]
    return min(cands, key=lambda c: abs(math.log(c / raw)))


def round_strike(K: float, step: float) -> float:
    return round(K / step) * step


# --------------------------------------------------------------------------- parameters
@dataclass(frozen=True)
class HedgeParams:
    model: str                     # "M4" protective put, "M5" zero-cost collar
    smile: Smile
    put_ratio: float = 0.85
    put_rel_spread: float = 0.05   # (ask - bid) / mid, applied as half-spread per trade
    call_rel_spread: float = 0.05
    step_pct: float = 0.02         # listed strike increment, % of spot
    commission: float = COMMISSION_PER_CONTRACT
    contract_size: int = CONTRACT_SIZE
    roll_sessions: int = ROLL_SESSIONS
    # Layer 3: put ratio chosen at each roll from the observed state (M6), and ratchet
    # (the put strike never decreases from one roll to the next).
    rule: Optional[Callable[["RollState"], float]] = None
    ratchet: bool = False

    def __post_init__(self):
        if self.model not in ("M4", "M5"):
            raise ValueError("model must be 'M4' or 'M5'")


@dataclass(frozen=True)
class RollState:
    """Information available at the close of a roll date (no look-ahead)."""
    spot: float
    atm_vol: float
    remaining_share: float      # shares still held / initial block
    drawdown: float             # spot / running max since arrival - 1 (<= 0)
    session: int                # path index


@dataclass
class _Position:
    shares: float = 0.0            # shares covered
    kp: float = np.nan
    kc: float = np.nan             # NaN for M4 (no short call)
    opened: int = -1               # path index of the roll
    expiry: int = -1               # path index of settlement
    expiry_date: pd.Timestamp | None = None
    strikes: list = field(default_factory=list)


# --------------------------------------------------------------------------- strike rules
def collar_strikes(S, T, r, q, atm, p: HedgeParams, kp: float | None = None,
                   with_flag: bool = False):
    """Return (Kp, Kc, put price, call price) at mid for one share. Kc is NaN for M4.

    kp: put strike imposed by a dynamic rule or a ratchet (default: put_ratio x S, listed).
    with_flag: also return True when even an at-the-money call cannot finance the put
    (zero cost impossible; the remaining premium is paid by the cash pocket).
    """
    F = S * math.exp((r - q) * T)
    step = nice_step(S, p.step_pct)
    if kp is None:
        kp = round_strike(p.put_ratio * S, step)
    put = bs(S, kp, T, r, q, p.smile.vol(kp, F, atm), False)
    if p.model == "M4":
        return (kp, np.nan, put, 0.0, False) if with_flag else (kp, np.nan, put, 0.0)

    def gap(k):
        return bs(S, k, T, r, q, p.smile.vol(k, F, atm), True) - put

    lo, hi = max(S, kp), 4.0 * S
    unfinanced = gap(lo) <= 0
    if unfinanced:             # even an ATM call cannot finance the put: cap at the money
        kc_theo = lo
    elif gap(hi) > 0:
        kc_theo = hi
    else:
        kc_theo = brentq(gap, lo, hi, xtol=1e-6)
    kc = max(round_strike(kc_theo, step), step * math.ceil(S / step))  # listed, never below spot
    call = bs(S, kc, T, r, q, p.smile.vol(kc, F, atm), True)
    return (kp, kc, put, call, unfinanced) if with_flag else (kp, kc, put, call)


# --------------------------------------------------------------------------- simulation
def simulate(dates: pd.DatetimeIndex, close: np.ndarray, sales: np.ndarray,
             atm_vol: np.ndarray, r_price: np.ndarray, r_accrual: np.ndarray, q: np.ndarray,
             p: HedgeParams) -> tuple[pd.DataFrame, dict]:
    """Simulate the overlay on one window.

    dates, close, atm_vol, r_price, q: path arrays, index 0 = arrival close.
    r_accrual[i]: continuous rate applied over (dates[i-1], dates[i]] (A's risk_free_cc_prev).
    sales: shares sold at sessions 1..len(sales) (A's schedule; total = block).
    """
    n_path = len(dates)
    if not (len(close) == len(atm_vol) == len(r_price) == len(r_accrual) == len(q) == n_path):
        raise ValueError("path arrays must have the same length")
    sales = np.asarray(sales, float)
    if len(sales) >= n_path:
        raise ValueError("schedule longer than the evaluation path")
    shares = float(sales.sum())
    block_usd = shares * close[0]

    cash = 0.0
    pos = _Position()
    held = shares
    tot = dict(put_bought=0.0, call_sold=0.0, fees=0.0, settlement=0.0, closeouts=0.0,
               rolls=0, put_itm_settlements=0, call_itm_settlements=0,
               unfinanced_rolls=0, unfinanced_cost=0.0, ratchet_binding=0, put_ratio_sum=0.0)
    running_max = close[0]
    rows = []

    def tau(i):
        return max((pos.expiry_date - dates[i]).days, 0) / 365.0

    def leg_values(i):
        T = tau(i)
        S = close[i]
        F = S * math.exp((r_price[i] - q[i]) * T)
        put = bs(S, pos.kp, T, r_price[i], q[i], p.smile.vol(pos.kp, F, atm_vol[i]), False)
        call = 0.0 if np.isnan(pos.kc) else bs(S, pos.kc, T, r_price[i], q[i],
                                               p.smile.vol(pos.kc, F, atm_vol[i]), True)
        return put, call

    def fees_for(n_shares, put, call):
        contracts = n_shares / p.contract_size
        legs = 1 if np.isnan(pos.kc) else 2
        return (n_shares * (0.5 * p.put_rel_spread * put + 0.5 * p.call_rel_spread * call)
                + legs * p.commission * contracts)

    def roll(i):
        nonlocal cash
        # Expiry = settlement session (exchange calendar known in advance), so the maturity
        # priced is exactly the one settled; beyond the path, fall back to 30 calendar days.
        pos.expiry = i + p.roll_sessions
        pos.expiry_date = (dates[pos.expiry] if pos.expiry < n_path
                           else dates[i] + pd.Timedelta(days=FALLBACK_CALENDAR_DAYS))
        T = (pos.expiry_date - dates[i]).days / 365.0
        S = close[i]
        ratio = p.put_ratio
        if p.rule is not None:
            ratio = p.rule(RollState(S, atm_vol[i], held / shares, S / running_max - 1.0, i))
        kp = round_strike(ratio * S, nice_step(S, p.step_pct))
        if p.ratchet and pos.strikes and kp < pos.strikes[-1][1]:
            kp = pos.strikes[-1][1]
            tot["ratchet_binding"] += 1
        kp, kc, put, call, unfinanced = collar_strikes(S, T, r_price[i], q[i], atm_vol[i], p,
                                                       kp=kp, with_flag=True)
        if unfinanced and p.model == "M5":
            tot["unfinanced_rolls"] += 1
            tot["unfinanced_cost"] += held * max(put - call, 0.0)
        tot["put_ratio_sum"] += kp / S
        pos.shares, pos.kp, pos.kc, pos.opened = held, kp, kc, i
        fee = fees_for(held, put, call)
        cash += held * (call - put) - fee
        tot["put_bought"] += held * put
        tot["call_sold"] += held * call
        tot["rolls"] += 1
        pos.strikes.append((dates[i], kp, kc))
        return fee

    # arrival: open on the full block
    fee_today = roll(0) if held > 0 else 0.0
    put, call = leg_values(0) if pos.shares > 0 else (0.0, 0.0)
    rows.append((dates[0], held, pos.shares * (put - call), cash, fee_today))

    exec_end = len(sales)
    value_exec_end = np.nan
    for i in range(1, n_path):
        fee_today = 0.0
        cash *= math.exp(r_accrual[i] * (dates[i] - dates[i - 1]).days / 365.0)
        S = close[i]
        running_max = max(running_max, S)

        # 1. expiry: cash settlement on covered shares
        if pos.shares > 0 and i >= pos.expiry:
            put_pay = max(pos.kp - S, 0.0)
            call_pay = 0.0 if np.isnan(pos.kc) else max(S - pos.kc, 0.0)
            cash += pos.shares * (put_pay - call_pay)
            tot["settlement"] += pos.shares * (put_pay - call_pay)
            tot["put_itm_settlements"] += put_pay > 1e-9 * S
            tot["call_itm_settlements"] += call_pay > 1e-9 * S
            pos.shares = 0.0

        # 2. sales at the close and pro-rata close-out
        sold = sales[i - 1] if i <= exec_end else 0.0
        if sold > 0:
            if pos.shares > 0:
                n_close = pos.shares * min(sold / held, 1.0)
                put, call = leg_values(i)
                fee = fees_for(n_close, put, call)
                cash += n_close * (put - call) - fee
                tot["closeouts"] += n_close * (put - call)
                fee_today += fee
                pos.shares -= n_close
            held = max(held - sold, 0.0)
            if held <= 1e-9 * shares:
                held, pos.shares = 0.0, 0.0

        # 3. renew after expiry on the shares still held
        if held > 0 and pos.shares == 0 and i >= pos.expiry:
            fee_today += roll(i)

        put, call = leg_values(i) if pos.shares > 0 else (0.0, 0.0)
        value = pos.shares * (put - call)
        tot["fees"] += fee_today
        rows.append((dates[i], held, value, cash, fee_today))
        if i == exec_end:
            value_exec_end = cash + value

    tot["fees"] += rows[0][4]
    daily = pd.DataFrame(rows, columns=["date", "actions_restantes", "valeur_options",
                                        "poche_cash", "frais_options"])
    bps = 1e4 / block_usd
    summary = dict(
        block_shares=shares, block_usd=block_usd, exec_sessions=exec_end,
        hedge_gain_usd=value_exec_end, hedge_gain_bps=value_exec_end * bps,
        hedge_value_end_usd=cash, hedge_value_end_bps=cash * bps,
        put_bought_bps=tot["put_bought"] * bps, call_sold_bps=tot["call_sold"] * bps,
        settlement_bps=tot["settlement"] * bps, closeout_bps=tot["closeouts"] * bps,
        fees_bps=tot["fees"] * bps, rolls=tot["rolls"],
        put_itm_settlements=tot["put_itm_settlements"],
        call_itm_settlements=tot["call_itm_settlements"],
        unfinanced_rolls=tot["unfinanced_rolls"], unfinanced_cost_bps=tot["unfinanced_cost"] * bps,
        ratchet_binding=tot["ratchet_binding"],
        mean_put_ratio=tot["put_ratio_sum"] / tot["rolls"] if tot["rolls"] else np.nan,
        first_put_strike_pct=pos.strikes[0][1] / close[0] if pos.strikes else np.nan,
        first_call_strike_pct=pos.strikes[0][2] / close[0] if pos.strikes else np.nan,
    )
    return daily, summary
