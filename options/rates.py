"""Risk-free rate and dividend-yield inputs for option pricing.

^IRX is the 13-week T-bill quoted as a bank *discount* yield in percent.
It is converted to a continuously compounded rate. The same rate is used for
every option maturity (approximation documented in docs/options_socle1.md).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

IRX_DAYS = 91


def irx_to_continuous(irx_pct, days: int = IRX_DAYS):
    """Convert an ^IRX discount yield in percent (e.g. 5.2) to a continuous annual rate.

    Bill price P = 1 - d * days / 360, then r = -ln(P) / (days / 365).
    Works on scalars, numpy arrays and pandas Series.
    """
    d = np.asarray(irx_pct, float) / 100.0
    price = 1.0 - d * days / 360.0
    r = -np.log(price) / (days / 365.0)
    if isinstance(irx_pct, pd.Series):
        return pd.Series(r, index=irx_pct.index, name="r_cont")
    return r.item() if np.ndim(r) == 0 else r


def trailing_dividend_yield(dividends: pd.Series, close: pd.Series, asof=None,
                            lookback_days: int = 365) -> float:
    """Continuous dividend yield from dividends paid over the trailing year.

    Uses only information known at `asof` (no look-ahead). Dividends and close
    must be in the same (unadjusted) share units.
    """
    close = close.dropna()
    asof = pd.Timestamp(asof) if asof is not None else close.index[-1]
    spot = close.loc[:asof].iloc[-1]
    window = dividends.loc[(dividends.index > asof - pd.Timedelta(days=lookback_days))
                           & (dividends.index <= asof)]
    simple = float(window.sum()) / float(spot)
    return float(np.log1p(simple))


def trailing_dividend_yield_series(dividends: pd.Series, close: pd.Series,
                                   lookback_days: int = 365) -> pd.Series:
    """Daily series of the trailing continuous dividend yield (no look-ahead)."""
    close = close.dropna()
    div = dividends.reindex(close.index, fill_value=0.0).fillna(0.0)
    paid = div.rolling(f"{lookback_days}D").sum()
    return np.log1p(paid / close).rename("q_cont")
