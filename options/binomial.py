"""Cox-Ross-Rubinstein tree for American options, to check the Black-Scholes approximation
(listed US single-stock options are American; dividends as a continuous yield)."""
from __future__ import annotations

import math

import numpy as np


def crr_price(S, K, T, r, q, sigma, call: bool, american: bool = True, steps: int = 500) -> float:
    if T <= 0:
        return max(S - K, 0.0) if call else max(K - S, 0.0)
    dt = T / steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    disc = math.exp(-r * dt)
    j = np.arange(steps + 1)
    prices = S * u ** (steps - j) * d ** j
    values = np.maximum(prices - K, 0.0) if call else np.maximum(K - prices, 0.0)
    for n in range(steps - 1, -1, -1):
        values = disc * (p * values[:-1] + (1 - p) * values[1:])
        if american:
            prices = prices[:-1] / u
            exercise = np.maximum(prices - K, 0.0) if call else np.maximum(K - prices, 0.0)
            values = np.maximum(values, exercise)
    return float(values[0])
