"""M3: classical sinh-shaped inventory, not nonlinear impact optimum."""
import math
import numpy as np
from execution.schedule import validate_inputs
from execution.twap import twap


def almgren_chriss(quantity, days, kappa_t):
    quantity, days = validate_inputs(quantity, days)
    if not math.isfinite(kappa_t) or kappa_t < 0:
        raise ValueError('kappa_t must be finite and nonnegative')
    if kappa_t < 1e-8:
        return twap(quantity, days)
    # Stable sinh ratio, including very large urgency.
    u = np.linspace(0, 1, days + 1)
    remaining = quantity * np.exp(-kappa_t * u) * (
        -np.expm1(-2 * kappa_t * (1-u))) / (-np.expm1(-2*kappa_t))
    remaining[0], remaining[-1] = quantity, 0.0
    return -np.diff(remaining)
