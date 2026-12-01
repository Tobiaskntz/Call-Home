"""M2: equal share quantities per session (daily TWAP proxy)."""
import numpy as np
from execution.schedule import validate_inputs


def twap(quantity, days):
    quantity, days = validate_inputs(quantity, days)
    return np.full(days, quantity / days)
