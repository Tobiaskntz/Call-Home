"""M1: sell the entire block at the first session's close."""
import numpy as np
from execution.schedule import validate_inputs


def immediate_sale(quantity, days=1):
    quantity, days = validate_inputs(quantity, days)
    q = np.zeros(days)
    q[0] = quantity
    return q
