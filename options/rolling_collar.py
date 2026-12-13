"""M5: rolling zero-cost collar. At each monthly roll, put at BASE_PUT_RATIO of the day's
spot and a call strike solved so that its premium finances the put, both rounded to the
listed strike grid (residual premium to B's cash pocket). Engine: options/hedge_engine.py.
M5* (optimised constant put strike) is layer 3: call m5_params with each PUT_RATIO_GRID value."""
from config.parameters import BASE_PUT_RATIO
from options.hedge_engine import HedgeParams, Smile


def m5_params(smile: Smile, put_ratio: float = BASE_PUT_RATIO, **kw) -> HedgeParams:
    return HedgeParams(model="M5", smile=smile, put_ratio=put_ratio, **kw)
