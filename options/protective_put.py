"""M4: protective put. A 1-month put at BASE_PUT_RATIO of spot on the shares still held,
bought at each monthly roll and paid by B's cash pocket. Engine: options/hedge_engine.py."""
from config.parameters import BASE_PUT_RATIO
from options.hedge_engine import HedgeParams, Smile


def m4_params(smile: Smile, put_ratio: float = BASE_PUT_RATIO, **kw) -> HedgeParams:
    return HedgeParams(model="M4", smile=smile, put_ratio=put_ratio, **kw)
