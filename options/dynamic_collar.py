"""M6: dynamic zero-cost collar, and the ratchet variant.

Put strike K_P,t = alpha_t * S_t with alpha_t = f(sigma_t, c_t, DD_t), evaluated at each
monthly roll on information known at that close:
- sigma_t: implied-vol proxy (options/vol_proxy.py) vs a threshold fixed on calibration years;
- c_t: share of the block still to sell (buckets > 50 %, 25-50 %, < 25 %);
- DD_t: drawdown of the stock since arrival.

    alpha_t = base + vol_addon * 1[sigma_t > threshold] + dd_addon * 1[DD_t < dd_trigger]
              - rem_step * bucket(c_t),        bucket = 0, 1, 2

The illustrative rule of the project plan (85/95, 80/90, 75/85 %) is
base = 0.85, vol_addon = 0.10, rem_step = 0.05, dd_addon = 0.
Ratchet variant: K_P,t = max(K_P,t-1, alpha_t S_t) (HedgeParams.ratchet = True); when even
an at-the-money call cannot finance the put, the pocket pays the rest (counted).
"""
from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass

from options.hedge_engine import HedgeParams, RollState, Smile

ALPHA_BOUNDS = (0.70, 1.00)


@dataclass(frozen=True)
class DynamicRule:
    base: float = 0.85
    vol_addon: float = 0.10
    rem_step: float = 0.05
    dd_addon: float = 0.0
    dd_trigger: float = -0.10
    vol_threshold: float = 0.30

    def __call__(self, s: RollState) -> float:
        bucket = 0 if s.remaining_share > 0.5 else (1 if s.remaining_share > 0.25 else 2)
        alpha = (self.base + self.vol_addon * (s.atm_vol > self.vol_threshold)
                 + self.dd_addon * (s.drawdown < self.dd_trigger) - self.rem_step * bucket)
        return min(max(alpha, ALPHA_BOUNDS[0]), ALPHA_BOUNDS[1])

    def label(self) -> str:
        return (f"b{self.base:.2f}_v{self.vol_addon:.2f}_r{self.rem_step:.2f}_"
                f"d{self.dd_addon:.2f}")

    def as_dict(self) -> dict:
        return asdict(self)


ILLUSTRATIVE = DynamicRule()

GRID = dict(base=(0.80, 0.85, 0.90), vol_addon=(0.0, 0.05, 0.10), rem_step=(0.0, 0.05),
            dd_addon=(0.0, 0.05))


def rule_grid(vol_threshold: float, grid: dict = GRID) -> list[DynamicRule]:
    keys = list(grid)
    return [DynamicRule(vol_threshold=vol_threshold, **dict(zip(keys, v)))
            for v in itertools.product(*grid.values())]


def m6_params(rule: DynamicRule, smile: Smile, ratchet: bool = False, **kw) -> HedgeParams:
    return HedgeParams(model="M5", smile=smile, rule=rule, ratchet=ratchet, **kw)
