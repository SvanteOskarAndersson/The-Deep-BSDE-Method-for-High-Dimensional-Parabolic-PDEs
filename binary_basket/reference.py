"""
Reference solution for a (payoff, driver) pair, used for the error measurements.

Value dependent default (nonlinear driver): no reference yet (1D finite difference solve in G?).
"""
import numpy as np

from payoffs import PAYOFFS, geo_exact_t0, geo_Z
from mc import mc_price


def reference(cfg, payoff_name, driver, mc_paths=1_000_000):
    rho = driver.const_rate
    if rho is None:
        return {"y0": None, "z_fn": None, "label": None}

    def disc(t):
        return float(np.exp(-(rho - cfg.r) * (cfg.T - t)))

    if payoff_name == "geo":
        y0, _ = geo_exact_t0(cfg)
        return {"y0": disc(0.0) * y0,
                "z_fn": lambda t, x: disc(t) * geo_Z(t, x, cfg),
                "label": "exact"}

    y0, _ = mc_price(cfg, mc_paths, PAYOFFS[payoff_name])
    return {"y0": disc(0.0) * y0, "z_fn": None, "label": f"MC, {mc_paths:.0e} paths"}
