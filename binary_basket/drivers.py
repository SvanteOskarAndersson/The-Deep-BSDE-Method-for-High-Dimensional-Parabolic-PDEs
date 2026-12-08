"""
BSDE drivers f(y). Every net steps the BSDE the same way:

    Y_{n+1} = Y_n - f(Y_n) dt + Z_n . dW_n

linear:  f(y) = -R y                                   (risk free, Black-Scholes)
default: f(y) = -(1 - delta) Q(y) y - R y              (Duffie-Schroder-Skiadas, value dependent default)

Q(y) is a piecewise linear default intensity with two thresholds v_1 < v_2:
gamma_1 for y < v_1, gamma_2 for y >= v_2 and linear in between.

gamma_1 < gamma_2: Q increasing in the value (wrong-way risk: default more likely when the
                   claim, i.e. the issuer's liability, is worth more). Used in this project.
gamma_1 > gamma_2: Q decreasing in the value, the case in Han, Jentzen & E (PNAS 2018, eq. 10)
                   with gamma_1 = gamma^h, gamma_2 = gamma^l, v_1 = v^h, v_2 = v^l.
gamma_1 = gamma_2: constant intensity, the driver is linear with rate R + (1 - delta) gamma.
"""
from dataclasses import dataclass
from typing import Optional
import torch


@dataclass(frozen=True)
class Driver:
    R: float
    delta: float = 0.0
    gamma_1: float = 0.0
    gamma_2: float = 0.0
    v_1: Optional[float] = None     # thresholds are set in config.py, no defaults here
    v_2: Optional[float] = None

    def __post_init__(self):
        if min(self.gamma_1, self.gamma_2) < 0:
            raise ValueError("default intensities must be non-negative")
        if self.gamma_1 != self.gamma_2:
            if self.v_1 is None or self.v_2 is None or not self.v_1 < self.v_2:
                raise ValueError("need thresholds v_1 < v_2 when gamma_1 != gamma_2")

    def Q(self, y):
        """default intensity, clamping the linear ramp gives exactly the three regions (either direction)"""
        if self.gamma_1 == self.gamma_2:
            return torch.full_like(y, self.gamma_1)
        slope = (self.gamma_2 - self.gamma_1) / (self.v_2 - self.v_1)
        lo, hi = min(self.gamma_1, self.gamma_2), max(self.gamma_1, self.gamma_2)
        return torch.clamp(self.gamma_1 + slope * (y - self.v_1), lo, hi)

    def __call__(self, y):
        return -(1 - self.delta) * self.Q(y) * y - self.R * y

    @property
    def rate_bounds(self):
        """effective discount rate R + (1 - delta) Q(y) lies in this interval (for y >= 0)"""
        lo, hi = min(self.gamma_1, self.gamma_2), max(self.gamma_1, self.gamma_2)
        return (self.R + (1 - self.delta) * lo, self.R + (1 - self.delta) * hi)

    @property
    def const_rate(self):
        """the discount rate if the driver is linear, f(y) = -rate * y, else None"""
        lo, hi = self.rate_bounds
        return lo if lo == hi else None


def make_driver(cfg):
    """driver from the config, R is the risk free rate cfg.r (same r as in the asset drift)"""
    if cfg.driver == "linear":
        return Driver(R=cfg.r)
    if cfg.driver == "default":
        return Driver(R=cfg.r, delta=cfg.delta, gamma_1=cfg.gamma_1, gamma_2=cfg.gamma_2,
                      v_1=cfg.v_1, v_2=cfg.v_2)
    raise ValueError(f"unknown driver {cfg.driver}")
