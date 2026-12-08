"""
BSDE drivers f(y). Every net steps the BSDE the same way:

    Y_{n+1} = Y_n - f(Y_n) dt + Z_n . dW_n

linear:  f(y) = -R y                                   (risk free, Black-Scholes)
default: f(y) = -(1 - delta) Q(y) y - R y              (Duffie-Schroder-Skiadas, value dependent default)

Q(y) is the piecewise linear default intensity of Han, Jentzen & E (PNAS 2018, eq. 10):
gamma_h for y < v_h, gamma_l for y >= v_l and linear in between.
"""
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class Driver:
    R: float
    delta: float = 0.0
    gamma_h: float = 0.0
    gamma_l: float = 0.0
    v_h: float = 60.0
    v_l: float = 80.0

    def __post_init__(self):
        if self.gamma_h < self.gamma_l:
            raise ValueError("need gamma_h >= gamma_l (default more likely at low value)")
        if self.gamma_h > self.gamma_l and not self.v_h < self.v_l:
            raise ValueError("need v_h < v_l")

    def Q(self, y):
        """default intensity, clamping the linear ramp gives exactly the three regions"""
        if self.gamma_h == self.gamma_l:
            return torch.full_like(y, self.gamma_h)
        slope = (self.gamma_h - self.gamma_l) / (self.v_h - self.v_l)
        return torch.clamp(self.gamma_h + slope * (y - self.v_h), self.gamma_l, self.gamma_h)

    def __call__(self, y):
        return -(1 - self.delta) * self.Q(y) * y - self.R * y

    @property
    def rate_bounds(self):
        """effective discount rate R + (1 - delta) Q(y) lies in this interval (for y >= 0)"""
        return (self.R + (1 - self.delta) * self.gamma_l,
                self.R + (1 - self.delta) * self.gamma_h)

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
        return Driver(R=cfg.r, delta=cfg.delta, gamma_h=cfg.gamma_h, gamma_l=cfg.gamma_l,
                      v_h=cfg.v_h, v_l=cfg.v_l)
    raise ValueError(f"unknown driver {cfg.driver}")
