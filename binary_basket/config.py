import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

PLOT_DIR = Path(__file__).parent / "plots"
RESULTS_DIR = Path(__file__).parent / "results"


def save_plot(name):
    PLOT_DIR.mkdir(exist_ok=True)
    plt.savefig(PLOT_DIR / f"{name}.png", dpi=200, bbox_inches="tight")


def to_jsonable(obj):
    """recursively converts tensors, numpy arrays and numpy scalars to plain python for json"""
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if hasattr(obj, "detach"):                        # torch tensor
        obj = obj.detach().cpu().numpy()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def save_json(data, name):
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    with open(path, "w") as fh:
        json.dump(to_jsonable(data), fh)
    return path


def load_json(path):
    with open(path) as fh:
        return json.load(fh)


@dataclass
class Config:
    d: int = 10
    T: float = 1.0
    N: int = 20
    r: float = 0.05
    q: float = 0.0
    sigma: float = 0.2
    K: float = 100.0
    s0: float = 100.0
    seed: int = 0
    device: str = "cpu"         # where tensors and models live: "cpu", "cuda" (NVIDIA GPU) or "mps" (Apple GPU)
    # BSDE driver, "linear" (f = -r y) or "default" (value dependent default risk, see drivers.py)
    # Q(y) = gamma_1 for y < v_1, gamma_2 for y >= v_2, linear in between.
    # gamma_1 < gamma_2: Q increasing in the value (used here); swap them for Han, Jentzen & E (2018)
    # this is the only place the defaults are set, run.py and drivers.py read them from here
    driver: str = "linear"
    delta: float = 2 / 3        # recovery fraction at default
    gamma_1: float = 0.02       # default intensity at low value (y < v_1)
    gamma_2: float = 0.2        # default intensity at high value (y >= v_2)
    v_1: float = 60.0
    v_2: float = 80.0

    @property
    def dt(self):
        return self.T / self.N

    @property
    def S0(self):
        return self.s0 * np.ones(self.d)

    @property
    def plot_steps(self):
        """time steps shown in the Z plots: N/4, 3N/4 and the last step N-1 (5, 15, 19 for N = 20)"""
        return tuple(sorted({self.N // 4, 3 * self.N // 4, self.N - 1}))
