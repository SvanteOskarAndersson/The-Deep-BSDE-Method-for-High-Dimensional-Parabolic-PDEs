"""
Random search over hyperparameters for arbitrary network in binary_basket
"""

import argparse
import time
from dataclasses import asdict

import numpy as np
import torch

from config import Config, save_json
from payoffs import PAYOFFS
from training import train, make_eval_set, eval_loss
from run import build_model, NET_TYPES

# the current settings, used as a baseline to compare the search against
DEFAULT_PARAMS = {"lr_nets": 1e-2, "lr_y0": 1.0, "lr_z0": 1.0, "M": 256, "h": 2, "width": 20}

#the random search space:
SPACE = {
    "lr_nets": ("log", 1e-4, 1e-1),
    "lr_y0": ("log", 0.05, 2),
    "lr_z0": ("log", 0.05, 2),
    "M": ("choice", [64, 128, 256, 512, 1024]),
    "h": ("choice", [1, 2, 3, 4]),
    "width": ("choice", [16, 20, 32, 64, 128]),
}

def sample_params(space, rng):
    """draws one random hyperparameter configuration from space"""
    params = {}
    for name, spec in space.items():
        kind = spec[0]
        if kind == "log":
            _, lo, hi = spec
            params[name] = float(10 ** rng.uniform(np.log10(lo), np.log10(hi)))
        elif kind == "choice":
            _, values = spec
            params[name] = int(rng.choice(values))
        else:
            raise ValueError(f"unknown kind {kind} for {name}")
    return params


def run_trial(cfg, net_type, payoff_name, params, n_iter, eval_set):
    """
    trains one model with the hyperparameters in params and scores it
    by the L2 loss on the fixed test paths in eval_set
    """
    payoff = PAYOFFS[payoff_name]

    # same starting point for every trial, so only the hyperparameters differ
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    model = build_model(cfg, net_type, params["h"], payoff, width=params["width"])
    hist = train(model, cfg, payoff, n_iter=n_iter, M=params["M"],
                 lr_y0=params["lr_y0"], lr_z0=params["lr_z0"], lr_nets=params["lr_nets"],
                 eval_set=None)

    score = eval_loss(model, cfg, payoff, eval_set)
    if not np.isfinite(score):
        score = float("inf")

    return {"params": params, "score": score, "y0": float(hist["y0"][-1])}


def random_search(cfg, net_type, payoff_name, n_trials, n_iter, seed=0):
    """
    runs n_trials trials: trial 0 uses DEFAULT_PARAMS, the rest are sampled from SPACE.
    prints one line per trial, saves all results sorted by score to
    results/search_<net>_<payoff>.json and returns them
    """
    eval_set = make_eval_set(cfg, M = 20_000) # every trial is scored on theze paths
    rng = np.random.default_rng(seed)
    results = []
    best = float("inf")

    for i in range(n_trials):
        params = DEFAULT_PARAMS if i == 0 else sample_params(SPACE, rng)

        t_start = time.perf_counter()
        result = run_trial(cfg, net_type, payoff_name, params, n_iter, eval_set)
        result["trial"] = i
        result["time"] = time.perf_counter() - t_start
        results.append(result)

        best = min(best, result["score"])
        print(f"trial {i:3d}: score = {result['score']:10.3f}, best = {best:10.3f}, "
              f"y0 = {result['y0']:7.3f}, time = {result['time']:5.1f}s, {params}")

    results.sort(key=lambda r: r["score"])  # best first

    data = {
        "net": net_type,
        "payoff": payoff_name,
        "n_trials": n_trials,
        "n_iter": n_iter,
        "seed": seed,
        "config": asdict(cfg),
        "space": SPACE,
        "results": results,
    }
    path = save_json(data, f"search_{net_type}_{payoff_name}_{cfg.driver}_it{n_iter}")
    print(f"\nbest: score = {results[0]['score']:.3f}, {results[0]['params']}")
    print(f"saved to {path}")
    return results


def main():
    parser = argparse.ArgumentParser(description="random search over the hyperparameters in SPACE")
    # what to search
    parser.add_argument("--net", choices=NET_TYPES, default="vanilla")
    parser.add_argument("--payoff", choices=["aon", "geo"], default="geo")
    parser.add_argument("--n_trials", type=int, default=20, help="trial 0 is DEFAULT_PARAMS")
    parser.add_argument("--n_iter", type=int, default=1000, help="training iterations per trial")
    parser.add_argument("--search_seed", type=int, default=0, help="seed for drawing hyperparameters")
    # the problem, same names and defaults as in run.py
    parser.add_argument("--d", type=int, default=10)
    parser.add_argument("--K", type=float, default=100.0)
    parser.add_argument("--N", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0, help="seed for training in every trial")
    parser.add_argument("--driver", choices=["linear", "default"], default="linear")
    # where to train: the NVIDIA GPU if there is one (e.g. on Kaggle), else the cpu
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default=default_device)
    args = parser.parse_args()

    cfg = Config(d=args.d, K=args.K, N=args.N, seed=args.seed, driver=args.driver, device=args.device)
    print(f"device: {cfg.device}")
    random_search(cfg, args.net, args.payoff, args.n_trials, args.n_iter, seed=args.search_seed)

if __name__ == "__main__":
    main()