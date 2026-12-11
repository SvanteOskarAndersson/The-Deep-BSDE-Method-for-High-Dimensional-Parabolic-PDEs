import argparse
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from dataclasses import replace

from config import Config, save_plot, save_json, load_json
from payoffs import PAYOFFS, geo_exact_t0, geo_mean
from mc import mc_convergence, plot_mc_convergence
from nets import Model, VanillaMDBSDE, ExtendedMDBSDE, ShortcutMDBSDE
from training import train, make_eval_set, make_means, z_paths, z_error, eval_loss, V
from drivers import make_driver
from reference import reference


MERGED = {"D": VanillaMDBSDE, "E": ExtendedMDBSDE, "F": ShortcutMDBSDE}   # D vanilla, E extended, F shortcut
NET_TYPES = ["A", "B", "C", *MERGED]        # the whole arsenal

HP_DIR = Path(__file__).parent / "hyperparameters"     # random search results, see search.py


def default_params(h, M, lr_nets=1e-2, lr_y0=1.0, lr_z0=1.0, width=None):
    """
    one set of hyperparameters shared by all nets, used when no tuned ones are given.
    defaults are the hand-picked values, set them with --lr_nets --lr_y0 --lr_z0 --width (width None = d + 10)
    """
    return {"lr_nets": lr_nets, "lr_y0": lr_y0, "lr_z0": lr_z0, "M": M, "h": h, "width": width}


def load_best_params(net, payoff_name, driver, n_iter):
    """
    the best hyperparameters of the random search for this net, read from
    hyperparameters/tuned_<net>_<payoff>_<driver>_it<n_iter>.json, which holds {"net": ..., "params": {...}}.
    A full search output from results/ (results sorted best first) also works if copied in as is.
    """
    path = HP_DIR / f"tuned_{net}_{payoff_name}_{driver}_it{n_iter}.json"
    if not path.exists():
        raise FileNotFoundError(f"no random search result for net {net}: {path}\n"
                                "check --payoff, --driver and --n_iter, they must match the search")
    data = load_json(path)
    return data["params"] if "params" in data else data["results"][0]["params"]


def build_and_train(cfg, net, payoff, p, n_iter, eval_set=None, eval_every=100):
    """builds net and trains it with the hyperparameters in p (lr_nets, lr_y0, lr_z0, M, h, width)"""
    model = build_model(cfg, net, p["h"], payoff, width=p["width"])
    hist = train(model, cfg, payoff, n_iter=n_iter, M=p["M"],
                 lr_y0=p["lr_y0"], lr_z0=p["lr_z0"], lr_nets=p["lr_nets"],
                 eval_set=eval_set, eval_every=eval_every)
    return model, hist


def build_model(cfg, net_type, h, payoff, width = None):
    """
    builds any net from the arsenal
    A, B, C: one subnet per time step, net C gets the payoff scaled by K as an extra input
    D (vanilla), E (extended), F (shortcut): one merged Z-net shared over time
    all nets use the same driver f from cfg.driver (drivers.py)
    """
    if width is None:
        width = cfg.d + 10
        
    f = make_driver(cfg)
    if net_type in MERGED:
        g = lambda x: payoff(x, cfg.K)
        stats = make_means(cfg, payoff)
        return MERGED[net_type](cfg, f, g, stats, width, n_hidden=h).to(cfg.device)
    g_fn = (lambda x: payoff(x, cfg.K) / cfg.K) if net_type == "C" else None
    return Model(cfg, net_type, width=width, h=h, f=f, g_fn=g_fn).to(cfg.device)


def basket(x, payoff_name):
    """the basket the payoff is written on: geometric mean for geo, arithmetic mean for aon"""
    return geo_mean(x) if payoff_name == "geo" else x.mean(-1)


def plot_z_vs_basket(ax, model, cfg, eval_set, steps, payoff_name="geo"):
    """learned Z (mean over assets) vs the basket at the given steps, exact Z as lines if available"""
    X, Z_ex = eval_set["X"], eval_set["Z_ex"]
    Z_net = z_paths(model, X, eval_set["dW"]).mean(-1)          # (M, N)
    for s in steps:
        B = basket(X[:, s], payoff_name)
        if Z_ex is not None:
            idx = torch.argsort(B)
            line, = ax.plot(B[idx], Z_ex[idx, s, 0], lw=2, label=f"exact, n={s}")
            color = line.get_color()
        else:
            color = None
        ax.scatter(B[:1000], Z_net[:1000, s], s=4, alpha=0.4, color=color,
                   label=None if Z_ex is not None else f"network, n={s}")
    ax.axvline(cfg.K, color="grey", lw=0.8)
    ax.set_xlabel("geometric mean G" if payoff_name == "geo" else "arithmetic mean B")
    ax.set_ylabel("Z, mean over assets")
    ax.legend()


def run_mc(cfg, payoff_name):
    if cfg.driver != "linear":
        print("note: plain MC ignores the driver, the prices below are risk free (no default)")
    paths = [1000, 10_000, 100_000, 1_000_000]
    est, err = mc_convergence(cfg, PAYOFFS[payoff_name], paths)
    if payoff_name == "geo":
        print(f"exact: u = {geo_exact_t0(cfg)[0]}")
    plot_mc_convergence(paths, est, err)

def run_zsteps(cfg, net_type, n_iter, h, Ns=(20, 40, 60)):
    payoff = PAYOFFS["geo"]
    fig, ax = plt.subplots(figsize=(7, 5))
    for n in Ns:
        cfg_n = replace(cfg, N=n)
        ref = reference(cfg_n, "geo", make_driver(cfg_n))
        eval_set = make_eval_set(cfg_n, z_fn=ref["z_fn"])
        torch.manual_seed(0)
        np.random.seed(0)
        model = build_model(cfg_n, net_type, h, payoff)
        hist = train(model, cfg_n, payoff, n_iter=n_iter, eval_set=None)
        rel = z_error(model, cfg_n, eval_set=eval_set)["rel"]
        y0_ref = ref["y0"]
        y0_rel = abs(hist["y0"][-1] - y0_ref) / abs(y0_ref)
        ax.semilogy(np.arange(cfg_n.N) * cfg_n.dt, rel, "o-", ms=3, label=f"N = {n}")
        print(f"y0 ref: {y0_ref},  n = {n},  rel mean = {rel.mean()}")
        print(f"y0 rel: {y0_rel}")
    ax.set_xlabel("time t")
    ax.set_ylabel("relative error")
    ax.legend()
    save_plot(f"zsteps_{net_type}")
    plt.show()
    plt.close()

def run_overview(cfg, n_iter, h, net_types=("A", "B", "C"),
                 steps=None, eval_every=100):
    """
    Trains the given nets on the geometric basket with the same seed and plots in one figure
    top row shows Z (mean over assets) vs G at a few time steps (default cfg.plot_steps), one panel per net
    bottom row shows relative error on Y0 and relative err. on Z0
    and the mean relative Z error over all time steps.
    """
    
    steps = cfg.plot_steps if steps is None else steps
    payoff = PAYOFFS["geo"]
    ref = reference(cfg, "geo", make_driver(cfg))
    if ref["z_fn"] is None:
        raise NotImplementedError(f"overview needs a reference Z, none available for driver '{cfg.driver}' "
                                  "with value dependent Q (finite difference reference not added yet)")
    eval_set = make_eval_set(cfg, z_fn=ref["z_fn"])
    y0_ref = ref["y0"]
    z0_ref = ref["z_fn"](0.0, torch.tensor(cfg.S0, dtype=torch.float32).unsqueeze(0))[0].numpy()
    ncols = max(3, len(net_types))

    fig, axs = plt.subplots(2, ncols, figsize=(5 * ncols, 8), squeeze=False)
    for k, net_type in enumerate(net_types):
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        model = build_model(cfg, net_type, h, payoff)
        hist = train(model, cfg, payoff, n_iter=n_iter, eval_set=eval_set, eval_every=eval_every)

        # top row: learned Z vs exact Z
        plot_z_vs_basket(axs[0, k], model, cfg, eval_set, steps)
        axs[0, k].set_title(f"Net {net_type}: lines = exact, dots = network")

        # bottom row: errors during training
        it = np.arange(n_iter)
        y0_rel = np.abs(hist["y0"] - y0_ref) / abs(y0_ref)                     # eq. (35)
        z0_rel = ((hist["z0"] - z0_ref) ** 2).sum(-1) / (z0_ref ** 2).sum()    # eq. (36)
        c = f"C{(k + len(steps)) % 10}"          # different from the step colours in the top row
        axs[1, 0].semilogy(it, y0_rel, lw=0.8, color=c, label=net_type)
        axs[1, 1].semilogy(it, z0_rel, lw=0.8, color=c, label=net_type)
        axs[1, 2].semilogy(hist["z_err_it"], hist["z_err"], "o-", ms=3, color=c, label=net_type)

        print(f"{net_type}: Y0 rel err = {y0_rel[-1]:.2e}, Z0 rel err = {z0_rel[-1]:.2e}, "
              f"mean Z rel err = {hist['z_err'][-1]:.3f}")

    for ax in axs[0, len(net_types):]:
        ax.axis("off")
    for ax in axs[1, 3:]:
        ax.axis("off")
    for ax, title in zip(axs[1], ["Relative error on Y0",
                                  "Relative error on Z0",
                                  "Mean relative Z error over all time steps"]):
        ax.set_title(title)
        ax.set_xlabel("iteration")
        ax.legend()
    fig.tight_layout()
    save_plot(f"overview_{cfg.driver}")
    plt.show()
    plt.close(fig)


def run_test(cfg, net_type, n_iter, h, payoff_name="geo", steps=None, eval_every=100,
             M=256, lr_y0=1.0, lr_z0=1.0, lr_nets=1e-2):
    """
    Trains a single net from the arsenal on the chosen payoff, saves every statistic and
    all plot data to results/test_<net>_<payoff>.json and plots it with plot_test:
    top left:     Z vs basket at a few steps (default cfg.plot_steps, with exact Z for geo)
    top right:    training loss
    bottom left:  Y0 during training against the reference if there is one (exact for geo, MC for aon)
    bottom right: with reference Z: relative Z error per time step, else Y_T vs payoff on the test paths
    """

    steps = cfg.plot_steps if steps is None else steps
    payoff = PAYOFFS[payoff_name]
    ref = reference(cfg, payoff_name, make_driver(cfg))
    y0_ref, ref_label = ref["y0"], ref["label"]
    exact = ref["z_fn"] is not None
    eval_set = make_eval_set(cfg, z_fn=ref["z_fn"])
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    model = build_model(cfg, net_type, h, payoff)

    t_start = time.perf_counter()
    hist = train(model, cfg, payoff, n_iter=n_iter, M=M, lr_y0=lr_y0, lr_z0=lr_z0, lr_nets=lr_nets,
                 eval_set=eval_set if exact else None, eval_every=eval_every)
    wall = time.perf_counter() - t_start

    # everything the plots need, evaluated on the fixed test paths
    X, dW, Z_ex = eval_set["X"], eval_set["dW"], eval_set["Z_ex"]
    Z_net = z_paths(model, X, dW).mean(-1)                      # (M_eval, N)
    model.eval()
    with torch.no_grad():
        Y_T = model(X, dW)
    model.train()
    rel = z_error(model, cfg, eval_set)["rel"] if exact else None
    y0_rel = None if y0_ref is None else abs(hist["y0"][-1] - y0_ref) / abs(y0_ref)

    data = {
        "model": net_type,
        "payoff": payoff_name,
        "driver": cfg.driver,                                   # driver parameters are in config
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "hyperparameters": {
            "config": {**asdict(cfg), "dt": cfg.dt},
            "n_iter": n_iter, "h": h, "width": cfg.d + 10, "batch_size": M,
            "lr_y0": lr_y0, "lr_z0": lr_z0, "lr_nets": lr_nets,
            "lr_milestones": [int(0.5 * n_iter), int(0.75 * n_iter)], "lr_gamma": 0.1,
            "seed": cfg.seed, "eval_every": eval_every, "eval_paths": len(X),
            "n_params": sum(p.numel() for p in model.parameters()),
        },
        "timing": {
            "train_wall_s": wall,                               # full train() call
            "eval_wall_s": hist["eval_time"],                   # periodic Z evaluation inside train()
            "train_wall_excl_eval_s": wall - hist["eval_time"],
        },
        "reference": {"y0": y0_ref, "label": ref_label},
        "results": {
            "y0": hist["y0"][-1], "y0_rel_err": y0_rel, "z0": hist["z0"][-1],
            "z_rel_per_step": rel, "z_rel_mean": None if rel is None else rel.mean(),
            "final_loss": hist["loss"][-1],
        },
        "history": {k: hist[k] for k in ("loss", "y0", "z0", "z_err_it", "z_err")},
        "plot_data": {
            "K": cfg.K,
            "basket_label": "geometric mean G" if payoff_name == "geo" else "arithmetic mean B",
            "z_vs_basket": [{"step": s,
                             "basket": basket(X[:, s], payoff_name),
                             "z_net": Z_net[:, s],
                             "z_exact": None if Z_ex is None else Z_ex[:, s, 0]} for s in steps],
            "terminal": {"basket_T": basket(X[:, -1], payoff_name),
                         "y_T": Y_T,
                         "payoff": payoff(X[:, -1], cfg.K)},
        },
    }

    name = f"test_{net_type}_{payoff_name}_{cfg.driver}_s{cfg.seed}"
    path = save_json(data, name)
    msg = f"{net_type} ({payoff_name}, {cfg.driver}): Y0 = {hist['y0'][-1]:.4f}"
    if y0_ref is not None:
        msg += f", ref = {y0_ref:.4f}, Y0 rel err = {y0_rel:.2e}"
    if exact:
        msg += f", mean Z rel err = {rel.mean():.3f}"
    print(msg + f", train time = {wall:.1f} s ({wall - hist['eval_time']:.1f} s excl. eval)")
    print(f"saved {path}")

    fig = plot_test(data)
    save_plot(name)
    plt.show()
    plt.close(fig)
    return data


def plot_test(data):
    """
    makes the test figure purely from the saved data (the dict from run_test or a loaded json),
    offline use: plot_test(load_json("results/test_F_geo.json"))
    """
    pd, hist = data["plot_data"], data["history"]
    fig, axs = plt.subplots(2, 2, figsize=(12, 9))

    ax = axs[0, 0]
    for entry in pd["z_vs_basket"]:
        B, z_net = np.asarray(entry["basket"]), np.asarray(entry["z_net"])
        color = None
        if entry["z_exact"] is not None:
            idx = np.argsort(B)
            line, = ax.plot(B[idx], np.asarray(entry["z_exact"])[idx], lw=2,
                            label=f"exact, n={entry['step']}")
            color = line.get_color()
        ax.scatter(B[:1000], z_net[:1000], s=4, alpha=0.4, color=color,
                   label=None if entry["z_exact"] is not None else f"network, n={entry['step']}")
    ax.axvline(pd["K"], color="grey", lw=0.8)
    ax.set_xlabel(pd["basket_label"])
    ax.set_ylabel("Z, mean over assets")
    ax.set_title(f"Net {data['model']}: Z vs basket")
    ax.legend()

    axs[0, 1].semilogy(hist["loss"], lw=0.8)
    axs[0, 1].set_title("Training loss")
    axs[0, 1].set_xlabel("iteration")

    axs[1, 0].plot(hist["y0"], lw=0.8, label="Y0 network")
    if data["reference"]["y0"] is not None:
        axs[1, 0].axhline(data["reference"]["y0"], color="k", ls="--", lw=1, label=data["reference"]["label"])
    axs[1, 0].set_title("Y0 during training")
    axs[1, 0].set_xlabel("iteration")
    axs[1, 0].legend()

    rel = data["results"]["z_rel_per_step"]
    if rel is not None:
        axs[1, 1].semilogy(np.arange(len(rel)), rel, "o-", ms=3)
        axs[1, 1].set_title("Relative Z error per time step")
        axs[1, 1].set_xlabel("time step n")
    else:
        term = pd["terminal"]
        B_T, Y_T, g = (np.asarray(term[k]) for k in ("basket_T", "y_T", "payoff"))
        axs[1, 1].scatter(B_T[:2000], Y_T[:2000], s=4, alpha=0.4, label="Y_T network")
        idx = np.argsort(B_T)
        axs[1, 1].plot(B_T[idx], g[idx], "k", lw=1, label="payoff g")
        axs[1, 1].set_title("Terminal Y vs payoff on test paths")
        axs[1, 1].set_xlabel(f"{pd['basket_label']} at T")
        axs[1, 1].legend()

    fig.tight_layout()
    return fig


def run_dt(cfg, net_type, n_iter, h, payoff_name="geo", eval_every=500,
           M=256, lr_y0=1.0, lr_z0=1.0, lr_nets=1e-2):
    """
    Trains the same net with N and 2N time steps (same seed and hyperparameters) and compares
    loss_var = test loss / Var(g) on the fixed test paths, evaluated every eval_every iterations:
    left:   loss_var for N steps
    middle: loss_var for 2N steps
    right:  quotient loss_var(N) / loss_var(2N) at each evaluation point
    saves the histories to results/dt_<net>_<payoff>_<driver>_N<N>_s<seed>.json
    """
    payoff = PAYOFFS[payoff_name]
    runs = {}
    for n in (cfg.N, 2 * cfg.N):
        cfg_n = replace(cfg, N=n)
        ref = reference(cfg_n, payoff_name, make_driver(cfg_n))
        eval_set = make_eval_set(cfg_n, M=100_000, z_fn=ref["z_fn"])
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        model = build_model(cfg_n, net_type, h, payoff)
        t_start = time.perf_counter()
        hist = train(model, cfg_n, payoff, n_iter=n_iter, M=M, lr_y0=lr_y0, lr_z0=lr_z0,
                     lr_nets=lr_nets, eval_set=eval_set, eval_every=eval_every)
        wall = time.perf_counter() - t_start
        runs[n] = {"it": hist["z_err_it"], "loss_var": hist["loss_var"], "test_loss": hist["test_loss"],
                   "var": hist["var"], "y0": hist["y0"][-1], "train_wall_s": wall}
        print(f"N = {n}: final loss_var = {hist['loss_var'][-1]:.3e}, Y0 = {hist['y0'][-1]:.4f}, "
              f"train time = {wall:.1f} s")

    N1, N2 = cfg.N, 2 * cfg.N
    it = runs[N1]["it"]                       # same n_iter and eval_every -> same evaluation points
    quot = runs[N1]["loss_var"] / runs[N2]["loss_var"]
    print(f"final quotient loss_var(N={N1}) / loss_var(N={N2}) = {quot[-1]:.3f}")

    data = {
        "model": net_type, "payoff": payoff_name, "driver": cfg.driver,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "hyperparameters": {"config": asdict(cfg), "n_iter": n_iter, "h": h, "batch_size": M,
                            "lr_y0": lr_y0, "lr_z0": lr_z0, "lr_nets": lr_nets,
                            "seed": cfg.seed, "eval_every": eval_every},
        "runs": {f"N{n}": r for n, r in runs.items()},
        "quotient": quot,
    }
    name = f"dt_{net_type}_{payoff_name}_{cfg.driver}_N{N1}_s{cfg.seed}"
    print(f"saved {save_json(data, name)}")

    fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, n, c in ((axs[0], N1, "C0"), (axs[1], N2, "C1")):
        ax.semilogy(it, runs[n]["loss_var"], "o-", ms=3, color=c)
        ax.set_title(f"Test loss / Var(g), N = {n}")
    axs[2].plot(it, quot, "o-", ms=3, color="C2")
    axs[2].axhline(1.0, color="grey", lw=0.8, ls="--")
    axs[2].set_title(f"loss_var(N={N1}) / loss_var(N={N2})")
    for ax in axs:
        ax.set_xlabel("iteration")
    fig.suptitle(f"Net {net_type}, {payoff_name}, {cfg.driver}")
    fig.tight_layout()
    save_plot(name)
    plt.show()
    plt.close(fig)
    return data

def run_time(cfg, net_types, n_iter, h, payoff_name="geo", eval_every=100, M=256, params=None,
             lr_nets=1e-2, lr_y0=1.0, lr_z0=1.0, width=None):
    """
    trains each net in net_types and records test loss and R = loss / Var(g) against training time
    (evaluation time excluded) and iterations, evaluated every eval_every iterations. Plots
    loss vs time, R vs time and loss vs iterations with one curve per net, and saves everything to
    results/time_<nets>_<payoff>_<driver>_it<n_iter>_<M<M> or tuned>_s<seed>.json
    params: dict net -> hyperparameters (from load_best_params), None = default_params(h, M, lr_nets, lr_y0, lr_z0, width) for all nets
    """
    tuned = params is not None
    if not tuned:
        params = {net: default_params(h, M, lr_nets, lr_y0, lr_z0, width) for net in net_types}
    payoff = PAYOFFS[payoff_name]
    eval_set = make_eval_set(cfg)
    results = {}
    for net in net_types:
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        model, hist = build_and_train(cfg, net, payoff, params[net], n_iter,
                                      eval_set=eval_set, eval_every=eval_every)
        results[net] = {'time': hist['train_time'],
                        'loss': hist['test_loss'],
                        'R': hist['loss_var'],
                        'it': hist['z_err_it'],                     # iteration of each point
                        'y0': float(hist['y0'][-1]),
                        'n_params': sum(p.numel() for p in model.parameters()),
                        'params': params[net]}
        print(f"{net}: final loss = {hist['test_loss'][-1]:.3f}, final R = {hist['loss_var'][-1]:.4f}, "
              f"train time = {hist['train_time'][-1]:.1f} s")

    # one name for the json and the plots, so runs with different settings don't overwrite each other
    tag = "tuned" if tuned else f"M{M}"
    suffix = f"{''.join(net_types)}_{payoff_name}_{cfg.driver}_it{n_iter}_{tag}_s{cfg.seed}"

    data = {
        "models": list(net_types),
        "payoff": payoff_name,
        "driver": cfg.driver,                                   # driver parameters are in config
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "hyperparameters": {"config": asdict(cfg), "n_iter": n_iter, "tuned": tuned,
                            "per_net": params,                  # lr_nets, lr_y0, lr_z0, M, h, width per net
                            "seed": cfg.seed, "eval_every": eval_every,
                            "eval_paths": len(eval_set["X"])},
        "var": float(hist["var"]),                              # Var(g) on the test paths, same for all nets
        "results": results,
    }
    print(f"saved {save_json(data, f'time_{suffix}')}")

    # three figures, same layout, one curve per net:
    # (x key, y key, x label, y label, file name)
    figures = [("time", "loss", "training time [s]", "test loss", "time_loss"),
               ("time", "R", "training time [s]", "R = loss / Var(g)", "time_R"),
               ("it", "loss", "iteration", "test loss", "iter_loss")]
    setting = "tuned hyperparameters" if tuned else f"M = {M}"
    for xkey, ykey, xlabel, ylabel, name in figures:
        fig, ax = plt.subplots(figsize=(7, 5))
        for net, res in results.items():
            ax.semilogy(res[xkey], res[ykey], "o-", ms=3, label=f"Net {net}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} vs {xlabel.split(' [')[0]}, {payoff_name}, {cfg.driver}, {setting}")
        ax.legend()
        fig.tight_layout()
        save_plot(f"{name}_{suffix}")
        plt.show()
        plt.close(fig)

    return results


def run_y0N(cfg, net_types, n_iter, h, payoff_name="geo", Ns=(20, 40, 80, 160), M=256, seeds=(0, 1, 2),
            lr_nets=1e-2, lr_y0=1.0, lr_z0=1.0, width=None,
            n_test=100_000, params=None):
    """
    trains each net in net_types for every number of time steps in Ns
    and plots the learned Y0 against Nn to shows if Y0 stabilises as the time grid is refined.
    Uses mean over seeds.
    Y0 of one run is the y0 at the last iteration
    saves to results/y0N_<nets>_<payoff>_<driver>_it<n_iter>_M<M>_seeds<n_seeds>.json
    also plots R = test loss / Var(g) against N, measured after training on n_test unseen
    test paths (the same paths for every net and seed), saved as RN_<same suffix>
    params: dict net -> hyperparameters (from load_best_params), None = default_params(h, M, lr_nets, lr_y0, lr_z0, width) for all nets
    """
    tuned = params is not None
    if not tuned:
        params = {net: default_params(h, M, lr_nets, lr_y0, lr_z0, width) for net in net_types}
    payoff = PAYOFFS[payoff_name]
    ref = reference(cfg, payoff_name, make_driver(cfg))

    # one test set per N, built once and shared by every net and seed (n_test paths each)
    eval_sets, var_N = {}, {}
    for n in Ns:
        cfg_n = replace(cfg, N=n)
        eval_sets[n] = make_eval_set(cfg_n, M=n_test)
        var_N[n] = V(payoff, eval_sets[n]["X"], cfg_n)    # Var(g) on the test paths

    results_y0, results_R = {}, {}
    for net in net_types:
        y0_all, R_all = [], []
        for n in Ns:
            y0_seeds, R_seeds = [], []
            for seed in seeds:
                cfg_n = replace(cfg, N=n, seed=seed)
                torch.manual_seed(seed)
                np.random.seed(seed)
                t_start = time.perf_counter()
                model, hist = build_and_train(cfg_n, net, payoff, params[net], n_iter)
                train_s = time.perf_counter() - t_start
                y0 = float(hist["y0"][-1])
                R = eval_loss(model, cfg_n, payoff, eval_sets[n]) / var_N[n]
                y0_seeds.append(y0)
                R_seeds.append(R)
                print(f"{net}, N = {n:4d}, seed {seed}: Y0 = {y0:.4f}, R = {R:.4f}, "
                      f"train time = {train_s:.1f} s")
            y0_all.append(y0_seeds)
            R_all.append(R_seeds)
        y0_all, R_all = np.array(y0_all), np.array(R_all)    # shape (len(Ns), len(seeds))
        results_y0[net] = {"mean": y0_all.mean(axis=1),
                           "std": y0_all.std(axis=1, ddof=1),     # sample std over the seeds
                           "all": y0_all}
        results_R[net] = {"mean": R_all.mean(axis=1),
                          "std": R_all.std(axis=1, ddof=1),
                          "all": R_all}
        print(f"{net}: mean Y0 per N = {np.round(results_y0[net]['mean'], 4)}, "
              f"std = {np.round(results_y0[net]['std'], 4)}")
        print(f"{net}: mean R  per N = {np.round(results_R[net]['mean'], 4)}, "
              f"std = {np.round(results_R[net]['std'], 4)}")

    tag = "tuned" if tuned else f"M{M}"
    suffix = f"{''.join(net_types)}_{payoff_name}_{cfg.driver}_it{n_iter}_{tag}_seeds{len(seeds)}"
    hyperparameters = {"config": asdict(cfg), "n_iter": n_iter, "tuned": tuned,
                       "per_net": params,                 # lr_nets, lr_y0, lr_z0, M, h, width per net
                       "seeds": list(seeds)}

    # one json and one plot per quantity
    data_y0 = {
        "models": list(net_types),
        "payoff": payoff_name,
        "driver": cfg.driver,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "hyperparameters": {**hyperparameters, "y0": "value at last iteration"},
        "Ns": list(Ns),
        "reference": {"y0": ref["y0"], "label": ref["label"]},
        "results": results_y0,
    }
    data_R = {
        "models": list(net_types),
        "payoff": payoff_name,
        "driver": cfg.driver,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "hyperparameters": {**hyperparameters, "R": "test loss / Var(g) after training",
                            "test_paths": n_test},
        "Ns": list(Ns),
        "var": [var_N[n] for n in Ns],                    # Var(g) on the test paths for each N
        "results": results_R,
    }
    print(f"saved {save_json(data_y0, f'y0N_{suffix}')}")
    print(f"saved {save_json(data_R, f'RN_{suffix}')}")

    plots = [(results_y0, "Y0 (mean $\\pm$ std over seeds)", "Y0", "y0N", False),
             (results_R, "R = loss / Var(g) (mean $\\pm$ std over seeds)", "R", "RN", True)]
    for results, ylabel, quantity, name, logy in plots:
        fig, ax = plt.subplots(figsize=(7, 5))
        for net, res in results.items():
            ax.errorbar(Ns, res["mean"], yerr=res["std"], fmt="o-", ms=4, capsize=3, label=f"Net {net}")
        if quantity == "Y0" and ref["y0"] is not None:
            ax.axhline(ref["y0"], color="k", ls="--", lw=1, label=f"reference ({ref['label']})")
        ax.set_xscale("log", base=2)
        ax.set_xticks(Ns)
        ax.set_xticklabels([str(n) for n in Ns])
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("number of time steps N")
        ax.set_ylabel(ylabel)
        setting = ", tuned" if tuned else ""
        ax.set_title(f"{quantity} vs number of time steps, {payoff_name}, {cfg.driver}, "
                     f"{n_iter} iterations, {len(seeds)} seeds{setting}")
        ax.legend()
        fig.tight_layout()
        save_plot(f"{name}_{suffix}")
        plt.show()
        plt.close(fig)

    return data_y0, data_R


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parts", nargs="+", choices=["mc", "overview", "test", "replot", "zsteps", "dt", "time", "y0N"])
    parser.add_argument("--eval_every", type=int, default=500, help="evaluation interval in dt")
    parser.add_argument("--json", help="results json to plot with replot")
    parser.add_argument("--payoff", choices=["aon", "geo"], default="aon")
    parser.add_argument("--d", type=int, default=10)
    parser.add_argument("--Ns", nargs="+", type=int, default=[20, 40, 60])
    parser.add_argument("--K", type=float, default=100.0)
    parser.add_argument("--N", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n_seeds", type=int, default=3, help="number of seeds in y0N, starting at --seed")
    parser.add_argument("--n_iter", type=int, default=1000)
    parser.add_argument("--M", type=int, default=256)    
    parser.add_argument("--h", type=int, default=2)
    parser.add_argument("--nets", nargs="+", choices=NET_TYPES, default=["A", "B", "C"],
                        help="nets compared in overview")
    parser.add_argument("--net", choices=NET_TYPES, default="F",
                        help="net trained in test")
    parser.add_argument("--driver", choices=["linear", "default"], default="linear",
                        help="BSDE driver: risk free or value dependent default risk")
    # default-risk parameters, defaults are taken from Config so they are only set in config.py
    parser.add_argument("--delta", type=float, default=Config.delta, help="recovery fraction (default driver)")
    parser.add_argument("--gamma_1", type=float, default=Config.gamma_1, help="intensity for y < v_1 (default driver)")
    parser.add_argument("--gamma_2", type=float, default=Config.gamma_2, help="intensity for y >= v_2 (default driver)")
    parser.add_argument("--v_1", type=float, default=Config.v_1, help="lower threshold of the Q ramp")
    parser.add_argument("--v_2", type=float, default=Config.v_2, help="upper threshold of the Q ramp")
    # where to train: the NVIDIA GPU if there is one (e.g. on Kaggle), else the cpu
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"],
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tuned", action="store_true",
                        help="time and y0N use each net's best random search hyperparameters from "
                             "hyperparameters/tuned_<net>_<payoff>_<driver>_it<n_iter>.json "
                             "(then --h, --M, --lr_nets, --lr_y0, --lr_z0 and --width are ignored)")
    # one shared set of hyperparameters for all nets in time and y0N when --tuned is not given
    parser.add_argument("--lr_nets", type=float, default=1e-2, help="learning rate of the Z-nets (time, y0N)")
    parser.add_argument("--lr_y0", type=float, default=1.0, help="learning rate of Y0 (time, y0N)")
    parser.add_argument("--lr_z0", type=float, default=1.0, help="learning rate of Z0 (time, y0N)")
    parser.add_argument("--width", type=int, default=None, help="hidden layer width, default d + 10 (time, y0N)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = Config(d=args.d, K=args.K, N=args.N, seed=args.seed,
                 driver=args.driver, delta=args.delta, gamma_1=args.gamma_1, gamma_2=args.gamma_2,
                 v_1=args.v_1, v_2=args.v_2, device=args.device)
    print(f"device: {cfg.device}")

    # tuned hyperparameters per net for time and y0N, loaded before any training so a missing file fails fast
    params = None
    shared = {"lr_nets": args.lr_nets, "lr_y0": args.lr_y0, "lr_z0": args.lr_z0, "width": args.width}
    if args.tuned and ("time" in args.parts or "y0N" in args.parts):
        params = {net: load_best_params(net, args.payoff, args.driver, args.n_iter) for net in args.nets}
        for net, p in params.items():
            print(f"tuned {net}: {p}")

    if "zsteps" in args.parts:
        run_zsteps(cfg, args.net, args.n_iter, args.h, Ns=args.Ns)

    if "time" in args.parts:
        run_time(cfg, args.nets, args.n_iter, args.h, payoff_name=args.payoff, M=args.M, eval_every=100,
                 params=params, **shared)

    if "y0N" in args.parts:
        Ns = [args.N * 2 ** k for k in range(4)]       # N, 2N, 4N, 8N
        seeds = [args.seed + j for j in range(args.n_seeds)]   # --seed, --seed + 1, ...
        run_y0N(cfg, args.nets, args.n_iter, args.h, payoff_name=args.payoff, Ns=Ns, M=args.M, seeds=seeds,
                params=params, **shared)
    
    if "overview" in args.parts:
        run_overview(cfg, args.n_iter, args.h, net_types=args.nets)

    if "test" in args.parts:
        run_test(cfg, args.net, args.n_iter, args.h, payoff_name=args.payoff)

    if "dt" in args.parts:
        run_dt(cfg, args.net, args.n_iter, args.h, payoff_name=args.payoff, eval_every=args.eval_every, M=args.M)

    if "mc" in args.parts:
        run_mc(cfg, args.payoff)

    if "replot" in args.parts:
        if args.json is None:
            parser.error("replot needs --json path/to/results.json")
        plot_test(load_json(args.json))
        plt.show()
