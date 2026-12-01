import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

from config import Config, save_plot
from payoffs import PAYOFFS, geo_exact_t0, geo_mean
from mc import mc_convergence, plot_mc_convergence
from nets import Model
from training import train, make_eval_set


def build_model(cfg, net_type, h, payoff):
    """
    builds the model, net C gets the payoff scaled by K as an extra input
    """
    g_fn = (lambda x: payoff(x, cfg.K) / cfg.K) if net_type == "C" else None
    return Model(cfg, net_type, width=cfg.d + 10, h=h, g_fn=g_fn)

def run_mc(cfg, payoff_name):
    paths = [1000, 10_000, 100_000, 1_000_000]
    est, err = mc_convergence(cfg, PAYOFFS[payoff_name], paths)
    if payoff_name == "geo":
        print(f"exact: u = {geo_exact_t0(cfg)[0]}")
    plot_mc_convergence(paths, est, err)


def run_overview(cfg, n_iter, h, net_types=("A", "B", "C"),
                 steps=(5, 15, 19), eval_every=100):
    """
    Trains A, B, C on the geometric basket with the same seed and plots in one figure
    top row shows Z (mean over assets) vs G at a few time steps
    bottom row shows relative error on Y0 and relative err. on Z0
    and the mean relative Z error over all time steps.
    """
    payoff = PAYOFFS["geo"]
    eval_set = make_eval_set(cfg)
    y0_ref, z0_ref = geo_exact_t0(cfg)
    z0_ref = z0_ref.numpy()
    net_colors = ["C3", "C4", "C5"]                # different from the step colours in the top row

    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    for k, net_type in enumerate(net_types):
        torch.manual_seed(0)
        np.random.seed(0)
        model = build_model(cfg, net_type, h, payoff)
        hist = train(model, cfg, payoff, n_iter=n_iter, eval_set=eval_set, eval_every=eval_every)

        # top row: learned Z vs exact Z
        ax = axs[0, k]
        model.eval()
        with torch.no_grad():
            for s in steps:
                X_s = eval_set["X"][:, s]
                G = geo_mean(X_s)
                Z_net = model.z_at(s, X_s).mean(-1)
                idx = torch.argsort(G)
                line, = ax.plot(G[idx], eval_set["Z_ex"][idx, s, 0], lw=2, label=f"exact, n={s}")
                ax.scatter(G[:1000], Z_net[:1000], s=4, alpha=0.4, color=line.get_color())
        model.train()
        ax.axvline(cfg.K, color="grey", lw=0.8)
        ax.set_title(f"Net {net_type}: lines = exact, dots = network")
        ax.set_xlabel("geometric mean G")
        ax.set_ylabel("Z, mean over assets")
        ax.legend()

        # bottom row: errors during training
        it = np.arange(n_iter)
        y0_rel = np.abs(hist["y0"] - y0_ref) / abs(y0_ref)                     # eq. (35)
        z0_rel = ((hist["z0"] - z0_ref) ** 2).sum(-1) / (z0_ref ** 2).sum()    # eq. (36)
        c = net_colors[k]
        axs[1, 0].semilogy(it, y0_rel, lw=0.8, color=c, label=net_type)
        axs[1, 1].semilogy(it, z0_rel, lw=0.8, color=c, label=net_type)
        axs[1, 2].semilogy(hist["z_err_it"], hist["z_err"], "o-", ms=3, color=c, label=net_type)

        print(f"{net_type}: Y0 rel err = {y0_rel[-1]:.2e}, Z0 rel err = {z0_rel[-1]:.2e}, "
              f"mean Z rel err = {hist['z_err'][-1]:.3f}")

    for ax, title in zip(axs[1], ["Relative error on Y0",
                                  "Relative error on Z0",
                                  "Mean relative Z error over all time steps"]):
        ax.set_title(title)
        ax.set_xlabel("iteration")
        ax.legend()
    fig.tight_layout()
    save_plot("overview")
    plt.show()
    plt.close(fig)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parts", nargs="+", choices=["mc", "overview"])
    parser.add_argument("--payoff", choices=["aon", "geo"], default="aon")
    parser.add_argument("--d", type=int, default=10)
    parser.add_argument("--K", type=float, default=100.0)
    parser.add_argument("--n_iter", type=int, default=1000)
    parser.add_argument("--h", type=int, default=2)
    args = parser.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    cfg = Config(d=args.d, K=args.K)

    if "overview" in args.parts:
        run_overview(cfg, args.n_iter, args.h)

    if "mc" in args.parts:
        run_mc(cfg, args.payoff)
