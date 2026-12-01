import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

from config import Config, save_plot
from payoffs import PAYOFFS, geo_exact_t0, geo_mean
from mc import mc_convergence, plot_mc_convergence, mc_price
from nets import Model, VanillaMDBSDE, ExtendedMDBSDE, ShortcutMDBSDE
from training import train, make_eval_set, make_means, z_paths, z_error


MERGED = {"vanilla": VanillaMDBSDE, "extended": ExtendedMDBSDE, "shortcut": ShortcutMDBSDE}
NET_TYPES = ["A", "B", "C", *MERGED]        # the whole arsenal


def build_model(cfg, net_type, h, payoff):
    """
    builds any net from the arsenal
    A, B, C: one subnet per time step, net C gets the payoff scaled by K as an extra input
    vanilla, extended, shortcut: one merged Z-net shared over time, driver f(y) = -r y
    """
    width = cfg.d + 10
    if net_type in MERGED:
        f = lambda y: -cfg.r * y
        g = lambda x: payoff(x, cfg.K)
        stats = make_means(cfg, payoff)
        return MERGED[net_type](cfg, f, g, stats, width, n_hidden=h)
    g_fn = (lambda x: payoff(x, cfg.K) / cfg.K) if net_type == "C" else None
    return Model(cfg, net_type, width=width, h=h, g_fn=g_fn)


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
    paths = [1000, 10_000, 100_000, 1_000_000]
    est, err = mc_convergence(cfg, PAYOFFS[payoff_name], paths)
    if payoff_name == "geo":
        print(f"exact: u = {geo_exact_t0(cfg)[0]}")
    plot_mc_convergence(paths, est, err)


def run_overview(cfg, n_iter, h, net_types=("A", "B", "C"),
                 steps=(5, 15, 19), eval_every=100):
    """
    Trains the given nets on the geometric basket with the same seed and plots in one figure
    top row shows Z (mean over assets) vs G at a few time steps, one panel per net
    bottom row shows relative error on Y0 and relative err. on Z0
    and the mean relative Z error over all time steps.
    """
    payoff = PAYOFFS["geo"]
    eval_set = make_eval_set(cfg)
    y0_ref, z0_ref = geo_exact_t0(cfg)
    z0_ref = z0_ref.numpy()
    ncols = max(3, len(net_types))

    fig, axs = plt.subplots(2, ncols, figsize=(5 * ncols, 8), squeeze=False)
    for k, net_type in enumerate(net_types):
        torch.manual_seed(0)
        np.random.seed(0)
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
    save_plot("overview")
    plt.show()
    plt.close(fig)


def run_test(cfg, net_type, n_iter, h, payoff_name="geo", steps=(5, 15, 19), eval_every=100):
    """
    Trains a single net from the arsenal on the chosen payoff and plots
    top left:     Z vs basket at a few steps (with exact Z for geo)
    top right:    training loss
    bottom left:  Y0 during training against the reference (exact for geo, MC for aon)
    bottom right: geo: relative Z error per time step, aon: Y_T vs payoff on the test paths
    """
    payoff = PAYOFFS[payoff_name]
    exact = payoff_name == "geo"
    eval_set = make_eval_set(cfg, exact=exact)
    if exact:
        y0_ref, ref_label = geo_exact_t0(cfg)[0], "exact"
    else:
        y0_ref, _ = mc_price(cfg, 1_000_000, payoff)
        ref_label = "MC, 1e6 paths"

    torch.manual_seed(0)
    np.random.seed(0)
    model = build_model(cfg, net_type, h, payoff)
    hist = train(model, cfg, payoff, n_iter=n_iter,
                 eval_set=eval_set if exact else None, eval_every=eval_every)

    fig, axs = plt.subplots(2, 2, figsize=(12, 9))

    plot_z_vs_basket(axs[0, 0], model, cfg, eval_set, steps, payoff_name)
    axs[0, 0].set_title(f"Net {net_type}: Z vs basket")

    axs[0, 1].semilogy(hist["loss"], lw=0.8)
    axs[0, 1].set_title("Training loss")
    axs[0, 1].set_xlabel("iteration")

    axs[1, 0].plot(hist["y0"], lw=0.8, label="Y0 network")
    axs[1, 0].axhline(y0_ref, color="k", ls="--", lw=1, label=ref_label)
    axs[1, 0].set_title("Y0 during training")
    axs[1, 0].set_xlabel("iteration")
    axs[1, 0].legend()

    y0_rel = abs(hist["y0"][-1] - y0_ref) / abs(y0_ref)
    if exact:
        rel = z_error(model, cfg, eval_set)["rel"]
        axs[1, 1].semilogy(np.arange(cfg.N), rel, "o-", ms=3)
        axs[1, 1].set_title("Relative Z error per time step")
        axs[1, 1].set_xlabel("time step n")
        print(f"{net_type} ({payoff_name}): Y0 = {hist['y0'][-1]:.4f}, ref = {y0_ref:.4f}, "
              f"Y0 rel err = {y0_rel:.2e}, mean Z rel err = {rel.mean():.3f}")
    else:
        X = eval_set["X"]
        model.eval()
        with torch.no_grad():
            Y_T = model(X, eval_set["dW"])
        model.train()
        B_T = basket(X[:, -1], payoff_name)
        axs[1, 1].scatter(B_T[:2000], Y_T[:2000], s=4, alpha=0.4, label="Y_T network")
        idx = torch.argsort(B_T)
        axs[1, 1].plot(B_T[idx], payoff(X[idx, -1], cfg.K), "k", lw=1, label="payoff g")
        axs[1, 1].set_title("Terminal Y vs payoff on test paths")
        axs[1, 1].set_xlabel("arithmetic mean B at T")
        axs[1, 1].legend()
        print(f"{net_type} ({payoff_name}): Y0 = {hist['y0'][-1]:.4f}, ref = {y0_ref:.4f}, "
              f"Y0 rel err = {y0_rel:.2e}")

    fig.tight_layout()
    save_plot(f"test_{net_type}_{payoff_name}")
    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parts", nargs="+", choices=["mc", "overview", "test"])
    parser.add_argument("--payoff", choices=["aon", "geo"], default="aon")
    parser.add_argument("--d", type=int, default=10)
    parser.add_argument("--K", type=float, default=100.0)
    parser.add_argument("--n_iter", type=int, default=1000)
    parser.add_argument("--h", type=int, default=2)
    parser.add_argument("--nets", nargs="+", choices=NET_TYPES, default=["A", "B", "C"],
                        help="nets compared in overview")
    parser.add_argument("--net", choices=NET_TYPES, default="shortcut",
                        help="net trained in test")
    args = parser.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    cfg = Config(d=args.d, K=args.K)

    if "overview" in args.parts:
        run_overview(cfg, args.n_iter, args.h, net_types=args.nets)

    if "test" in args.parts:
        run_test(cfg, args.net, args.n_iter, args.h, payoff_name=args.payoff)

    if "mc" in args.parts:
        run_mc(cfg, args.payoff)
