import time
import numpy as np
import torch

from payoffs import sample_paths

def make_optimizer(model, lr_y0=1.0, lr_z0=1.0, lr_nets=1e-2, n_iter = 1000):
    # two different learning rates for y0 and Z
    opt = torch.optim.Adam([
        {"params": [model.y0], "lr": lr_y0},
        {"params": [model.z0], "lr": lr_z0},
        {"params": [p for name, p in model.named_parameters() if name not in ("y0", "z0")], "lr": lr_nets},
    ])
    sched = torch.optim.lr_scheduler.MultiStepLR(
        opt, milestones=[int(0.5 * n_iter), int(0.75 * n_iter)], gamma=0.1)
    return opt, sched

def V(payoff, X, cfg):
    with torch.no_grad():
        g = payoff(X[:, -1, :], cfg.K)
        return ((g - torch.mean(g)) ** 2).mean().item()

def train(model, cfg, payoff, n_iter=1000, M=256, lr_y0=1.0, lr_z0=1.0, lr_nets=1e-2, eval_set=None, eval_every=100):
    """
    Trains the chosen model with L2 loss for n_iter iterations
    if eval_set is given, the mean relative Z error is measured every eval_every iterations
    """
    loss_history = np.zeros(n_iter)
    y0_history = np.zeros(n_iter)
    opt, sched = make_optimizer(model, lr_y0, lr_z0, lr_nets, n_iter=n_iter)

    z0_history = np.zeros((n_iter, cfg.d))
    z_err_it, z_err = [], []
    test_loss = []
    eval_time = 0.0        # wall time spent on the evaluation, so it can be excluded from training time

    # payoff variance on the fixed test paths, model independent so computed once
    var_test = V(payoff, eval_set["X"], cfg) if eval_set is not None else np.nan
    train_time = []
    t_start = time.perf_counter()
    for it in range(n_iter):
        X, dW = sample_paths(cfg, M)
        y = model(X, dW)

        #l2 loss:
        loss = torch.mean((y - payoff(X[:, -1, :], cfg.K))**2)

        opt.zero_grad() #clear prev. gradient
        loss.backward() #compute new gradient
        opt.step() # update y0, z0 and the weight
        sched.step()

        loss_history[it] = loss.item()
        y0_history[it] = model.y0.item()
        z0_history[it] = model.z0.detach().cpu().numpy()

        if eval_set is not None and (it % eval_every == 0 or it == n_iter - 1):
            t_eval = time.perf_counter()
            train_time.append(t_eval - t_start - eval_time)
            z_err_it.append(it)
            if eval_set["Z_ex"] is not None:          # Z error only when a reference Z exists
                z_err.append(z_error(model, cfg, eval_set)["rel_mean"])
            test_loss.append(eval_loss(model, cfg, payoff, eval_set))
            eval_time += time.perf_counter() - t_eval

    test_loss = np.array(test_loss)
    return {"loss": loss_history, "y0": y0_history, "z0": z0_history,
            "z_err_it": np.array(z_err_it), "z_err": np.array(z_err),
            "eval_time": eval_time,
            "test_loss": test_loss,            # at the iterations in z_err_it
            "var": var_test,
            "loss_var": test_loss / var_test,
            "train_time": np.array(train_time)}


def eval_loss(model, cfg, payoff, eval_set):
    """L2 loss mean((Y_T - g(X_T))^2) on the fixed test paths"""
    X, dW = eval_set["X"], eval_set["dW"]
    model.eval()
    with torch.no_grad():
        y = model(X, dW)
        loss = torch.mean((y - payoff(X[:, -1, :], cfg.K)) ** 2).item()
    model.train()
    return loss

def sample_fixed(cfg, M, seed):
    """samples M paths with a fixed seed without disturbing the global numpy RNG"""
    state = np.random.get_state()
    np.random.seed(seed)
    X, dW = sample_paths(cfg, M)
    np.random.set_state(state)
    return X, dW


def make_eval_set(cfg, M=5000, seed=12345, z_fn=None):
    """
    builds a fixed test set that all models are evaluated against,
    with the reference Z at every time step if z_fn is given (z_fn from reference.reference).
    dW is kept since the merged nets need the Y path to evaluate Z
    """
    X, dW = sample_fixed(cfg, M, seed)
    Z_ex = None
    if z_fn is not None:
        with torch.no_grad():
            Z_ex = torch.stack([z_fn(n * cfg.dt, X[:, n, :]) for n in range(cfg.N)], dim=1)

    return {"X": X, "dW": dW, "Z_ex": Z_ex}


def make_means(cfg, payoff, M=10_000, seed=54321):
    """
    input normalisation statistics for the merged nets:
    per asset mean/std of X over paths and time n = 1..N,
    mean/std of g(X) over the same points (also used to scale Y)
    """
    X, _ = sample_fixed(cfg, M, seed)
    X = X[:, 1:]
    gs = payoff(X, cfg.K)                     # payoff acts on the last axis -> (M, N)
    return {"x_mean": X.mean((0, 1)), "x_std": X.std((0, 1)),
            "g_mean": gs.mean(), "g_std": gs.std()}


def z_paths(model, X, dW):
    """learned Z at every time step n = 0..N-1 along the given paths, shape (M, N, d)"""
    model.eval()
    with torch.no_grad():
        _, _, Z = model(X, dW, return_path=True)
    model.train()
    return Z


def z_error(model, cfg, eval_set):
    """
    relative RMS error of the learned Z against the exact Z at every time step n = 0..N-1
    (n = 0 is z0), returns the error per step and the mean over all steps
    """
    Z_net = z_paths(model, eval_set["X"], eval_set["dW"])
    Z_ex = eval_set["Z_ex"]

    diff2 = ((Z_net - Z_ex) ** 2).sum(-1).mean(0).cpu().numpy()
    ex2 = (Z_ex ** 2).sum(-1).mean(0).cpu().numpy()
    rel = np.sqrt(diff2 / ex2)

    return {"rel": rel, "rel_mean": rel.mean()}
