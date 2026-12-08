import torch
from torch import nn
import numpy as np

def subnet(d_in, d_out, width, h, act=nn.ELU, bn=False):
    """
    Builds subnets A and B
    
    :param act: ReLU for A, ELU for B
    :param bn: True for A, False for B
    """
    layers = []
    in_size = d_in
    for _ in range(h):
        layers.append(nn.Linear(in_features=in_size, out_features=width))
        if bn:
            layers.append(nn.BatchNorm1d(width))
        layers.append(act())
        in_size = width
    layers.append(nn.Linear(in_features=width, out_features=d_out))
    return nn.Sequential(*layers)


class SubnetC(nn.Module):
    """
    builds network C, residual connections needs its own forward function, which is why a separate class is built.
    """
    def __init__(self, d_in, d_out, width, h):
        super().__init__()
        self.hidden = nn.ModuleList()
        in_size = d_in
        for _ in range(h):
            self.hidden.append(nn.Linear(in_features=in_size, out_features=width))
            in_size = width
        self.out = nn.Linear(in_features=width, out_features=d_out)
        self.act = nn.ELU()

    def forward(self, x):
        a = self.act(self.hidden[0](x))
        skip = a
        for k in range(2, len(self.hidden) + 1):
            a = self.act(self.hidden[k-1](a))
            if k % 2 == 1:
                a = a + skip
                skip = a
            elif k == len(self.hidden):
                a = a + skip
        return self.out(a)


def make_subnet(net_type, d_in, d_out, width, h):
    if net_type == "A":
        return subnet(d_in, d_out, width, h, act=nn.ReLU, bn=True)
    if net_type == "B":
        return subnet(d_in, d_out, width, h, act=nn.ELU, bn=False)
    if net_type == "C":
        return SubnetC(d_in, d_out, width, h)
    raise ValueError(f"unknown net_type {net_type}")


class Model(nn.Module):
    """
    Nets A, B, C: one subnet per time step.

    :param f: driver f(y), the BSDE step is Y_{n+1} = Y_n - f(Y_n) dt + Z_n dW_n (same as MergedBSDE)
    """
    def __init__(self, cfg, net_type, width, h, f, g_fn=None):
        super().__init__()
        self.register_buffer("log_s0", torch.log(torch.tensor(cfg.S0, dtype=torch.float32)))
        self.mu = cfg.r - cfg.q - 0.5 * cfg.sigma**2
        self.sigma = cfg.sigma
        self.z0 = torch.nn.Parameter(torch.zeros(cfg.d))
        self.y0 = torch.nn.Parameter(torch.tensor(0.0))
        self.f = f
        self.dt = cfg.dt
        self.g_fn = g_fn
        self.net_type = net_type
        d_in = cfg.d + 1 if g_fn is not None else cfg.d
        self.nets = nn.ModuleList([make_subnet(net_type, d_in, cfg.d, width, h) for _ in range(cfg.N - 1)])

    def z_at(self, step, x_n):
        t = step * self.dt
        x_in = (torch.log(x_n) - self.log_s0 - self.mu * t) / (self.sigma * np.sqrt(t))
        if self.g_fn is not None:
            x_in = torch.cat([x_in, self.g_fn(x_n).unsqueeze(-1)], dim=-1)   # g_fn gets raw prices
        return self.nets[step - 1](x_in)

    def forward(self, X, dW, return_path=False):
        Y = torch.ones(len(X), device=X.device) * self.y0
        Z = self.z0.expand(len(X), -1)
        ys, zs = [Y], [Z]
        Y = Y - self.f(Y) * self.dt + (Z * dW[:, 0, :]).sum(-1)
        ys.append(Y)
        for step in range(1, len(self.nets) + 1):
            Z = self.z_at(step, X[:, step, :])
            Y = Y - self.f(Y) * self.dt + (Z * dW[:, step, :]).sum(-1)
            ys.append(Y)
            zs.append(Z)
        if return_path:
            return Y, torch.stack(ys, 1), torch.stack(zs, 1)
        return Y


# Merged net arcitechtures

class ZNet(nn.Module):
    """Shared Z(t, x[, g(x), Y_t]) network (FC Merged)."""
    def __init__(self, d, width, T, x_mean, x_std,
                 g_mean=None, g_std=None, n_hidden=2, use_g=False, use_y=False):
        super().__init__()
        self.T, self.use_g, self.use_y = T, use_g, use_y
        if (use_g or use_y) and (g_mean is None or g_std is None):
            raise ValueError("g_mean and g_std are required when use_g or use_y is set")
        self.register_buffer("x_mean", torch.as_tensor(x_mean, dtype=torch.float32))
        self.register_buffer("x_std",  torch.as_tensor(x_std,  dtype=torch.float32))
        self.register_buffer("g_mean", torch.as_tensor(0. if g_mean is None else g_mean, dtype=torch.float32))
        self.register_buffer("g_std",  torch.as_tensor(1. if g_std  is None else g_std,  dtype=torch.float32))
        in_dim = d + 1 + int(use_g) + int(use_y)
        layers, in_size = [], in_dim
        for _ in range(n_hidden):
            layers += [nn.Linear(in_size, width), nn.ELU()]
            in_size = width
        layers.append(nn.Linear(width, d))
        self.net = nn.Sequential(*layers)

    def _features(self, t, x, g=None, y=None):
        feats = [(x - self.x_mean) / self.x_std,
                 torch.full_like(x[:, :1], 2 * t / self.T - 1)]
        if self.use_g:
            feats.append(((g - self.g_mean) / self.g_std).unsqueeze(-1))
        if self.use_y:
            feats.append(((y - self.g_mean) / self.g_std).unsqueeze(-1))
        return torch.cat(feats, dim=1)

    def forward(self, t, x, g=None, y=None):
        return self.net(self._features(t, x, g, y))

class ShortcutZNet(ZNet):
    """Z-net where the inputs (t, X, g(X), Y) are concatenated into every layer."""
    def __init__(self, d, width, T, x_mean, x_std, g_mean, g_std,
                 n_hidden=2, use_g=True, use_y=True):
        super().__init__(d, width, T, x_mean, x_std, g_mean, g_std,
                         n_hidden=n_hidden, use_g=use_g, use_y=use_y)
        del self.net                                   # replaced by the layers below
        in_dim = d + 1 + int(use_g) + int(use_y)
        self.hidden = nn.ModuleList(
            [nn.Linear(in_dim, width)] +
            [nn.Linear(width + in_dim, width) for _ in range(n_hidden - 1)]
        )
        self.out = nn.Linear(width + in_dim, d)
        self.act = nn.ELU()

    def forward(self, t, x, g=None, y=None):
        inp = self._features(t, x, g, y)
        h = self.act(self.hidden[0](inp))
        for layer in self.hidden[1:]:
            h = self.act(layer(torch.cat([h, inp], dim=1)))
        return self.out(torch.cat([h, inp], dim=1))


class MergedBSDE(nn.Module):
    """
    Base for the merged architectures: one Z-net shared over all time steps, t is an input.
    Z is the full diffusion term sigma * X * grad u, same convention as Model and geo_Z.

    :param f: driver f(y), the BSDE step is Y_{n+1} = Y_n - f(Y_n) dt + Z_n dW_n
    :param g: payoff g(x) on raw prices, (M, d) -> (M,)
    :param stats: dict with x_mean, x_std, g_mean, g_std (see training.make_means)
    """
    def __init__(self, cfg, f, g, znet):
        super().__init__()
        self.N, self.dt, self.f, self.g = cfg.N, cfg.dt, f, g
        self.y0 = nn.Parameter(torch.tensor(0.0))
        self.z0 = nn.Parameter(torch.zeros(cfg.d))
        self.znet = znet

    def forward(self, X, dW, return_path=False):
        M = X.shape[0]
        y = self.y0.expand(M)
        z = self.z0.expand(M, -1)
        ys, zs = [y], [z]
        for n in range(self.N):
            y = y - self.f(y) * self.dt + (z * dW[:, n]).sum(-1)   # y is now Y_{n+1}
            ys.append(y)
            if n < self.N - 1:
                x_next = X[:, n + 1]
                g_next = self.g(x_next) if self.znet.use_g else None
                y_next = y if self.znet.use_y else None
                z = self.znet((n + 1) * self.dt, x_next, g=g_next, y=y_next)
                zs.append(z)
        if return_path:
            return y, torch.stack(ys, 1), torch.stack(zs, 1)
        return y


class VanillaMDBSDE(MergedBSDE):
    """Shared FC net on (t, X)."""
    def __init__(self, cfg, f, g, stats, width, n_hidden=2):
        znet = ZNet(cfg.d, width, cfg.T, stats["x_mean"], stats["x_std"], n_hidden=n_hidden)
        super().__init__(cfg, f, g, znet)


class ExtendedMDBSDE(MergedBSDE):
    """Shared FC net on (t, X, g(X), Y)."""
    def __init__(self, cfg, f, g, stats, width, n_hidden=2, use_g=True, use_y=True):
        znet = ZNet(cfg.d, width, cfg.T, stats["x_mean"], stats["x_std"],
                    stats["g_mean"], stats["g_std"], n_hidden=n_hidden, use_g=use_g, use_y=use_y)
        super().__init__(cfg, f, g, znet)


class ShortcutMDBSDE(MergedBSDE):
    """Shared net on (t, X, g(X), Y) with the inputs fed into every layer."""
    def __init__(self, cfg, f, g, stats, width, n_hidden=2, use_g=True, use_y=True):
        znet = ShortcutZNet(cfg.d, width, cfg.T, stats["x_mean"], stats["x_std"],
                            stats["g_mean"], stats["g_std"], n_hidden=n_hidden, use_g=use_g, use_y=use_y)
        super().__init__(cfg, f, g, znet)
