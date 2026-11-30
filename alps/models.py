"""SIREN (Sitzmann et al., 2020) inside a coordinate normalizer.

The sampler measures distances in raw coordinates, so the data keep them and
:class:`CoordinateNet` maps the domain box ``[lo, hi]`` onto ``[-1, 1]``
before the network.
"""
import math

import torch
import torch.nn as nn


class Sine(nn.Module):
    """``sin(omega * x)``."""

    def __init__(self, omega: float = 30.0):
        super().__init__()
        self.omega = float(omega)

    def forward(self, x):
        return torch.sin(self.omega * x)

    def extra_repr(self):
        return f'omega={self.omega}'


class SIREN(nn.Module):
    """Sinusoidal representation network.

    Init as in the SIREN paper: the first layer's weights ``U(-1/fan_in,
    1/fan_in)``, every later layer's (the linear head's included)
    ``U(-sqrt(6/fan_in)/omega, sqrt(6/fan_in)/omega)``. ``depth`` counts sine
    layers. Biases: ``bias_init='default'`` keeps PyTorch's
    ``U(-1/sqrt(fan_in), 1/sqrt(fan_in))``; ``'weight'`` draws each bias from
    its weight's bound instead.
    """

    def __init__(self, in_dim, out_dim, width=256, depth=3, omega_0=30.0,
                 omega_hidden=30.0, bias_init='default'):
        super().__init__()
        if bias_init not in ('default', 'weight'):
            raise ValueError(f"bias_init must be 'default' or 'weight', got {bias_init!r}")
        layers, d = [], in_dim
        for i in range(depth):
            linear = nn.Linear(d, width)
            omega = omega_0 if i == 0 else omega_hidden
            self._init_linear(linear, omega, is_first=(i == 0), bias=bias_init == 'weight')
            layers += [linear, Sine(omega)]
            d = width
        self.net = nn.Sequential(*layers)
        self.output_layer = nn.Linear(d, out_dim)
        self._init_linear(self.output_layer, omega_hidden, is_first=False,
                          bias=bias_init == 'weight')

    @staticmethod
    def _init_linear(linear, omega, is_first, bias=False):
        fan_in = linear.weight.shape[1]
        bound = (1.0 / fan_in) if is_first else (math.sqrt(6.0 / fan_in) / omega)
        with torch.no_grad():
            linear.weight.uniform_(-bound, bound)
            if bias:
                linear.bias.uniform_(-bound, bound)

    def forward(self, x):
        return self.output_layer(self.net(x))


class Normalize(nn.Module):
    """``(x - center) / half_width``: the box ``[lo, hi]`` onto ``[-1, 1]``."""

    def __init__(self, lo, hi):
        super().__init__()
        self.register_buffer('center', torch.tensor(0.5 * (hi + lo), dtype=torch.float32))
        self.register_buffer('half_width', torch.tensor(0.5 * (hi - lo), dtype=torch.float32))

    def forward(self, x):
        return (x - self.center) / self.half_width


class CoordinateNet(nn.Module):
    """Maps raw inputs from the box ``[lo, hi]`` to ``[-1, 1]`` before ``net``."""

    def __init__(self, net, lo, hi):
        super().__init__()
        self.normalize = Normalize(lo, hi)
        self.net = net

    def forward(self, x):
        return self.net(self.normalize(x))


def build_siren(in_dim, out_dim, *, width=256, depth=3, omega0=30.0, omega_hidden=30.0,
                bias_init='default', lo=-1.0, hi=1.0):
    return CoordinateNet(SIREN(in_dim, out_dim, width, depth, omega0, omega_hidden,
                               bias_init=bias_init), float(lo), float(hi))
