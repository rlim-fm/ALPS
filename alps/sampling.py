"""Penalty batches, and the anneal of their width.

* ``UniformBatchSampler``: B i.i.d. uniform draws from the training pixels.
* ``GaussianBatchSampler``: an anchor uniform on a box (not a data point) and
  B points anchor + N(0, sigma^2 I), so the batch lies anywhere in the plane,
  not on the training set; ``draw_groups`` draws K independent such groups.

``anneal_temperature`` moves sigma during training on a log-cosine path.
``set_temperature`` draws nothing, so an annealed run's batch sequence is a
function of its seed alone.
"""
import math

import torch


def anneal_temperature(hot, cold, step, total):
    """sigma at ``step`` (0-based) of ``total``, from ``hot`` down to ``cold``,
    cosine in log sigma: with s = step / (total - 1),
    ``log sigma = log cold + (log hot - log cold) (1 + cos pi s) / 2``,
    so the first step is exactly at ``hot`` and the last exactly at ``cold``."""
    if math.isinf(cold):
        return cold
    if not cold > 0:
        raise ValueError(f'an annealed sigma needs a finite cold end > 0, got {cold}')
    s = step / max(1, total - 1)
    lo, hi = math.log(cold), math.log(float(hot))
    return math.exp(lo + (hi - lo) * (1.0 + math.cos(math.pi * s)) / 2.0)


class UniformBatchSampler:
    """Batches of ``batch_size`` indices into ``data`` (N, d), i.i.d. uniform.

    ``draw_batch(pool)`` draws an anchor (unused by the uniform batch, but kept
    so that the generator's sequence matches the runs reported in the paper)
    and then B positions into ``pool``, with replacement."""

    def __init__(self, data, batch_size, *, seed=0):
        x = torch.as_tensor(data, dtype=torch.float32).detach().cpu()
        self.N = len(x)
        self.B = int(batch_size)
        if not 1 <= self.B <= self.N:
            raise ValueError(f'batch_size must be in [1, N={self.N}], got {self.B}')
        self.seed = int(seed)
        self.rng = torch.Generator().manual_seed(self.seed)

    def set_temperature(self, temperature):
        """The uniform batch has no width. Draws nothing."""

    def draw_batch(self, pool):
        """One batch from ``pool``: (positions into ``pool``, q = 1 / |pool|)."""
        torch.randint(0, len(pool), (1,), generator=self.rng)   # the anchor draw
        n = len(pool)
        return torch.randint(0, n, (self.B,), generator=self.rng), torch.full((self.B,), 1.0 / n)

    def __repr__(self):
        return f'UniformBatchSampler(N={self.N}, batch_size={self.B})'


class GaussianBatchSampler:
    """Batches of ``batch_size`` points around a continuous anchor.

    The anchor is uniform on the box ``[lo, hi]`` (per coordinate); the batch
    is ``anchor + sigma * N(0, I)``, i.i.d. The points are not clipped to the
    box. ``set_temperature`` moves sigma and draws nothing.
    """

    def __init__(self, lo, hi, batch_size, sigma, *, seed=0):
        self.lo = torch.as_tensor(lo, dtype=torch.float32).reshape(-1)
        self.hi = torch.as_tensor(hi, dtype=torch.float32).reshape(-1)
        if self.lo.shape != self.hi.shape or not (self.hi >= self.lo).all():
            raise ValueError(f'need lo <= hi of one shape, got {lo} and {hi}')
        self.dim = len(self.lo)
        self.B = int(batch_size)
        if self.B < 1:
            raise ValueError(f'batch_size must be >= 1, got {self.B}')
        self.set_temperature(sigma)
        self.seed = int(seed)
        self.rng = torch.Generator().manual_seed(self.seed)

    def set_temperature(self, sigma):
        self.sigma = float(sigma)
        if not (self.sigma >= 0 and math.isfinite(self.sigma)):
            raise ValueError(f'sigma must be finite and >= 0, got {sigma}')

    def draw_batch(self):
        """(B, d) points, and the anchor (d,)."""
        anchor = self.lo + (self.hi - self.lo) * torch.rand(self.dim, generator=self.rng)
        return anchor + self.sigma * torch.randn(self.B, self.dim, generator=self.rng), anchor

    def draw_groups(self, anchors, size):
        """(anchors, size, d) points, ``size`` around each of ``anchors``
        independent uniform anchors, and the anchors (anchors, d)."""
        K, m = int(anchors), int(size)
        a = self.lo + (self.hi - self.lo) * torch.rand(K, self.dim, generator=self.rng)
        return a[:, None, :] + self.sigma * torch.randn(K, m, self.dim, generator=self.rng), a

    def __repr__(self):
        return f'GaussianBatchSampler(batch_size={self.B}, sigma={self.sigma}, box={self.lo.tolist()}..{self.hi.tolist()})'
