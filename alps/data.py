"""The image, its low-resolution training version, and the training conditions.

The high-resolution (HR) image is the source resized so its longer side is
``sidelength`` (aspect kept) and cropped to a multiple of ``downscale``; the
low-resolution (LR) image is its INTER_AREA x1/``downscale`` version. The
network is trained on the LR image at its pixel centres (each the mean of its
``downscale^2`` HR pixel centres) and evaluated on

* clean: the clean LR image at the clean LR pixel centres;
* sr<f>, for each f in ``sr_factors`` (default ``[downscale]``): x f
  super-resolution, the HR image at INTER_AREA x f/``downscale`` on the
  centres of its ``downscale/f``-blocks (f = ``downscale``: the HR image on the
  HR lattice). Every lattice is a block-mean of the HR one, so they all
  share one geometry.

Coordinates are on ``[-1, 1]^2`` (x along the width, y along the height).
Training conditions perturb only the training set:

* ``clean``: nothing;
* ``jitter``: coordinates + N(0, (jitter * half-width)^2), half-width = 1;
* ``gaussian``: pixel values + N(0, noise^2), values in [0, 1];
* ``poisson``: photon (shot) noise plus Gaussian readout noise, as in WIRE
  (Saragadam et al. 2023, ``utils.measure``): a value y in [0, 1] becomes
  (Poisson(poisson * y) + N(0, readout^2)) / poisson, i.e. ``poisson`` is the
  mean photon count of a white pixel and ``readout`` the readout sd in photons
  (WIRE's denoising: 30 and 2). The noise is signal-dependent: its sd is
  sqrt(y / poisson + (readout / poisson)^2).
"""
import math
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / 'data'
CONDITIONS = ('clean', 'jitter', 'gaussian', 'poisson')
# The ``image`` keys each condition reads; no other condition depends on them.
COND_PARAMS = {'clean': (), 'jitter': ('jitter',), 'gaussian': ('noise',),
               'poisson': ('poisson', 'readout')}


def normalize(x):
    """Min-max onto [0, 1]."""
    if x.sum() == 0:
        return x
    return (x - x.min()) / (x.max() - x.min())


def load(source):
    """(H, W, 3) float32 in [0, 1]. ``source`` is a file name under ``data/``,
    a path, or ``synthetic:<H>x<W>`` (a smooth test pattern, for tests)."""
    if source.startswith('synthetic:'):
        H, W = map(int, source.split(':', 1)[1].split('x'))
        yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing='ij')
        img = np.stack([np.sin(3 * xx) * np.cos(2 * yy), xx * yy, np.cos(4 * (xx + yy))], axis=2)
        return normalize(img.astype(np.float32))
    import matplotlib.pyplot as plt
    path = Path(source)
    if not path.is_absolute():
        path = DATA_DIR / source
    if not path.exists():
        raise FileNotFoundError(f'{path} is missing: run scripts/fetch_data.py')
    img = plt.imread(str(path)).astype(np.float32)
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    return normalize(img[..., :3])


def resize(img, factor):
    import cv2
    return cv2.resize(img, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)


def hr_and_lr(source, sidelength, s):
    """The (HR, LR) pair: the image at longer side ``sidelength``, cropped to a
    multiple of ``s``, and its x1/s INTER_AREA version."""
    im = load(source)
    im = resize(im, float(sidelength) / max(im.shape[:2]))
    H, W, _ = im.shape
    im = np.ascontiguousarray(im[:s * (H // s), :s * (W // s), :])
    return im, resize(im, 1 / s)


def lattice(H, W):
    """(H W, 2) coordinates: ``meshgrid(linspace W, linspace H, 'xy')`` on [-1, 1]."""
    X, Y = np.meshgrid(np.linspace(-1, 1, W), np.linspace(-1, 1, H), indexing='xy')
    return np.stack([X.reshape(-1), Y.reshape(-1)], axis=1).astype(np.float32)


def psnr(pred, truth):
    """PSNR in dB of values in [0, 1]."""
    mse = float(torch.mean((pred - truth) ** 2))
    return 10 * math.log10(1.0 / mse)


def sr_factors(image):
    s = int(image['downscale'])
    fs = sorted(int(f) for f in image.get('sr_factors', [s]))
    for f in fs:
        if f < 2 or s % f:
            raise ValueError(f'sr_factors must divide downscale={s} and be >= 2, got {f}')
    return fs


def block_centres(hr_xy, H, W, k):
    """Centres of the k x k blocks of the HR lattice, (H/k W/k, 2)."""
    return hr_xy.reshape(H // k, k, W // k, k, 2).mean(axis=(1, 3)).reshape(-1, 2)


def build(image, condition, seed):
    """The tensors one run needs. ``image`` is the config's ``image`` block
    (``source``, ``sidelength``, ``downscale``, ``jitter``, ``noise``,
    ``poisson``, ``readout``); the
    perturbation is drawn from ``seed`` (the run's ``data`` stream,
    ``seeding.stream_seed``)."""
    if condition not in CONDITIONS:
        raise ValueError(f'condition must be one of {CONDITIONS}, got {condition!r}')
    s = int(image['downscale'])
    hr, lr = hr_and_lr(image['source'], image['sidelength'], s)
    H, W, _ = hr.shape
    h, w, _ = lr.shape
    hr_xy = lattice(H, W)
    centres = block_centres(hr_xy, H, W, s)
    y_clean = lr.reshape(-1, 3).astype(np.float32)
    rng = np.random.default_rng(int(seed))
    x_tr, y_tr = centres.copy(), y_clean.copy()
    if condition == 'jitter':
        x_tr = x_tr + rng.normal(0, float(image['jitter']), x_tr.shape).astype(np.float32)
    elif condition == 'gaussian':
        y_tr = y_tr + rng.normal(0, float(image['noise']), y_tr.shape).astype(np.float32)
    elif condition == 'poisson':
        tau = float(image['poisson'])
        counts = rng.poisson(tau * y_tr.astype(np.float64))
        y_tr = ((counts + rng.normal(0, float(image['readout']), y_tr.shape)) / tau).astype(np.float32)
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32)
    sr = {}
    for f in sr_factors(image):
        k = s // f
        img = hr if k == 1 else resize(hr, 1 / k)
        sr[f] = dict(x=t(block_centres(hr_xy, H, W, k)), y=t(img.reshape(-1, 3)),
                     shape=(H // k, W // k), img=img)
    return dict(x_tr=t(x_tr), y_tr=t(y_tr), x_lr=t(centres), y_lr=t(y_clean),
                x_hr=t(hr_xy), y_hr=t(hr.reshape(-1, 3)), lr_shape=(h, w), hr_shape=(H, W),
                lr=lr, hr=hr, sr=sr, top_sr=max(sr))
