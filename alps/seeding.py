"""Every random draw from one seed.

A config's top-level ``seed`` (default 0) is the only source of randomness.
Each random draw of a run comes from its own stream,

    stream_seed(base, index, name) = SeedSequence([base, index, STREAMS[name]])

where ``index`` is the run's seed index (``0 .. seeds - 1``) and ``name`` one
of ``STREAMS``. A stream depends on nothing else (not the arm, lam, condition
or worker), so runs at one index share their init and data perturbation
across arms (paired), and adding a stream or an arm moves no other draw.

``deterministic()`` makes torch's kernels deterministic as far as the device
allows (exactly so on CPU, one thread per run).
"""
import os
import random

import numpy as np
import torch

# Fixed ids, never renumbered: a new stream gets a new id.
STREAMS = {'init': 1, 'data': 2, 'batch': 4, 'global': 5}


def base_seed(cfg):
    return int(cfg.get('seed', 0))


def stream_seed(base, index, name):
    """A 63-bit seed for stream ``name`` of seed index ``index`` under ``base``."""
    if name not in STREAMS:
        raise ValueError(f'unknown stream {name!r} (one of {tuple(STREAMS)})')
    state = np.random.SeedSequence([int(base), int(index), STREAMS[name]]).generate_state(2, np.uint32)
    return int((int(state[0]) << 31) ^ int(state[1])) & ((1 << 63) - 1)


def streams(cfg, index):
    """``{name: seed}`` for every stream of seed index ``index``."""
    b = base_seed(cfg)
    return {n: stream_seed(b, index, n) for n in STREAMS}


def deterministic(seed):
    """Deterministic kernels, and the global generators (python, numpy,
    torch) seeded from ``seed`` as a backstop: no code here draws from them."""
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    np.random.seed(seed % (1 << 32))
    torch.manual_seed(seed)


def build_seeded(seed, fn):
    """``fn()`` with torch's global generator at ``seed``, restored after:
    for code (module init) that draws from the global generator."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return fn()
