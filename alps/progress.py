"""Mid-run checkpoints and progress lines for one long fit.

Every ``every`` seconds of wall time (and never between two epochs' worth of
work), ``Checkpointer.tick`` prints one progress line and, if it has a path,
writes the fit's whole state there (atomically: a temp file, then rename).
A restarted fit calls ``load`` first and continues from the saved epoch with
the saved weights, optimizer moments, sampler generator and history, so a
resumed run matches an uninterrupted one. The caller deletes the checkpoint
(``clear``) once the finished result is written.
"""
import os
import time
from pathlib import Path

import torch


class Checkpointer:
    def __init__(self, path=None, every=600.0, label='', total=None):
        self.path = Path(path) if path else None
        self.every = float(every) if every else 0.0
        self.label, self.total = label, total
        self.t0 = self.last = time.time()
        self.start_ep = 0

    def load(self):
        """The saved state, or None."""
        if self.path is None or not self.path.exists():
            return None
        state = torch.load(self.path, map_location='cpu', weights_only=False)
        self.start_ep = int(state['epoch'])
        _say(f'{self.label}: resuming at epoch {self.start_ep}/{self.total}')
        return state

    def tick(self, ep, state_fn, status=''):
        """After epoch ``ep`` (0-based): checkpoint and report if ``every`` has
        passed. ``state_fn()`` builds the state dict only when needed; it must
        hold ``epoch`` = the next epoch to run."""
        if not self.every or time.time() - self.last < self.every:
            return
        self.last = now = time.time()
        done = ep + 1
        rate = (now - self.t0) / max(1, done - self.start_ep)
        eta = '' if self.total is None else f', eta {_hms(rate * (self.total - done))}'
        if self.path is not None:
            tmp = self.path.with_name(self.path.name + '.tmp')
            torch.save(state_fn(), tmp)
            os.replace(tmp, self.path)
        _say(f'{self.label}: epoch {done}/{self.total} ({rate:.2f} s/epoch{eta})'
             f'{"; " + status if status else ""}')

    def clear(self):
        if self.path is not None:
            self.path.unlink(missing_ok=True)


def _hms(s):
    s = int(s)
    return f'{s // 3600}h{s % 3600 // 60:02d}m' if s >= 3600 else f'{s // 60}m{s % 60:02d}s'


def _say(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)
