"""A flat, content-addressed store of runs.

Every run is filed under the hash of its **spec**, the settings its fit
depends on (``spec``), in one flat directory:

    <store>/<cond>_lam<lam>_s<seed>-<id>.spec.json   spec + provenance (written first)
    <store>/<cond>_lam<lam>_s<seed>-<id>.pt          final and best predictions
    <store>/<cond>_lam<lam>_s<seed>-<id>.json        the history (written last: marks it complete)
    <store>/<cond>_lam<lam>_s<seed>-<id>.ckpt        a run in progress

``id`` is the first 16 hex digits of the SHA-256 of the canonical spec, so a
run is trained once whatever task or arm asks for it (the control, lam = 0,
once for every arm), and runs trained under different settings never mix.
Two stores merge by copying one's files into the other (``rsync``): equal
names are equal runs.
"""
import copy
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

from alps import data as data_mod
from alps import train

SPEC_VERSION = 1
# The penalty keys left out of a sampler's spec (the pipeline's multi_anchors
# becomes anchors; uniform is dropped by arm_config). Fixed: changing them
# changes every run id.
UNREAD = {'gaussian': ('hot', 'cold', 'replacement'),
          'uniform': ('sigma_hot', 'sigma_cold')}
_NUM = re.compile(r'[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?')


def _canon(v):
    """Numbers as floats (30 and 30.0 are one value; YAML's '1e-4' is a
    string), mappings and lists recursively."""
    if isinstance(v, dict):
        return {str(k): _canon(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_canon(x) for x in v]
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str) and _NUM.fullmatch(v.strip()):
        return float(v)
    return v


def spec(cfg, cond, lam, seed):
    """The settings a run's fit depends on: ``cfg`` is the config the run sees
    (an arm's ``pipeline.arm_config``, or a ``run`` config), ``seed`` its seed
    index. Left out: what the fit never reads (``device``, the grid keys, the
    keys ``UNREAD`` by its sampler, the other conditions' ``image`` keys) and,
    for the control (lam = 0, whose loss is the data MSE alone), the whole
    ``penalty``: one control serves every arm. Defaults are filled in where
    ``train.run`` has one, so a key left out and a key set to its default are
    one spec."""
    lam = float(lam)
    image = copy.deepcopy(cfg.get('image') or {})
    for keys in data_mod.COND_PARAMS.values():
        for k in keys:
            image.pop(k, None)
    image.update({k: (cfg.get('image') or {}).get(k) for k in data_mod.COND_PARAMS.get(cond, ())})
    optim = copy.deepcopy(cfg.get('optim') or {})
    if not optim.get('warmup'):
        optim.pop('warmup', None)
    if optim.get('schedule', 'constant') == 'constant':
        optim.pop('schedule', None)
    pen = None
    if lam > 0:
        pen = copy.deepcopy(cfg.get('penalty') or {})
        pen['sampler'] = train.sampler_of(pen)
        pen.setdefault('kind', 'variance')
        pen['anchors'] = int(pen.get('anchors', 1))
        pen.setdefault('schedule', 'cosine')
        if pen['anchors'] == 1:            # one group: sum and mean agree
            pen.pop('reduce', None)
        else:
            pen.setdefault('reduce', 'sum')
        epochs = optim.get('epochs')
        if not pen.get('anneal_epochs') or _canon(pen.get('anneal_epochs')) == _canon(epochs):
            pen.pop('anneal_epochs', None)  # the default: anneal over the whole run
        for k in ('multi_anchors', 'uniform', *UNREAD.get(pen['sampler'], ())):
            pen.pop(k, None)
    return _canon({'v': SPEC_VERSION, 'seed': cfg.get('seed', 0), 'seed_index': int(seed),
                   'condition': cond, 'lam': lam, 'image': image,
                   'model': cfg.get('model'), 'optim': optim, 'penalty': pen,
                   'sr_every': cfg.get('sr_every')})


def run_id(s):
    return hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest()[:16]


def stem(cond, lam, seed):
    return f'{cond}_lam{float(lam):g}_s{int(seed)}'


def _write_atomic(path, write):
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    write(tmp)
    os.replace(tmp, path)


class Store:
    def __init__(self, root):
        self.root = Path(root)

    def base(self, s):
        """The path of spec ``s``'s files, less the extension."""
        return self.root / f'{stem(s["condition"], s["lam"], s["seed_index"])}-{run_id(s)}'

    def path(self, s, ext):
        return self.base(s).with_name(f'{self.base(s).name}.{ext}')

    def has(self, s):
        """Whether spec ``s`` is a finished run. Its history (``.json``) is
        written last, so it marks the run complete; the predictions (``.pt``)
        may be left out of a copied store (the report needs them only for the
        seed-0 fits)."""
        return self.path(s, 'json').exists()

    def write(self, s, hist, pt, provenance=None):
        """File a finished run: spec, predictions, then the history."""
        import torch
        self.root.mkdir(parents=True, exist_ok=True)
        meta = {'id': run_id(s), 'spec': s, 'provenance': provenance or {}}
        _write_atomic(self.path(s, 'spec.json'), lambda t: t.write_text(json.dumps(meta, indent=1)))
        _write_atomic(self.path(s, 'pt'), lambda t: torch.save(pt, t))
        _write_atomic(self.path(s, 'json'), lambda t: t.write_text(json.dumps(hist)))
        self.path(s, 'ckpt').unlink(missing_ok=True)

    def view(self, links, dest):
        """A directory of symlinks, one directory per arm, which the
        plotting and report code reads: ``links`` is ``[(arm, cond, lam,
        seed, spec)]``, each run present linked as
        ``dest/<arm>/<cond>_lam<lam>_s<seed>.{json,pt}``. ``dest`` is rebuilt
        from scratch. Returns ``{arm: dir}``."""
        dest = Path(dest)
        if dest.exists():
            shutil.rmtree(dest)
        dirs = {}
        for arm, cond, lam, seed, s in links:
            d = dirs.setdefault(arm, dest / arm)
            d.mkdir(parents=True, exist_ok=True)
            for ext in ('json', 'pt'):
                src = self.path(s, ext)
                if src.exists():
                    link = d / f'{stem(cond, lam, seed)}.{ext}'
                    link.unlink(missing_ok=True)
                    link.symlink_to(os.path.relpath(src.resolve(), d.resolve()))
        return dirs


def provenance(repo, **extra):
    """Where and when a run was trained: the code's commit, the time, and ``extra``."""
    from alps import report
    return {**report.git_state(repo), 'created': report.now(), **extra}
