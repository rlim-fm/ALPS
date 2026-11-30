"""Experiment configs (``experiments/<name>.yaml``): what one pipeline run
trains and reports.

    title: ALPS                        # the report's heading (default: the name)
    description: >                     # a paragraph under it (LaTeX allowed)
      ...
    tasks:                             # task name -> its config (paths from the repo root)
      parrot: configs/parrot.yaml
      cameraman: {config: configs/cameraman.yaml, overrides: [seeds=5]}
    overrides: []                      # key=value, laid over every task's config
    report: reports/alps               # default: reports/<name>/
    store: results                     # the run store (default: results/)
    lam_fit: {gradient: 1.0e-3}        # the lam each kind's fit mosaics show (default: the middle one)
    names:                             # display names in the report
      penalty: {gradient: autograd}    # ... of the penalty kinds
      sampler: {gaussian-multi-cold: gaussian-cold-k16}   # ... and of the samplers (an arm minus its kind)

The report shows an arm as ``<penalty>,<sampler>`` and a curve as
``<penalty>,<sampler>-<lam>`` (``autograd,uniform-1e-3``); the control as
``control``.
"""
from pathlib import Path

import yaml

from alps import cli

KEYS = {'title', 'description', 'tasks', 'overrides', 'report', 'store', 'lam_fit', 'names'}


def _names(raw, where):
    if raw is None:
        return {}
    if not isinstance(raw, dict) or set(raw) - {'penalty', 'sampler'} \
            or not all(isinstance(v, dict) for v in raw.values()):
        raise SystemExit(f'{where}: names maps penalty / sampler to {{name: display name}}, got {raw!r}')
    return {k: {str(a): str(b) for a, b in v.items()} for k, v in raw.items()}


def load(path, overrides=(), repo=None):
    """The experiment at ``path``: ``{name, title, description, tasks: [(cfg,
    name)], report, store, lam_fit, names}``. ``overrides`` (key=value) go
    over every task after the experiment's own."""
    from alps import pipeline
    repo = Path(repo or pipeline.REPO_ROOT)
    path = Path(path)
    e = yaml.safe_load(path.read_text()) or {}
    extra = set(e) - KEYS
    if extra:
        raise SystemExit(f'{path}: unknown keys {sorted(extra)} (one of {sorted(KEYS)})')
    if not isinstance(e.get('tasks'), dict) or not e['tasks']:
        raise SystemExit(f'{path}: tasks must map task names to configs')
    shared = [str(o) for o in e.get('overrides') or []]
    tasks = []
    for name, t in e['tasks'].items():
        if isinstance(t, str):
            t = {'config': t}
        if not isinstance(t, dict) or set(t) - {'config', 'overrides'} or 'config' not in t:
            raise SystemExit(f'{path}: task {name} must be a config path or '
                             f'{{config: path, overrides: [...]}}, got {t!r}')
        cfg_path = repo / t['config']
        if not cfg_path.exists():
            raise SystemExit(f'{path}: task {name}: no config {cfg_path}')
        ovs = shared + [str(o) for o in t.get('overrides') or []] + list(overrides)
        tasks.append((cli.load_config(cfg_path, ovs), str(name)))
    name = path.stem
    return {'name': name, 'title': e.get('title') or name, 'description': e.get('description'),
            'tasks': tasks, 'report': repo / (e.get('report') or f'reports/{name}'),
            'store': repo / (e.get('store') or 'results'), 'lam_fit': e.get('lam_fit'),
            'names': _names(e.get('names'), path)}


def task(exp, name):
    """The config of task ``name`` of experiment ``exp``."""
    for cfg, n in exp['tasks']:
        if n == name:
            return cfg
    raise SystemExit(f'experiment {exp["name"]} has no task {name!r} '
                     f'(one of {[n for _, n in exp["tasks"]]})')


def subset(exp, names):
    """``exp``'s tasks, or only those named in ``names`` (space-separated)."""
    if not names:
        return exp['tasks']
    want = names.split()
    have = [n for _, n in exp['tasks']]
    if set(want) - set(have):
        raise SystemExit(f'experiment {exp["name"]} has no task {sorted(set(want) - set(have))} (one of {have})')
    return [(c, n) for c, n in exp['tasks'] if n in want]
