"""The pipeline: grid -> report.

A task's config (``configs/<image>.yaml``) names its conditions, seeds, the
lam grid of each penalty kind and its arms (``penalties``). The **grid** is
every condition x seed x (the control once, plus every arm at every positive
lam of its kind); ``grid`` trains the cells not yet in the run store
(``store.py``, default ``results/``). Every run checkpoints as it goes, so a
killed job resumes; ``grid(shard=(i, n))`` trains every n-th cell from the
i-th, so n jobs (a Slurm array) split the grid. Runs go to a spawn pool of
``workers`` processes, one thread each; only the parent writes files.

The **report** (``report_all``) is rebuilt from the store: per task, in
``<out>/<task>/``, the comparison curves and fit mosaics (``plot.py``),
``results_summary.csv`` and that task's ``results.tex`` (``report.py``); then
``<out>/results.tex`` / ``.pdf``, every task in one document, a part each.
A report reads its cells through ``<out>/<task>/.runs/<arm>/``, symlinks into
the store, rebuilt each time.
"""
import copy
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import torch

from alps import plot as plot_mod
from alps import report as report_mod
from alps import store as store_mod
from alps import train

REPO_ROOT = Path(__file__).resolve().parent.parent
STORE = REPO_ROOT / 'results'


# ----------------------------------------------------------------------------- helpers

def allocated_cpus():
    """The CPUs this process may use: Slurm's allocation, else the affinity
    mask, else the machine (``os.cpu_count`` alone ignores cgroups)."""
    for var in ('SLURM_CPUS_PER_TASK', 'SLURM_CPUS_ON_NODE'):
        v = os.environ.get(var)
        if v and v.split('(')[0].isdigit():
            return int(v.split('(')[0])
    if hasattr(os, 'sched_getaffinity'):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def default_workers(cfg):
    return allocated_cpus() if train.device(cfg['device']).type == 'cpu' else 1


MULTI = '-multi'


def base_sampler(sampler):
    """``gaussian-multi`` -> ``gaussian``: the sampler ``train.run`` sees."""
    return sampler[:-len(MULTI)] if sampler.endswith(MULTI) else sampler


def _arm_entry(entry):
    """A ``penalties`` list entry: a sampler name, or a variant
    ``{sampler: s, tag: t, penalty: {...}}`` -> ``(sampler, tag, overrides)``."""
    if isinstance(entry, str):
        return entry, None, {}
    if not isinstance(entry, dict) or set(entry) - {'sampler', 'tag', 'penalty'} \
            or not entry.get('sampler') or not entry.get('tag'):
        raise SystemExit(f'an arm variant is {{sampler: s, tag: t, penalty: {{...}}}}, got {entry!r}')
    return entry['sampler'], str(entry['tag']), dict(entry.get('penalty') or {})


def _arm_specs(cfg):
    """``[(arm, sampler, kind, penalty overrides)]``: see ``arms``."""
    pens = cfg.get('penalties')
    if not isinstance(pens, dict) or not pens:
        raise SystemExit(f'penalties must map penalty kinds to lists of samplers, got {pens!r}')
    pairs = [(k, *_arm_entry(e)) for k, ss in pens.items() for e in ss]
    out = [(f'{s}-{t}-{k}' if t else f'{s}-{k}', s, k, o) for k, s, t, o in pairs]
    names = [a for a, *_ in out]
    if len(set(names)) < len(names):
        raise SystemExit(f'two arms share a name: {names} (give a variant its own tag)')
    for k, s, _, o in pairs:
        if {'sampler', 'kind', 'anchors', 'reduce'} & set(o):
            raise SystemExit(f'an arm variant may not override sampler / kind / anchors / reduce: {o}')
        if k not in train.KINDS:
            raise SystemExit(f'unknown penalty kind {k!r} (one of {train.KINDS})')
        if base_sampler(s) not in train.SAMPLERS:
            raise SystemExit(f'unknown sampler {s!r} (one of {train.SAMPLERS}, or gaussian{MULTI})')
        if s == f'uniform{MULTI}':
            raise SystemExit(f'uniform{MULTI} is uniform: its anchors are never used')
    return out


def arms(cfg):
    """``[(arm, sampler, kind)]`` from ``penalties: {kind: [sampler, ...]}``.
    A ``gaussian-multi`` sampler is ``gaussian`` with ``penalty.multi_anchors``
    anchors (``arm_config``). An entry ``{sampler: s, tag: t, penalty: {...}}``
    is a variant of ``s``: the arm ``<s>-<t>-<kind>``, its ``penalty`` block
    laid over the config's (e.g. ``sigma_hot`` = ``sigma_cold``: sigma held
    fixed). The overrides are part of each run's store spec."""
    return [(a, s, k) for a, s, k, _ in _arm_specs(cfg)]


def arm_overrides(cfg, arm):
    """The ``penalty`` overrides of arm ``arm`` ({} for a plain arm)."""
    return next((o for a, _, _, o in _arm_specs(cfg) if a == arm), {})


def arm_config(cfg, sampler, kind, arm=None):
    """The config one run of an arm sees. ``arm``: its name, for a variant's
    ``penalty`` overrides."""
    c = copy.deepcopy(cfg)
    over = arm_overrides(cfg, arm) if arm is not None else {}
    pen = {**c['penalty'], **copy.deepcopy(over), 'sampler': base_sampler(sampler), 'kind': kind}
    pen.pop('uniform', None)
    if sampler.endswith(MULTI):
        # K anchors, the kind within each anchor's group, averaged over groups.
        pen['anchors'], pen['reduce'] = int(pen.get('multi_anchors', 16)), 'mean'
    else:
        pen['anchors'] = 1
    c['penalty'] = pen
    c['lams'] = train.lams_for(cfg, kind)
    return c


def cell_spec(cfg, arm, cond, lam, seed):
    """The store spec of one grid cell."""
    _, sampler, kind = next(a for a in arms(cfg) if a[0] == arm)
    return store_mod.spec(arm_config(cfg, sampler, kind, arm), cond, lam, seed)


def _store(store):
    return store if isinstance(store, store_mod.Store) else store_mod.Store(store or STORE)


def _init_worker():
    import faulthandler
    faulthandler.enable()
    torch.set_num_threads(1)


def _pool(jobs, fn, workers, on_done):
    """``fn(*job)`` for each job; ``on_done(job, result)`` in the parent."""
    if not jobs:
        return
    if workers <= 1:
        # One thread, as in the pool's workers: a run is bit-for-bit
        # reproducible only at a fixed thread count.
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            for job in jobs:
                on_done(job, fn(*job))
        finally:
            torch.set_num_threads(threads)
        return
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn'),
                             initializer=_init_worker) as ex:
        futures = {ex.submit(fn, *job): job for job in jobs}
        for fut in as_completed(futures):
            on_done(futures[fut], fut.result())


def _log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


# ----------------------------------------------------------------------------- grid

def parse_seeds(text):
    """``'a:b'`` -> ``(a, b)`` (either end may be empty: 0, or no bound)."""
    a, sep, b = str(text).partition(':')
    if not sep:
        raise SystemExit(f'--seeds must be a:b, got {text!r}')
    return int(a or 0), (int(b) if b else None)


def parse_shard(text):
    """``'i/n'`` -> ``(i, n)``, 0 <= i < n."""
    i, _, n = str(text).partition('/')
    i, n = int(i), int(n)
    if not 0 <= i < n:
        raise SystemExit(f'--shard must be i/n with 0 <= i < n, got {text!r}')
    return i, n


def cells(cfg, seeds=None):
    """``(arm, condition, lam, seed)`` for the grid: the control once (under
    the first arm), every positive lam of its kind under every arm.
    ``seeds=(a, b)``: only seed indices a <= s < b (b None: no upper bound)."""
    arm_list = arms(cfg)
    lo, hi = seeds or (0, None)
    n = int(cfg['seeds']) if hi is None else min(int(cfg['seeds']), hi)
    out = []
    for cond in cfg['conditions']:
        for seed in range(lo, n):
            if any(l == 0 for _, _, k in arm_list for l in train.lams_for(cfg, k)):
                out.append((arm_list[0][0], cond, 0.0, seed))
            for arm, _, kind in arm_list:
                for lam in train.lams_for(cfg, kind):
                    if lam > 0:
                        out.append((arm, cond, lam, seed))
    return out


def _grid_cell(cfg, arm, cond, lam, seed, ckpt=None):
    _, sampler, kind = next(a for a in arms(cfg) if a[0] == arm)
    c = arm_config(cfg, sampler, kind, arm)
    t0 = time.time()
    hist, final, best, d = train.run(c, cond, lam, seed, train.device(c['device']), ckpt=ckpt,
                                     label=f'{arm} {cond} lam {lam:g} seed {seed}')
    hist['wall'] = time.time() - t0
    hist['arm'] = arm
    pt = {'final': final, 'best': best, 'train_y': d['y_tr'], 'train_x': d['x_tr'],
          'lr_shape': d['lr_shape'], 'hr_shape': d['hr_shape']}
    return hist, pt


def missing(cfg, store=None, seeds=None):
    """The grid's cells not in the store, one per spec, in ``cells`` order."""
    st = _store(store)
    out, seen = [], set()
    for c in cells(cfg, seeds):
        s = cell_spec(cfg, *c)
        rid = store_mod.run_id(s)
        if rid not in seen and not st.has(s):
            out.append(c)
        seen.add(rid)
    return out


def write_todo(cfg, path, store=None, seeds=None):
    """Write the cells ``missing`` now to ``path`` (JSON), for ``grid(...,
    todo=path)``: Slurm array tasks shard this fixed list, so a job sized for
    the missing cells trains just them. Returns their number."""
    todo = missing(cfg, store, seeds)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps([list(c) for c in todo]))
    os.replace(tmp, path)
    return len(todo)


def read_todo(cfg, path):
    known = set(cells(cfg))
    out = []
    for arm, cond, lam, seed in json.loads(Path(path).read_text()):
        c = (arm, cond, float(lam), int(seed))
        if c not in known:
            raise SystemExit(f'{path}: {c} is not a cell of this grid (written for another config?)')
        out.append(c)
    return out


def grid(cfg, name, workers=None, fresh=False, store=None, shard=None, seeds=None, todo=None):
    """Train every grid cell whose spec is not in ``store`` yet, at the
    config's ``optim``. ``shard=(i, n)``: only cells i, i + n, i + 2n, ... of
    ``cells`` (or of the ``todo`` list written by ``write_todo``).
    ``seeds=(a, b)``: only those seed indices. ``fresh``: retrain what is
    in the store."""
    st = _store(store)
    mine = read_todo(cfg, todo) if todo else cells(cfg, seeds)
    if shard is not None:
        i, n_shards = shard
        mine = mine[i::n_shards]
    jobs, seen, have = [], set(), 0
    for arm, cond, lam, seed in mine:
        s = cell_spec(cfg, arm, cond, lam, seed)
        rid = store_mod.run_id(s)
        if rid in seen:
            continue
        seen.add(rid)
        if fresh:
            st.path(s, 'ckpt').unlink(missing_ok=True)
        if fresh or not st.has(s):
            jobs.append((cfg, arm, cond, lam, seed, st.path(s, 'ckpt')))
        else:
            have += 1
    if jobs:
        st.root.mkdir(parents=True, exist_ok=True)
    workers = workers or default_workers(cfg)
    sh = '' if shard is None else f' shard {shard[0]}/{shard[1]}'
    _log(f'grid {name}{sh} -> {st.root}: {have} runs in the store, '
         f'{len(jobs)} to train on {workers} workers')
    prov = store_mod.provenance(REPO_ROOT, task=name, device=str(train.device(cfg['device'])))
    n = [0]

    def done(job, res):
        _, arm, cond, lam, seed, _ = job
        hist, pt = res
        st.write(cell_spec(cfg, arm, cond, lam, seed), hist, pt, {**prov, 'arm': arm})
        n[0] += 1
        _log(f'  [{n[0]}/{len(jobs)}] {arm} {cond} lam {lam:g} seed {seed}: '
             f'final {hist["final_psnr_clean"]:.2f} / best {hist["best_psnr_clean"]:.2f} dB '
             f'({hist["wall"]:.0f}s)')

    # Longest first: gradient runs (double backward) cost more.
    jobs.sort(key=lambda j: j[1].endswith('-gradient'), reverse=True)
    _pool(jobs, _grid_cell, workers, done)


def store_files(cfg, pt_seeds=(0,)):
    """The store's file names (relative to its root) that a report and the
    figures read: every run's history and spec, and the predictions of the
    runs at ``pt_seeds`` (None: every seed), for the fits."""
    st = store_mod.Store('.')
    out = []
    for c in dict.fromkeys(cells(cfg)):
        s = cell_spec(cfg, *c)
        exts = ['json', 'spec.json'] + (['pt'] if pt_seeds is None or c[3] in pt_seeds else [])
        out += [st.path(s, e).name for e in exts]
    return list(dict.fromkeys(out))


def present(cfg, store=None):
    """How many of the grid's cells are in the store, and how many there are."""
    st = _store(store)
    c = cells(cfg)
    return sum(st.has(cell_spec(cfg, *x)) for x in c), len(c)


# ----------------------------------------------------------------------------- report

COLORS = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple', 'tab:brown',
          'tab:pink', 'tab:olive', 'tab:cyan', 'tab:gray']
STYLES = ['-', '--', ':']


def lam_tag(lam):
    """A lam in a label: ``0.01``, ``1e-3``, ``1e-4``, ``3e-5``."""
    lam = float(lam)
    if lam == 0 or lam >= 1e-2:
        return f'{lam:g}'
    m, e = f'{lam:.6e}'.split('e')
    return f'{float(m):g}e{int(e)}'


def arm_names(cfg, names=None):
    """``{arm: display name}``: ``<penalty>,<sampler>``, each part mapped
    through ``names`` (``{'penalty': {...}, 'sampler': {...}}``, the
    experiment's ``names``; unmapped parts as they are). The sampler part is
    the arm minus its kind (``gaussian-multi-cold``)."""
    names = names or {}
    out = {}
    for arm, _, kind in arms(cfg):
        samp = arm[:-len(kind) - 1]
        pen = (names.get('penalty') or {}).get(kind, kind)
        out[arm] = f'{pen},{(names.get("sampler") or {}).get(samp, samp)}'
    return out


def write_summary(cfg, links, out):
    """``results_summary.csv``: one row per run on disk (arm, condition, lam,
    seed), its final and best-epoch PSNR at every eval and the best epoch."""
    rows = []
    for arm, cond, lam, seed, path in links:
        fp = path / f'{store_mod.stem(cond, lam, seed)}.json'
        if not fp.exists():
            continue
        h = json.loads(fp.read_text())
        row = {'arm': 'control' if lam == 0 else arm, 'condition': cond, 'lam': lam, 'seed': seed,
               'best_epoch': h['best_epoch']}
        for name, _, final_key, best_key, _ in plot_mod.evals(h):
            tag = name.replace(' ', '_')
            row[f'final_psnr_{tag}'], row[f'best_psnr_{tag}'] = h[final_key], h[best_key]
        rows.append(row)
    with open(out / 'results_summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ['arm'])
        w.writeheader()
        w.writerows(rows)


def report(cfg, name, out_dir, store=None, names=None, lam_fit=None):
    """One task's figures and ``results.tex`` (uncompiled) in ``out_dir``,
    from the grid's cells in ``store``. ``names``: display names
    (``arm_names``). ``lam_fit``: the lam whose fits the mosaics show, per
    kind ``{kind: lam}`` (default: each kind's middle positive lam).
    Returns its part of the combined report (``report.task_report``)."""
    st = _store(store)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    arm_list = arms(cfg)
    links = [(a, c, l, s, cell_spec(cfg, a, c, l, s)) for a, c, l, s in cells(cfg)]
    dirs = st.view(links, out / '.runs')
    for a, _, _ in arm_list:
        dirs.setdefault(a, out / '.runs' / a).mkdir(parents=True, exist_ok=True)
    ctrl_dir = dirs[arm_list[0][0]]
    display = arm_names(cfg, names)
    fit_lams = {}
    for kind in dict.fromkeys(k for _, _, k in arm_list):
        lams = [l for l in train.lams_for(cfg, kind) if l > 0]
        lf = (lam_fit or {}).get(kind)
        fit_lams[kind] = float(lf) if lf is not None else lams[len(lams) // 2]

    # Every arm on one axes: a colour per arm, a line style per lam.
    curves, fit_arms = [('control', ctrl_dir, 0.0, 'k', '-')], [0]
    for i, (arm, _, kind) in enumerate(arm_list):
        for j, lam in enumerate(l for l in train.lams_for(cfg, kind) if l > 0):
            if lam == fit_lams[kind]:
                fit_arms.append(len(curves))
            curves.append((f'{display[arm]}-{lam_tag(lam)}', dirs[arm], lam,
                           COLORS[i % len(COLORS)], STYLES[j % len(STYLES)]))
    conds = list(cfg['conditions'])
    mosaics = plot_mod.compare(curves, cfg, out, conds, fit_arms=fit_arms)
    missing_runs = sum(not st.has(x[-1]) for x in links)
    if missing_runs:
        _log(f'report {name}: {missing_runs} of {len(links)} runs not in {st.root} yet; '
             'their table cells are left blank')
    write_summary(cfg, [(a, c, l, s, dirs[a]) for a, c, l, s, _ in links], out)
    return report_mod.task_report(cfg, name, [(a, s, k, dirs[a]) for a, s, k in arm_list], out,
                                  display, mosaics, fit_lams)


def report_all(tasks, out_dir, store=None, pdf=True, title=None, names=None, lam_fit=None):
    """One results report for several tasks (``tasks``: ``[(cfg, name)]``):
    each task's figures and tables in ``out_dir/<name>/``, then
    ``out_dir/results.tex`` (and its PDF when ``pdf``), a part per task.
    A task with no run in the store yet is left out. Returns the .tex path,
    or None if no task has a run."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    for cfg, name in tasks:
        have, total = present(cfg, store)
        if not have:
            _log(f'report: {name} left out (none of its {total} runs in the store yet)')
            continue
        parts.append((name, report(cfg, name, out_dir / name, store, names, lam_fit)))
    if not parts:
        _log('report: no task has a run in the store; nothing built')
        return None
    out = report_mod.combined_report(parts, out_dir, pdf=pdf, log=_log, title=title)
    _log(f'report: {out}')
    return out


def run_experiment(exp, workers=None, fresh=False, pdf=True):
    """Every task's grid of experiment ``exp`` (``experiment.load``), only
    the cells not in its store, then its combined report."""
    for cfg, name in exp['tasks']:
        grid(cfg, name, workers, fresh, store=exp['store'])
    return report_all(exp['tasks'], exp['report'], store=exp['store'], pdf=pdf, title=exp['title'],
                      names=exp['names'], lam_fit=exp['lam_fit'])
