"""The LaTeX results report, rebuilt from what is on disk.

One document (``results.tex`` / ``.pdf``), a section per task (image) and
in it, per condition, a table of every arm x lam against the control, the
training and test curves, and the seed-0 fit mosaics with their gradient and
Laplacian companions; brief captions only.

Statistics. Seeds are paired across arms: a seed fixes the initialization and
the data perturbation, so an arm's run and the control's at the same seed
differ only by the penalty. Each table cell gives the seed mean +- sd of the
final model's PSNR and, for an arm, the mean paired difference from the
control (arm - control, in dB); it is starred when a one-sample t-test on the
per-seed differences gives p < 0.05 after a Holm correction over the arm's
lams (per condition and eval).
"""
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy import stats as sps

from alps import latex, plot as plot_mod, train

ALPHA = 0.05


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%S')


def git_state(repo):
    """``{'git_sha', 'git_dirty'}`` of ``repo``, empty outside a repository."""
    try:
        sha = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'],
                                    cwd=repo, capture_output=True, text=True).stdout.strip())
        return {'git_sha': sha, 'git_dirty': dirty}
    except (OSError, subprocess.CalledProcessError):
        return {}


def holm(pvalues):
    """Holm step-down adjustment; NaNs stay NaN and are not counted."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full(len(p), np.nan)
    idx = [i for i in range(len(p)) if math.isfinite(p[i])]
    m = len(idx)
    running = 0.0
    for rank, i in enumerate(sorted(idx, key=lambda i: p[i])):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def paired(arm_vals, ctrl_vals):
    """Mean paired difference over the seeds both have, the t-test p, and n."""
    common = sorted(set(arm_vals) & set(ctrl_vals))
    d = np.array([arm_vals[s] - ctrl_vals[s] for s in common], dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        return {'diff': math.nan, 'p': math.nan, 'n': 0}
    m = float(d.mean())
    if n < 2 or float(d.std(ddof=1)) == 0:
        return {'diff': m, 'p': math.nan, 'n': n}
    return {'diff': m, 'p': float(sps.ttest_1samp(d, 0.0).pvalue), 'n': n}


def _summary(v):
    a = np.array(list(v.values()), dtype=float)
    return {'mean': float(a.mean()) if len(a) else math.nan,
            'sd': float(a.std()) if len(a) > 1 else math.nan, 'n': len(a)}


def task_report(cfg, name, arm_dirs, out_dir, display, mosaics, fit_lams):
    """The template context of one task's part. ``arm_dirs``: ``[(arm,
    sampler, kind, run_dir)]``, the control's runs in the first; ``display``:
    ``{arm: display name}``; ``mosaics``: the paths ``plot.compare`` wrote;
    ``fit_lams``: ``{kind: lam}`` the mosaics show. Graphics paths are
    relative to the combined report's directory (``out_dir``'s parent)."""
    out_dir = Path(out_dir)
    ctrl_dir = arm_dirs[0][3]
    conds = list(cfg['conditions'])
    seeds = list(range(int(cfg['seeds'])))

    def hist(d, cond, lam, seed):
        fp = Path(d) / f'{cond}_lam{lam:g}_s{seed}.json'
        return json.loads(fp.read_text()) if fp.exists() else None

    H = {}
    for cond in conds:
        for seed in seeds:
            h = hist(ctrl_dir, cond, 0.0, seed)
            if h is not None:
                H[('control', cond, 0.0, seed)] = h
            for arm, _, kind, d in arm_dirs:
                for lam in (l for l in train.lams_for(cfg, kind) if l > 0):
                    h = hist(d, cond, lam, seed)
                    if h is not None:
                        H[(arm, cond, lam, seed)] = h
    sample = next(iter(H.values()))
    evs = plot_mod.evals(sample)
    head = evs[-1]

    def vals(arm, cond, lam, key):
        out = {}
        for s in seeds:
            h = H.get((arm, cond, lam, s))
            if h is not None and key in h and math.isfinite(h[key]):
                out[s] = h[key]
        return out

    def best_epoch(arm, cond, lam):
        eps = [H[(arm, cond, lam, s)]['best_epoch'] for s in seeds if (arm, cond, lam, s) in H]
        return float(np.mean(eps)) if eps else math.nan

    tables = {}
    for cond in conds:
        ctrl = {e[0]: vals('control', cond, 0.0, e[2]) for e in evs}
        rows = [{'name': 'control', 'lam': 0.0, 'control': True,
                 'cells': [dict(_summary(ctrl[e[0]]), diff=math.nan, sig=False) for e in evs],
                 'best': _summary(vals('control', cond, 0.0, head[3])),
                 'best_epoch': best_epoch('control', cond, 0.0)}]
        for arm, _, kind, _ in arm_dirs:
            lams = [l for l in train.lams_for(cfg, kind) if l > 0]
            per_eval = []
            for e in evs:
                tests = [paired(vals(arm, cond, lam, e[2]), ctrl[e[0]]) for lam in lams]
                for t, p in zip(tests, holm([t['p'] for t in tests])):
                    t['p'] = p
                per_eval.append(tests)
            for j, lam in enumerate(lams):
                cells = []
                for i, e in enumerate(evs):
                    t = per_eval[i][j]
                    cells.append(dict(_summary(vals(arm, cond, lam, e[2])), diff=t['diff'],
                                      sig=math.isfinite(t['p']) and t['p'] < ALPHA))
                rows.append({'name': display[arm], 'arm': arm, 'lam': lam, 'control': False,
                             'cells': cells, 'best': _summary(vals(arm, cond, lam, head[3])),
                             'best_epoch': best_epoch(arm, cond, lam)})
        tables[cond] = rows

    rel = lambda p: f'{out_dir.name}/{Path(p).name}'
    fits = {}
    for m in mosaics:
        parts = Path(m).stem.split('_')
        view = parts.pop() if parts[-1] in ('grad', 'lap') else 'fit'
        fits.setdefault(parts[-2], []).append((parts[-1], view, rel(m)))
    shown = {display[a].split(',')[0]: fit_lams[k] for a, _, k, _ in arm_dirs}
    fit_lam = ', '.join(f'\\texttt{{{latex.escape(p)}}} $\\lambda$ = {latex.lam(l)}' for p, l in shown.items())
    curves = {c: rel(out_dir / f'compare_curves_{c}.pdf') for c in conds
              if (out_dir / f'compare_curves_{c}.pdf').exists()}
    return {'name': name, 'conds': conds, 'evs': evs, 'head': head, 'tables': tables,
            'curves': curves, 'fits': fits, 'fit_lam': fit_lam, 'seeds': len(seeds)}


def combined_report(parts, out_dir, pdf=True, log=print, title=None):
    """``out_dir/results.tex`` (and its PDF): ``parts`` is ``[(name,
    task_report context)]``, a section each; ``title``: the experiment's
    heading. Returns the .tex path."""
    out_dir = Path(out_dir)
    tex = latex.render('results.tex.j2', title=title or 'Results', created=now(),
                       tasks=[t for _, t in parts], alpha=ALPHA)
    path = out_dir / 'results.tex'
    latex.publish(path, tex, pdf=pdf, log=log)
    return path
