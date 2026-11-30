"""The paper's figures, as PDFs sized for a two-column page.

* ``sampler.pdf``: one ALPS draw (16 anchors, each with its group of
  points) at a few epochs of the annealed arm, over the training image: the
  batch the penalty sees as sigma shrinks. The draws are the training run's
  own (the same batch stream, replayed epoch by epoch).
* ``<task>/curves_<cond>.pdf``: test PSNR per epoch at every eval, the
  control and every arm at every lam, seed mean +- sd.
* ``<task>/fits_<cond>_<x>.pdf``: the ground truth and the training data,
  then the best-epoch and final seed-0 fits of the control and of each arm
  at its fit lam, with their PSNR.

``figures`` writes them all from the run store: the curves need every run's
history (``.json``), the fits the seed-0 predictions (``.pt``).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from alps import data as data_mod  # noqa: E402
from alps import pipeline, plot as plot_mod, sampling, seeding, store as store_mod, train  # noqa: E402

TEXTWIDTH = 7.0   # inches: a two-column page's full width
plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7,
                     'xtick.labelsize': 6, 'ytick.labelsize': 6, 'legend.fontsize': 6,
                     'pdf.fonttype': 42})


def sampler_draws(cfg, arm, seed, epochs):
    """``{epoch: (sigma, points (K, m, 2), anchors (K, 2))}``: the batches
    ``train.run`` draws for ``arm`` at seed index ``seed`` at each of
    ``epochs``, replayed from the run's batch stream (a gaussian arm)."""
    _, sampler, kind = next(a for a in pipeline.arms(cfg) if a[0] == arm)
    c = pipeline.arm_config(cfg, sampler, kind, arm)
    p, epochs_total = c['penalty'], int(c['optim']['epochs'])
    if p['sampler'] != 'gaussian':
        raise SystemExit(f'{arm}: the sampler figure needs a gaussian arm')
    d = data_mod.build(c['image'], 'clean', seeding.streams(c, seed)['data'])
    B = max(1, round(p['batch'] * len(d['x_tr'])))
    K = int(p['anchors'])
    m = max(1, round(B / K))
    hot, cold = float(p['sigma_hot']), float(p['sigma_cold'])
    A = int(p.get('anneal_epochs') or epochs_total)
    s = sampling.GaussianBatchSampler(d['x_lr'].min(0).values, d['x_lr'].max(0).values, B, hot,
                                      seed=seeding.streams(c, seed)['batch'])
    out = {}
    for ep in range(max(epochs) + 1):
        sigma = sampling.anneal_temperature(hot, cold, min(ep, A - 1), A)
        s.set_temperature(sigma)
        if K > 1:
            pts, anchors = s.draw_groups(K, m)
        else:
            pts, anchors = s.draw_batch()
            pts, anchors = pts[None], anchors[None]
        if ep in epochs:
            out[ep] = (sigma, pts.numpy(), anchors.numpy())
    return out, d


def sampler_figure(cfg, arm, out, epochs=(0, 200, 400, 1000), seed=0, lim=1.5):
    """``out`` (PDF): the draws of ``sampler_draws`` over the clean training
    image, a panel per epoch, the domain box outlined."""
    draws, d = sampler_draws(cfg, arm, seed, sorted(epochs))
    fig, axes = plt.subplots(1, len(epochs), figsize=(TEXTWIDTH, TEXTWIDTH / len(epochs) + 0.3))
    colors = plt.get_cmap('tab20')(np.linspace(0, 1, 20))
    for ax, ep in zip(np.atleast_1d(axes), sorted(epochs)):
        sigma, pts, anchors = draws[ep]
        ax.imshow(np.clip(d['lr'], 0, 1), extent=(-1, 1, 1, -1), interpolation='nearest', alpha=0.55)
        ax.plot([-1, 1, 1, -1, -1], [-1, -1, 1, 1, -1], color='k', lw=0.5)
        for k in range(len(pts)):
            ax.scatter(pts[k, :, 0], pts[k, :, 1], s=2, color=colors[k % 20], lw=0)
            ax.scatter(*anchors[k], s=10, color=colors[k % 20], marker='x', lw=0.8)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(lim, -lim)
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f'epoch {ep}, σ = {sigma:.2g}')
    fig.tight_layout(pad=0.2, w_pad=0.4)
    fig.savefig(out)
    plt.close(fig)
    return out


def _runs(st, cfg, arm, cond, lam):
    """The histories (seed order) and the seed-0 ``.pt`` path of one cell."""
    hs, pt = [], None
    for seed in range(int(cfg['seeds'])):
        s = pipeline.cell_spec(cfg, arm, cond, lam, seed)
        if st.has(s):
            hs.append(json.loads(st.path(s, 'json').read_text()))
            if seed == 0 and st.path(s, 'pt').exists():
                pt = st.path(s, 'pt')
    return hs, pt


def _entries(cfg, names, lam_fit=None, every_lam=True):
    """``[(label, arm, lam, color, linestyle)]``: the control, then each arm
    at every lam (``every_lam``) or at its fit lam."""
    arm_list = pipeline.arms(cfg)
    display = pipeline.arm_names(cfg, names)
    out = [('control', arm_list[0][0], 0.0, 'k', '-')]
    for i, (arm, _, kind) in enumerate(arm_list):
        lams = [l for l in train.lams_for(cfg, kind) if l > 0]
        fit = (lam_fit or {}).get(kind, lams[len(lams) // 2])
        for j, lam in enumerate(lams):
            if every_lam or lam == float(fit):
                out.append((f'{display[arm]}-{pipeline.lam_tag(lam)}' if len(lams) > 1 else display[arm],
                            arm, lam, pipeline.COLORS[i % 10], pipeline.STYLES[j % 3]))
    return out


def curves_figure(cfg, st, cond, out, names=None):
    """``out`` (PDF): test PSNR per epoch at every eval, seed mean +- sd."""
    rows = [(label, *_runs(st, cfg, arm, cond, lam)[:1], c, ls)
            for label, arm, lam, c, ls in _entries(cfg, names)]
    rows = [r for r in rows if r[1]]
    if not rows:
        return None
    evs = plot_mod.evals(rows[0][1][0])
    fig, axes = plt.subplots(1, len(evs), figsize=(TEXTWIDTH, 2.3))
    for label, hs, c, ls in rows:
        for ax, (_, key, *_r) in zip(axes, evs):
            x = np.arange(len(hs[0][key])) if key == 'psnr_clean' else hs[0]['sr_epoch']
            plot_mod._band(ax, x, [h[key] for h in hs], label, c, ls, 0.8, 0.15)
    for ax, (name, *_r) in zip(axes, evs):
        ax.set_title(f'test PSNR, {name} (dB)')
        ax.set_xlabel('epoch')
        ax.grid(alpha=0.3, lw=0.4)
        # From 10% of the run on: the warmup's climb would flatten the rest.
        lo = min(np.nanmin(np.asarray(l.get_ydata())[np.asarray(l.get_xdata()) >= 0.1 * l.get_xdata()[-1]])
                 for l in ax.get_lines())
        ax.set_ylim(bottom=lo - 0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    ncol = min(len(rows), 3)
    fig.tight_layout(pad=0.2, w_pad=0.6, rect=(0, 0.05 + 0.055 * -(-len(rows) // ncol), 1, 1))
    fig.legend(handles, labels, loc='lower center', ncol=ncol, frameon=False)
    fig.savefig(out)
    plt.close(fig)
    return out


def fits_figures(cfg, st, cond, out_dir, names=None, lam_fit=None):
    """Per eval, ``out_dir/fits_<cond>_<x>.pdf``: a column per run (the
    ground truth and training data first), best fit above final."""
    cols = [(label, *_runs(st, cfg, arm, cond, lam)) for label, arm, lam, *_ in
            _entries(cfg, names, lam_fit, every_lam=False)]
    cols = [(label, hs, pt) for label, hs, pt in cols if pt is not None]
    if not cols:
        return []
    gt = plot_mod.ground_truths(cfg)
    pts = [(label, torch.load(pt), json.loads(Path(pt).with_suffix('.json').read_text()))
           for label, _, pt in cols]
    lr_shape = tuple(pts[0][1]['lr_shape'])
    seen = plot_mod._training_view(pts[0][1], lr_shape)
    written = []
    for name, _, final_key, best_key, key in plot_mod.evals(pts[0][2]):
        g = gt[key]
        x = 'x1' if key == 'clean' else 'x' + name.split('x')[-1]
        n = len(pts) + 1
        w = TEXTWIDTH / n
        fig, axes = plt.subplots(2, n, figsize=(TEXTWIDTH, 2 * w * g.shape[0] / g.shape[1] + 0.9),
                                 squeeze=False)
        panels = [[('ground truth\n', g), (f'training data\n({cond})', seen)]]
        for label, pt, h in pts:
            label = label.replace(',', ',\n', 1) if ',' in label else label + '\n'
            panels.append([(f'{label}\nbest: {h[best_key]:.2f} dB (ep. {h["best_epoch"]})',
                            plot_mod._img(pt['best'][key], g.shape[:2])),
                           (f'{label}\nfinal: {h[final_key]:.2f} dB',
                            plot_mod._img(pt['final'][key], g.shape[:2]))])
        for j, col in enumerate(panels):
            for i, (title, img) in enumerate(col):
                ax = axes[i, j]
                ax.imshow(np.clip(img, 0, 1), interpolation='none')
                ax.set_title(title, fontsize=5.5)
                ax.set_axis_off()
        fig.tight_layout(pad=0.1, h_pad=0.3, w_pad=0.2)
        path = Path(out_dir) / f'fits_{cond}_{x}.pdf'
        fig.savefig(path, dpi=600)
        plt.close(fig)
        written.append(path)
    return written


def figures(tasks, out_dir, store, names=None, lam_fit=None, sampler_task=None,
            sampler_arm='gaussian-multi-anneal1k-variance_sigma2', epochs=(0, 200, 400, 1000)):
    """Every figure of every task into ``out_dir``; the sampler figure on
    ``sampler_task`` (default: the first task). Returns the paths written."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    st = store_mod.Store(store)
    written = []
    scfg = next((c for c, n in tasks if n == sampler_task), None) if sampler_task else tasks[0][0]
    if scfg is None:
        raise SystemExit(f'no task {sampler_task!r}')
    written.append(sampler_figure(scfg, sampler_arm, out_dir / 'sampler.pdf', epochs))
    for cfg, name in tasks:
        d = out_dir / name
        d.mkdir(exist_ok=True)
        for cond in cfg['conditions']:
            p = curves_figure(cfg, st, cond, d / f'curves_{cond}.pdf', names)
            if p is not None:
                written.append(p)
            written += fits_figures(cfg, st, cond, d, names, lam_fit)
    return written
