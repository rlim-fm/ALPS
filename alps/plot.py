"""The report's figures.

The evals of a run (``evals``): ``clean x1`` (the clean training-resolution
image at its pixel centres) and ``SR x<f>`` for each SR factor
(``image.sr_factors``).

``compare(arms, ...)`` puts several arms on the same axes: per condition,
``compare_curves_<condition>.pdf`` (the train loss, data MSE and penalty,
and every eval's PSNR per epoch, seed mean +- sd) and per eval a fits mosaic
``compare_fits_<condition>_<eval>.png`` with its gradient and Laplacian
companions (``fits_mosaics``).

Mosaics are pixel-exact: each image is enlarged by an integer nearest-
neighbour zoom to the top SR width (clean x1 by 4, SR x2 by 2, SR x4 by 1 on
the parrot) and drawn at 1 figure pixel per image pixel.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from alps import data as data_mod  # noqa: E402

# ----------------------------------------------------------------------------- helpers

def evals(h):
    """``[(name, curve key, final key, best key, image key)]`` of a history."""
    return [('clean x1', 'psnr_clean', 'final_psnr_clean', 'best_psnr_clean', 'clean'),
            *((f'SR x{f}', f'psnr_sr{f}', f'final_psnr_sr{f}', f'best_psnr_sr{f}', f'sr{f}')
              for f in h['sr_factors'])]


def ground_truths(cfg):
    """``{image key: (H, W, 3) array}`` for every eval."""
    d = data_mod.build(cfg['image'], 'clean', 0)
    gt = {'clean': d['lr']}
    gt.update({f'sr{f}': v['img'] for f, v in d['sr'].items()})
    return gt


def _band(ax, x, ys, label, color, ls='-', lw=1.2, alpha=0.2):
    ys = np.asarray(ys, dtype=float)
    m, s = ys.mean(0), ys.std(0)
    ax.plot(x, m, color=color, ls=ls, lw=lw, label=label)
    ax.fill_between(x, m - s, m + s, color=color, alpha=alpha, lw=0)


def _img(t, shape):
    return np.clip(t.numpy().reshape(*shape, 3), 0, 1)


def _zoom(img, z):
    return np.repeat(np.repeat(img, z, axis=0), z, axis=1) if z > 1 else img


def _training_view(pt, lr_shape):
    """The training data as given, on the clean LR grid: each LR pixel the
    value of its nearest training sample (jitter moves the samples)."""
    from scipy.spatial import cKDTree
    hr_s = tuple(pt['hr_shape'])
    s = hr_s[0] // lr_shape[0]
    hr_xy = data_mod.lattice(*hr_s)
    centres = data_mod.block_centres(hr_xy, *hr_s, s)
    _, nn_ = cKDTree(pt['train_x'].numpy()).query(centres)
    return _img(pt['train_y'][nn_], lr_shape)


def mosaic(rows, path, title=None, fontsize=9):
    """A pixel-exact grid of images: ``rows`` is a list of rows of
    ``(caption, image or None)``. Each image is drawn at 1 figure pixel per
    image pixel, with its caption above it."""
    pad, cap = 10, int(2.6 * fontsize * 1.4) + 4
    head = 48 if title else 0     # room for a two-line title, so companions match
    widths = [sum(img.shape[1] for _, img in r if img is not None) + pad * (len(r) + 1) for r in rows]
    heights = [max([img.shape[0] for _, img in r if img is not None] or [0]) for r in rows]
    W = max(widths)
    H = head + sum(h + cap + pad for h in heights) + pad
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    fig.patch.set_facecolor('white')
    if title:
        fig.text(pad / W, 1 - 8 / H, title, fontsize=fontsize + 2, va='top', ha='left')
    y = head + pad
    for r, h in zip(rows, heights):
        x = pad
        for caption, img in r:
            if img is None:
                continue
            ih, iw = img.shape[:2]
            fig.text((x + 1) / W, 1 - (y + 1) / H, caption, fontsize=fontsize, va='top', ha='left',
                     linespacing=1.25)
            ax = fig.add_axes([x / W, 1 - (y + cap + ih) / H, iw / W, ih / H])
            ax.imshow(np.clip(img, 0, 1), interpolation='nearest', aspect='auto')
            ax.set_axis_off()
            x += iw + pad
        y += cap + h + pad
    fig.savefig(path, dpi=100)
    plt.close(fig)


VIEWS = ('fit', 'grad', 'lap')   # a fits mosaic and its two derivative companions


def _spacing(shape, hr_shape):
    """``(hy, hx)``: the pixel spacing, in domain units, of an eval lattice of
    ``shape`` (block centres of the HR lattice, ``data.lattice``)."""
    (h, w), (H, W) = shape, hr_shape
    return 2 / (H - 1) * (H // h), 2 / (W - 1) * (W // w)


def fd_derivatives(img, spacing):
    """``(|grad g|, lap g)`` of an image's grey level g = mean_c img_c by
    finite differences, as SIREN's ground truths: Sobel for the gradient, the
    3-point second difference per axis for the Laplacian, in domain units."""
    from scipy import ndimage
    g = np.asarray(img, dtype=np.float64).mean(axis=-1)
    hy, hx = spacing
    gy = ndimage.sobel(g, axis=0, mode='nearest') / (8 * hy)
    gx = ndimage.sobel(g, axis=1, mode='nearest') / (8 * hx)
    d2 = lambda ax, h: ndimage.correlate1d(g, [1.0, -2.0, 1.0], axis=ax, mode='nearest') / h ** 2
    return np.hypot(gx, gy), d2(0, hy) + d2(1, hx)


def _colorize(v, view, scale):
    """A derivative field as RGB: |grad| in grey on [0, scale]; the Laplacian
    diverging (blue < 0 < red) on [-scale, scale]."""
    if view == 'grad':
        return np.repeat(np.clip(v / scale, 0, 1)[..., None], 3, axis=2)
    return plt.get_cmap('RdBu_r')(np.clip(0.5 + 0.5 * v / scale, 0, 1))[..., :3]


def _scale(v):
    """The 99.5th percentile of |v| over its finite values (a diverged run's
    inf or nan pixels would blank the panel), 1 when there are none."""
    a = np.abs(np.asarray(v))
    a = a[np.isfinite(a)]
    return (float(np.percentile(a, 99.5)) if a.size else 0.0) or 1.0


def _fit_field(pt, which, view, key, shape):
    """The run's analytic |grad g| or lap g at one eval, as an (H, W) array,
    or None when the run predates them."""
    k = f'{view}_{key}'
    if k not in pt[which]:
        return None
    t = pt[which][k].numpy()
    return (np.hypot(t[:, 0], t[:, 1]) if view == 'grad' else t).reshape(shape)


def fits_mosaics(entries, cfg, out, cond, stem, gt=None):
    """Per eval, a mosaic of the fits and two companions of the same
    geometry, of the grey level's gradient magnitude and Laplacian (SIREN's
    figure): a ground-truth row, then a row per entry ``(label, pt path)``
    with its best and final fits. Files: ``<stem>_<cond>_<x>.png``, and
    ``..._grad.png`` / ``..._lap.png`` when every run has its derivatives.
    The ground truths' derivatives are finite differences (``fd_derivatives``),
    the fits' analytic (``train.derivatives``). Each panel has its own colour
    scale, its 99.5th percentile of |value| (as SIREN normalizes each panel),
    given in its caption."""
    loaded = []
    for label, pt_path in entries:
        pt_path = Path(pt_path)
        if not pt_path.exists():
            continue
        loaded.append((label, torch.load(pt_path), json.loads(pt_path.with_suffix('.json').read_text())))
    if not loaded:
        return []
    gt = gt if gt is not None else ground_truths(cfg)
    h0, pt0 = loaded[0][2], loaded[0][1]
    lr_shape, hr_shape = tuple(pt0['lr_shape']), tuple(pt0['hr_shape'])
    seen = _training_view(pt0, lr_shape)
    top_w = max(g.shape[1] for k, g in gt.items() if k != 'clean')
    n_ep = lambda h: len(h['train_loss'])
    written = []
    for name, _, final_key, best_key, key in evals(h0):
        g = gt[key]
        z = max(1, top_w // g.shape[1])
        zl = max(1, round(g.shape[1] * z / lr_shape[1]))
        tag = '' if z == 1 else f', pixels x{z}'
        x = 'x1' if key == 'clean' else 'x' + name.split('x')[-1]
        fd_gt = fd_derivatives(g, _spacing(g.shape[:2], hr_shape))
        fd_seen = fd_derivatives(seen, _spacing(lr_shape, hr_shape))
        for view in VIEWS:
            if view == 'fit':
                show = lambda v: (v, '')
                gt_img, seen_img, what = g, seen, ''
            else:
                i = VIEWS.index(view) - 1
                if any(_fit_field(pt, 'best', view, key, g.shape[:2]) is None for _, pt, _ in loaded):
                    continue
                def show(v, view=view):
                    sc = _scale(v)
                    return _colorize(v, view, sc), f'; scale {sc:.3g}'
                gt_img, seen_img, what = fd_gt[i], fd_seen[i], {'grad': '|∇g|, ', 'lap': 'Δg, '}[view]
            (gt_img, gt_sc), (seen_img, seen_sc) = show(gt_img), show(seen_img)
            rows = [[(f'ground truth, {what}{name}\n{g.shape[1]} x {g.shape[0]}{tag}{gt_sc}', _zoom(gt_img, z)),
                     (f'training data ({cond}), {what}\n{lr_shape[1]} x {lr_shape[0]}, pixels x{zl}{seen_sc}',
                      _zoom(seen_img, zl))]]
            for label, pt, h in loaded:
                row = []
                for which, ep, k in (('best', h['best_epoch'], best_key), ('final', n_ep(h) - 1, final_key)):
                    v, sc = show(_img(pt[which][key], g.shape[:2]) if view == 'fit'
                                 else _fit_field(pt, which, view, key, g.shape[:2]))
                    row.append((f'{label} {which} (ep {ep})\n{h[k]:.2f} dB{sc}', _zoom(v, z)))
                rows.append(row)
            if view == 'fit':
                path, title = Path(out) / f'{stem}_{cond}_{x}.png', f'{cond} training data, seed 0: {name} eval'
            else:
                path = Path(out) / f'{stem}_{cond}_{x}_{view}.png'
                title = (f'{cond} training data, seed 0: {name} eval. '
                         + ('|∇g|, grey on [0, scale]' if view == 'grad' else 'Δg, blue < 0 < red on ±scale')
                         + ',\ng = channel mean; scale = each panel\'s 99.5th pct |value|; '
                         'ground truths by finite differences, fits by autodiff')
            mosaic(rows, path, title=title)
            written.append(path)
    return written


def _loss_panels(ax_row, hs, label, color, ls='-', lw=1.2, alpha=0.2):
    """Train loss, data MSE and the run's own penalty."""
    ep = np.arange(len(hs[0]['train_loss']))
    for ax, ys in zip(ax_row, ([h['train_loss'] for h in hs], [h['mse'] for h in hs],
                               [h['penalty'] for h in hs])):
        _band(ax, ep, ys, label, color, ls, lw, alpha)


# ----------------------------------------------------------------------------- several arms

def compare(arms, cfg, out, conds, fit_arms=None):
    """Several arms on the same axes. ``arms``: ``[(label, run_dir, lam,
    color, linestyle)]``. Per condition, ``compare_curves_<cond>.pdf``: the
    losses on top, every eval's PSNR below (seed mean +- sd); and the seed-0
    fits mosaics of the ``fit_arms`` (indices into ``arms``, default all),
    ``compare_fits_<cond>_<x>[_grad|_lap].png``. Returns the mosaics' paths."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    hist = lambda d, cond, lam: [json.loads(p.read_text())
                                 for p in sorted(Path(d).glob(f'{cond}_lam{lam:g}_s*.json'))]
    first = next(h for c in conds for _, d, lam, *_ in arms for h in hist(d, c, lam))
    ev = evals(first)
    for cond in conds:
        ncol = max(3, len(ev))
        fig, axes = plt.subplots(2, ncol, figsize=(7.2, 4.9), squeeze=False)
        for label, d, lam, color, ls in arms:
            hs = hist(d, cond, lam)
            if not hs:
                continue
            _loss_panels(axes[0, :3], hs, label, color, ls, lw=0.9, alpha=0.15)
            for j, (_, key, *_r) in enumerate(ev):
                x = np.arange(len(hs[0][key])) if key == 'psnr_clean' else hs[0]['sr_epoch']
                _band(axes[1, j], x, [h[key] for h in hs], label, color, ls, 0.9, 0.15)
        titles = [['train loss (MSE + λ·penalty)', 'train data MSE', 'penalty'],
                  [f'PSNR, {n} (dB)' for n, *_ in ev]]
        for r in range(2):
            for j in range(ncol):
                ax = axes[r, j]
                if j >= len(titles[r]):
                    ax.set_axis_off()
                    continue
                ax.set_title(titles[r][j], fontsize=8, pad=2)
                ax.tick_params(labelsize=6.5)
                ax.grid(alpha=0.3, lw=0.5)
                ax.set_xlabel('epoch', fontsize=7)
                if r == 0:
                    ax.set_yscale('log')
                else:
                    ax.set_ylim(bottom=17)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        nrow = -(-len(arms) // 3)
        fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.6,
                         rect=(0, (0.1 + 0.14 * nrow) / fig.get_figheight(), 1, 1))
        fig.legend(handles, labels, loc='lower center', ncol=min(len(arms), 3), fontsize=7,
                   frameon=False, bbox_to_anchor=(0.5, 0.0))
        fig.savefig(out / f'compare_curves_{cond}.pdf')
        plt.close(fig)

    gt = ground_truths(cfg)
    picked = [a for k, a in enumerate(arms) if fit_arms is None or k in fit_arms]
    written = []
    for cond in conds:
        written += fits_mosaics([(label, Path(d) / f'{cond}_lam{lam:g}_s0.pt')
                                 for label, d, lam, *_ in picked], cfg, out, cond, 'compare_fits', gt)
    return written
