"""One run: a full-batch SIREN fit plus a smoothness penalty on a batch.

Every epoch is one Adam step on

    loss = MSE(f(x_train), y_train)               (the whole training set)
         + lam * penalty(f, b)                     (b: a batch of B points)

``penalty.kind`` picks the penalty:

* ``gradient``: mean_c mean_{x in b} ||grad_x f_c(x)||^2, the input gradient
  by autodiff (``create_graph``, so the penalty is differentiable in the
  weights): a Monte-Carlo H^1 seminorm;
* ``variance_sigma2``: mean_c Var_{x in b} f_c(x) / sigma^2, the batch's
  prediction variance over the Gaussian sampler's scheduled sigma: for small
  sigma, ~ mean_c ||grad f_c||^2 around the anchor. With the ``uniform``
  sampler sigma^2 is the constant ``penalty.sigma2`` (default 1/d).

``penalty.sampler`` picks the batch b:

* ``uniform``: B i.i.d. training pixels (``sampling.UniformBatchSampler``);
* ``gaussian``: a continuous anchor uniform on the pixel grid's box and B
  points anchor + N(0, sigma^2 I) (``sampling.GaussianBatchSampler``), sigma
  annealed from ``sigma_hot`` to ``sigma_cold`` on a log-cosine path over the
  first ``anneal_epochs`` epochs (default: the whole run), then held.

``penalty.anchors`` (default 1): with K > 1 the batch is K groups of
round(B / K) points, one independent anchor each, and the penalty is computed
within each group; ``penalty.reduce: mean`` averages it over the groups (so
lam stays on one group's scale), ``sum`` (default) adds them.

lam = 0 is the control; the sampler is still drawn, from its own stream, so
it changes nothing else.

Randomness: ``seed`` is the run's seed index; the init, the data
perturbation and the batches each draw from their own stream of the config's
``seed`` (``seeding``), so a run is a function of the config and the index.

Each epoch logs the loss, its two terms, both penalty kinds on the batch
(``penalty_<kind>``, so the control can be read against either), sigma (inf
for the uniform batch), the rate and the clean-eval PSNR; the SR PSNRs every
``sr_every`` epochs and at the last. The weights at the best clean-eval PSNR
are kept, and both the final and the best model's predictions are returned.

With ``ckpt`` (a path), the whole state is saved there every
``checkpoint_every`` seconds (config, default 600) and a progress line is
printed; a restarted run resumes from it (``progress.Checkpointer``).
"""
import copy
import math

import torch

from alps import data as data_mod
from alps import models, progress, sampling, seeding


def device(name):
    """``name`` if available, else cuda, else cpu."""
    if name == 'mps' and torch.backends.mps.is_available():
        return torch.device('mps')
    if name.startswith('cuda') and torch.cuda.is_available():
        return torch.device(name)
    if name == 'cpu':
        return torch.device('cpu')
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


@torch.no_grad()
def predict(model, x, chunk=65536):
    return torch.cat([model(x[i:i + chunk]) for i in range(0, len(x), chunk)])


def derivatives(model, x, chunk=16384):
    """The input gradient ``(N, 2)`` and Laplacian ``(N,)`` of the fit's
    grey level g = mean_c f_c at ``x``, by autodiff (as in SIREN's
    gradient / Laplacian fits), in the units of the coordinates."""
    grads, laps = [], []
    with torch.enable_grad():
        for i in range(0, len(x), chunk):
            xc = x[i:i + chunk].detach().requires_grad_(True)
            g = model(xc).mean(dim=1)
            gr, = torch.autograd.grad(g.sum(), xc, create_graph=True)
            lap = sum(torch.autograd.grad(gr[:, j].sum(), xc, retain_graph=j + 1 < xc.shape[1])[0][:, j]
                      for j in range(xc.shape[1]))
            grads.append(gr.detach().cpu())
            laps.append(lap.detach().cpu())
    return torch.cat(grads), torch.cat(laps)


SAMPLERS = ('gaussian', 'uniform')
KINDS = ('variance_sigma2', 'gradient')
REDUCES = ('sum', 'mean')


def sampler_of(p):
    """The penalty block's sampler."""
    s = p.get('sampler', 'uniform')
    if s not in SAMPLERS:
        raise ValueError(f'penalty.sampler must be one of {SAMPLERS}, got {s!r}')
    return s


def lams_for(cfg, kind):
    """The lam grid of a penalty kind: ``lams`` is one list for every kind,
    or a mapping ``{kind: [...]}`` (the kinds' scales differ)."""
    lams = cfg['lams']
    if isinstance(lams, dict):
        lams = lams[kind]
    return [float(l) for l in lams]


def _variance(model, xb, reduce):
    """mean_c Var_{x in b} f_c(x) on a batch (B, d), or within each group of
    a grouped batch (K, m, d), summed (``reduce: sum``) or averaged over groups."""
    if xb.dim() == 3:
        K, m, dim = xb.shape
        out = model(xb.reshape(K * m, dim)).reshape(K, m, -1)
        v = out.var(dim=1, unbiased=False).mean(dim=1)
        return {'sum': 1.0, 'mean': 1.0 / K}[reduce] * v.sum()
    return model(xb).var(dim=0, unbiased=False).mean()


def penalty(model, xb, kind, differentiable=True, reduce='sum', sigma=None):
    """``xb`` (B, d): the kind on the batch. ``xb`` (K, m, d): the kind
    within each of the K groups, summed (or averaged) over groups.
    ``sigma``: the batch's sigma, needed by ``variance_sigma2``."""
    if kind == 'variance_sigma2':
        if sigma is None or not math.isfinite(sigma) or sigma <= 0:
            raise ValueError(f'variance_sigma2 needs a finite sigma > 0, got {sigma!r}')
        return _variance(model, xb, reduce) / sigma ** 2
    if kind != 'gradient':
        raise ValueError(f'penalty.kind must be one of {KINDS}, got {kind!r}')
    if xb.dim() == 3:
        # A per-point mean, so a group's mean is the flat mean over its
        # points; the sum over groups is K x the flat mean.
        K, m, dim = xb.shape
        scale = {'sum': 1.0, 'mean': 1.0 / K}[reduce]
        return scale * K * penalty(model, xb.reshape(K * m, dim), kind, differentiable)
    xb = xb.detach().requires_grad_(True)
    out = model(xb)
    sq = []
    for c in range(out.shape[1]):
        g, = torch.autograd.grad(out[:, c].sum(), xb, create_graph=differentiable,
                                 retain_graph=True)
        sq.append((g ** 2).sum(dim=1).mean())
    return torch.stack(sq).mean()


def warmup_epochs(optim):
    """Epochs of linear warmup: ``optim.warmup`` (a fraction of ``epochs``,
    default 0) of them, rounded."""
    w = float(optim.get('warmup', 0) or 0)
    if not 0 <= w < 1:
        raise ValueError(f'optim.warmup must be a fraction in [0, 1), got {w}')
    return round(w * int(optim['epochs']))


LR_SCHEDULES = ('constant', 'cosine')


def lr_at(optim, ep):
    """Adam's rate at epoch ``ep`` (0-based): ``lr * (ep + 1) / W`` over the
    first W = ``warmup_epochs`` epochs, then, by ``optim.schedule``,
    ``constant`` (default) ``lr``, or ``cosine``
    ``lr * (1 + cos(pi * (ep - W) / (E - W))) / 2`` down towards 0 at E =
    ``epochs``. A function of the epoch alone, so a resumed run steps at the
    same rates."""
    lr, w, E = float(optim['lr']), warmup_epochs(optim), int(optim['epochs'])
    if ep < w:
        return lr * min(1.0, (ep + 1) / w)
    sched = optim.get('schedule', 'constant')
    if sched == 'constant':
        return lr
    if sched == 'cosine':
        return lr * 0.5 * (1 + math.cos(math.pi * (ep - w) / (E - w)))
    raise ValueError(f'optim.schedule must be one of {LR_SCHEDULES}, got {sched!r}')


def run(cfg, condition, lam, seed, dev, ckpt=None, label=''):
    st = seeding.streams(cfg, seed)
    seeding.deterministic(st['global'])
    d = data_mod.build(cfg['image'], condition, st['data'])
    m, o, p = cfg['model'], cfg['optim'], cfg['penalty']
    model = seeding.build_seeded(st['init'], lambda: models.build_siren(
        2, 3, width=m['width'], depth=m['depth'], omega0=m['omega0'],
        omega_hidden=m['omega_hidden'], bias_init=m['bias_init'])).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr_at(o, 0))
    epochs = int(o['epochs'])
    N = len(d['x_tr'])
    B = max(1, round(p['batch'] * N))
    which, kind = sampler_of(p), p.get('kind', 'gradient')
    if kind not in KINDS:
        raise ValueError(f'penalty.kind must be one of {KINDS}, got {kind!r}')
    K = int(p.get('anchors', 1))
    if K < 1:
        raise ValueError(f'penalty.anchors must be >= 1, got {K}')
    m_per = max(1, round(B / K))
    reduce = p.get('reduce', 'sum')
    if reduce not in REDUCES:
        raise ValueError(f'penalty.reduce must be one of {REDUCES}, got {reduce!r}')
    # variance_sigma2's sigma: the gaussian sampler's scheduled one, or the
    # uniform sampler's constant sqrt(penalty.sigma2) (default sigma^2 = 1/d).
    sigma2_uniform = float(p.get('sigma2', 1.0 / d['x_tr'].shape[1]))
    if not sigma2_uniform > 0:
        raise ValueError(f'penalty.sigma2 must be > 0, got {sigma2_uniform}')
    sigma_of = lambda T: T if which == 'gaussian' else math.sqrt(sigma2_uniform)
    if which == 'gaussian':
        hot, cold = float(p['sigma_hot']), float(p['sigma_cold'])
        sampler = sampling.GaussianBatchSampler(d['x_lr'].min(0).values, d['x_lr'].max(0).values,
                                                B, hot, seed=st['batch'])
    else:
        if K > 1:
            raise ValueError('the uniform sampler takes one anchor (penalty.anchors = 1)')
        if p.get('replacement', 'within') != 'within':
            raise ValueError(f'penalty.replacement must be within, got {p["replacement"]!r}')
        sampler = sampling.UniformBatchSampler(d['x_tr'], B, seed=st['batch'])
    schedule = p.get('schedule', 'cosine')
    if schedule != 'cosine':
        raise ValueError(f'penalty.schedule must be cosine, got {schedule!r}')
    # Anneal over the first A epochs only, then hold the cold end (default: the whole run).
    A = int(p.get('anneal_epochs') or epochs)
    if A < 1:
        raise ValueError(f'penalty.anneal_epochs must be >= 1, got {A}')

    def anneal_at(ep):
        """sigma at epoch ep (gaussian sampler)."""
        return sampling.anneal_temperature(hot, cold, min(ep, A - 1), A)

    x_tr, y_tr = d['x_tr'].to(dev), d['y_tr'].to(dev)
    x_lr, y_lr = d['x_lr'].to(dev), d['y_lr'].to(dev)
    srs = {f: (v['x'].to(dev), v['y'].to(dev)) for f, v in d['sr'].items()}
    psnr = data_mod.psnr
    hist = {k: [] for k in ('train_loss', 'mse', 'penalty', 'T', 'psnr_clean',
                            *(f'penalty_{k}' for k in KINDS))}
    hist['sr_epoch'], hist['lr_epoch'] = [], []
    hist['sr_factors'] = sorted(srs)
    for f in srs:
        hist[f'psnr_sr{f}'] = []
    best = (-1.0, None, -1)
    sr_every = int(cfg['sr_every'])
    pool = torch.arange(N)
    cp = progress.Checkpointer(ckpt, cfg.get('checkpoint_every', 600),
                               label or f'{which}-{kind} {condition} lam {lam:g} seed {seed}', epochs)
    state = cp.load()
    if state is not None:
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        sampler.rng.set_state(state['rng'])
        hist, best = state['hist'], tuple(state['best'])

    def snapshot():
        return {'epoch': ep + 1, 'model': model.state_dict(), 'opt': opt.state_dict(),
                'rng': sampler.rng.get_state(), 'hist': hist, 'best': best}

    # In the clean and gaussian conditions the training inputs are the eval
    # lattice, so epoch ep's training forward is the clean prediction of the
    # iterate after step ep - 1 (no dropout or norm layers): its PSNR, and the
    # best-iterate check, are taken from it one epoch late instead of from a
    # second forward. The last iterate gets its own forward after the loop.
    # Keyed on the history's length, so a resume never skips or repeats an epoch.
    shared = torch.equal(x_tr, x_lr)

    def record_clean(p, at):
        nonlocal best
        hist['psnr_clean'].append(p)
        if p > best[0]:
            best = (p, copy.deepcopy(model.state_dict()), at)

    for ep in range(cp.start_ep, epochs):
        T = math.inf if which == 'uniform' else anneal_at(ep)
        sampler.set_temperature(T)
        if K > 1:
            xb = sampler.draw_groups(K, m_per)[0].to(dev)
        elif which == 'gaussian':
            xb = sampler.draw_batch()[0].to(dev)
        else:
            xb = x_tr[sampler.draw_batch(pool)[0].to(dev)]
        model.train()
        out = model(x_tr)
        if shared and ep > 0 and len(hist['psnr_clean']) == ep - 1:
            record_clean(psnr(out.detach(), y_lr), ep - 1)
        mse = torch.mean((out - y_tr) ** 2)
        pen = penalty(model, xb, kind, differentiable=lam > 0, reduce=reduce, sigma=sigma_of(T))
        loss = mse + lam * pen if lam > 0 else mse
        opt.zero_grad(set_to_none=True)
        loss.backward()
        rate = lr_at(o, ep)
        for g in opt.param_groups:
            g['lr'] = rate
        opt.step()
        model.eval()
        if not shared:
            record_clean(psnr(predict(model, x_lr), y_lr), ep)
        p_clean = hist['psnr_clean'][-1] if hist['psnr_clean'] else float('nan')
        for k, v in (('train_loss', loss), ('mse', mse), ('penalty', pen)):
            hist[k].append(float(v.detach()))
        hist['T'].append(T)
        hist['lr_epoch'].append(rate)
        # Both kinds on this batch (the trained one is 'penalty'), so a
        # control can be read against either arm.
        for k in KINDS:
            v = pen if k == kind else penalty(model, xb, k, differentiable=False, reduce=reduce,
                                              sigma=sigma_of(T))
            hist[f'penalty_{k}'].append(float(v.detach()))
        if ep % sr_every == 0 or ep == epochs - 1:
            hist['sr_epoch'].append(ep)
            for f, (x, y) in srs.items():
                hist[f'psnr_sr{f}'].append(psnr(predict(model, x), y))
        cp.tick(ep, snapshot, f'clean {p_clean:.2f} dB (best {best[0]:.2f} @{best[2]})')
    last = len(hist['train_loss']) - 1
    if len(hist['psnr_clean']) < last + 1:   # shared: the last iterate
        model.eval()
        record_clean(psnr(predict(model, x_lr), y_lr), last)

    def images():
        """Predictions at every eval, and the grey level's gradient
        (``grad_<key>``) and Laplacian (``lap_<key>``) there."""
        out = {}
        for key, x in (('clean', x_lr), *((f'sr{f}', x) for f, (x, _) in srs.items())):
            out[key] = predict(model, x).cpu()
            out[f'grad_{key}'], out[f'lap_{key}'] = derivatives(model, x)
        return out

    final = images()
    hist['lr'], hist['warmup_epochs'] = float(o['lr']), warmup_epochs(o)
    hist['lr_schedule'] = o.get('schedule', 'constant')
    model.load_state_dict(best[1])
    best_imgs = images()
    hist['best_epoch'] = best[2]
    hist['best_psnr_clean'] = best[0]
    hist['final_psnr_clean'] = hist['psnr_clean'][-1]
    for f, (_, y) in srs.items():
        hist[f'best_psnr_sr{f}'] = psnr(best_imgs[f'sr{f}'], d['sr'][f]['y'])
        hist[f'final_psnr_sr{f}'] = hist[f'psnr_sr{f}'][-1]
    hist['B'] = B
    hist['anchors'], hist['points_per_anchor'] = K, (m_per if K > 1 else B)
    hist['reduce'] = reduce
    hist['schedule'], hist['anneal_epochs'] = schedule, A
    hist['sampler'], hist['kind'] = which, kind
    if kind == 'variance_sigma2' and which == 'uniform':
        hist['sigma2'] = sigma2_uniform
    hist['seed'], hist['seed_index'], hist['streams'] = seeding.base_seed(cfg), seed, st
    return hist, final, best_imgs, d
