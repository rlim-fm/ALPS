import math

import numpy as np
import pytest
import torch

from conftest import REPO, TINY

from alps import cli, data, plot, progress, train

IMAGE = {'source': 'synthetic:64x48', 'sidelength': 64, 'downscale': 4,
         'jitter': 0.02, 'noise': 0.1, 'poisson': 30, 'readout': 2}


def tiny(*extra):
    return cli.load_config(REPO / 'configs' / 'parrot.yaml', TINY + list(extra))


def lin():
    m = torch.nn.Linear(2, 3)
    torch.manual_seed(0)
    torch.nn.init.normal_(m.weight)
    return m


def test_conditions_perturb_only_the_training_set():
    clean = data.build(IMAGE, 'clean', 0)
    assert clean['lr_shape'] == (16, 12) and clean['hr_shape'] == (64, 48)
    jit, gau, poi = (data.build(IMAGE, c, 0) for c in ('jitter', 'gaussian', 'poisson'))
    assert not torch.equal(jit['x_tr'], clean['x_tr']) and torch.equal(jit['y_tr'], clean['y_tr'])
    for d in (gau, poi):
        assert torch.equal(d['x_tr'], clean['x_tr']) and not torch.equal(d['y_tr'], clean['y_tr'])
    for d in (jit, gau, poi):
        assert torch.equal(d['x_lr'], clean['x_lr']) and torch.equal(d['y_lr'], clean['y_lr'])
    assert torch.equal(poi['y_tr'], data.build(IMAGE, 'poisson', 0)['y_tr'])


def test_poisson_noise_matches_wire():
    """(Poisson(tau y) + N(0, r^2)) / tau: unbiased, variance y / tau + (r / tau)^2."""
    image = dict(IMAGE, source='synthetic:512x384', sidelength=512, downscale=2)
    y = data.build(image, 'clean', 0)['y_tr'].double()
    e = data.build(image, 'poisson', 0)['y_tr'].double() - y
    assert abs(float(e.mean())) < 3e-3
    assert math.isclose(float((e ** 2).mean()), float((y / 30 + (2 / 30) ** 2).mean()), rel_tol=0.03)


def test_gradient_penalty_is_the_input_gradient():
    # f(x) = (a.x, |x|^2, 0): |grad f_0|^2 = |a|^2, |grad f_1|^2 = 4|x|^2, |grad f_2|^2 = 0.
    a = torch.tensor([3.0, -1.0])
    model = lambda x: torch.stack([x @ a, (x ** 2).sum(1), torch.zeros(len(x))], dim=1)
    x = torch.randn(50, 2)
    assert torch.isclose(train.penalty(model, x, 'gradient'), (10.0 + 4 * (x ** 2).sum(1).mean()) / 3)


def test_gradient_penalty_is_differentiable_in_the_weights():
    m = torch.nn.Linear(2, 3)
    train.penalty(m, torch.randn(10, 2), 'gradient').backward()   # = mean_c |W_c|^2
    assert torch.allclose(m.weight.grad, 2 * m.weight.detach() / 3)


def test_variance_sigma2_is_the_within_group_variance_over_sigma2():
    model, xb = lin(), torch.randn(4, 10, 2)
    per_group = [model(xb[k]).var(dim=0, unbiased=False).mean() for k in range(4)]
    got = train.penalty(model, xb, 'variance_sigma2', reduce='mean', sigma=0.5)
    assert torch.isclose(got, sum(per_group) / 4 / 0.25)
    shifted = xb + torch.tensor([[[0., 0.]], [[50., 0.]], [[0., -80.]], [[9., 9.]]])
    assert torch.isclose(train.penalty(model, shifted, 'variance_sigma2', reduce='mean', sigma=0.5),
                         got, rtol=1e-4)
    with pytest.raises(ValueError):
        train.penalty(model, xb, 'variance_sigma2', sigma=0.0)


def test_grouped_gradient_mean_is_the_mean_of_group_means():
    model, xb = lin(), torch.randn(4, 10, 2)
    want = sum(train.penalty(model, xb[k], 'gradient') for k in range(4)) / 4
    assert torch.isclose(train.penalty(model, xb, 'gradient', reduce='mean'), want)


def test_warmup_then_cosine():
    o = {'lr': 1e-4, 'warmup': 0.05, 'schedule': 'cosine', 'epochs': 8000}
    assert train.warmup_epochs(o) == 400
    assert math.isclose(train.lr_at(o, 0), 1e-4 / 400) and math.isclose(train.lr_at(o, 399), 1e-4)
    assert math.isclose(train.lr_at(o, 400), 1e-4)
    assert math.isclose(train.lr_at(o, 4200), 5e-5) and train.lr_at(o, 7999) < 1e-9


def test_derivatives_match_closed_form():
    class F(torch.nn.Module):
        def forward(self, x):
            g = torch.sin(2 * x[:, 0]) * torch.cos(3 * x[:, 1])
            return torch.stack([g, 2 * g, 0 * g], dim=1)   # channel mean = g

    x = torch.rand(1000, 2) * 2 - 1
    grad, lap = train.derivatives(F(), x, chunk=300)
    g = torch.sin(2 * x[:, 0]) * torch.cos(3 * x[:, 1])
    gx = 2 * torch.cos(2 * x[:, 0]) * torch.cos(3 * x[:, 1])
    gy = -3 * torch.sin(2 * x[:, 0]) * torch.sin(3 * x[:, 1])
    assert torch.allclose(grad, torch.stack([gx, gy], 1), atol=1e-5)
    assert torch.allclose(lap, -13 * g, atol=1e-4)


def test_fd_derivatives_match_closed_form():
    H, W = 85, 128
    xy = data.lattice(H, W).reshape(H, W, 2)
    g = np.sin(2 * xy[..., 0]) * np.cos(3 * xy[..., 1])
    mag, lap = plot.fd_derivatives(np.repeat(g[..., None], 3, axis=2), plot._spacing((H, W), (H, W)))
    gx = 2 * np.cos(2 * xy[..., 0]) * np.cos(3 * xy[..., 1])
    gy = -3 * np.sin(2 * xy[..., 0]) * np.sin(3 * xy[..., 1])
    inner = (slice(2, -2), slice(2, -2))
    assert np.allclose(mag[inner], np.hypot(gx, gy)[inner], atol=0.01)
    assert np.allclose(lap[inner], -13 * g[inner], atol=0.05)


def test_the_control_ignores_the_sampler():
    cfg = tiny()
    dev = train.device('cpu')
    runs = []
    for sampler, kind in (('uniform', 'gradient'), ('gaussian', 'variance_sigma2')):
        cfg['penalty'].update(sampler=sampler, kind=kind)
        runs.append(train.run(cfg, 'clean', 0.0, 0, dev)[0]['train_loss'])
    assert runs[0] == runs[1]


def test_sigma_follows_the_anneal_and_is_held_after_it():
    cfg = tiny('optim.epochs=10', 'penalty.sampler=gaussian', 'penalty.anneal_epochs=4')
    h = train.run(cfg, 'clean', 1e-4, 0, train.device('cpu'))[0]
    assert h['T'][0] == 1.0 and math.isclose(h['T'][3], 1e-5) and h['T'][3:] == [h['T'][3]] * 7
    cold = tiny('penalty.sampler=gaussian', 'penalty.sigma_hot=1e-5')
    ts = train.run(cold, 'clean', 1e-4, 0, train.device('cpu'))[0]['T']
    assert len(set(ts)) == 1 and math.isclose(ts[0], 1e-5)


class Killed(Exception):
    pass


@pytest.mark.parametrize('sampler,kind', [('uniform', 'gradient'), ('gaussian', 'variance_sigma2')])
def test_a_resumed_run_matches_an_uninterrupted_one(tmp_path, monkeypatch, sampler, kind):
    cfg = tiny('optim.epochs=8', 'checkpoint_every=1e-9', f'penalty.sampler={sampler}',
               f'penalty.kind={kind}')
    dev = train.device('cpu')
    ref_hist, ref_final, ref_best, _ = train.run(cfg, 'gaussian', 0.1, 0, dev)
    ck = tmp_path / 'run.ckpt'
    real = progress.Checkpointer.tick

    def tick(self, ep, state_fn, status=''):
        real(self, ep, state_fn, status)
        if ep == 3:
            raise Killed
    with monkeypatch.context() as m:
        m.setattr(progress.Checkpointer, 'tick', tick)
        with pytest.raises(Killed):
            train.run(cfg, 'gaussian', 0.1, 0, dev, ckpt=ck)
    assert torch.load(ck, weights_only=False)['epoch'] == 4
    hist, final, best, _ = train.run(cfg, 'gaussian', 0.1, 0, dev, ckpt=ck)
    for k in ('train_loss', 'psnr_clean', 'psnr_sr4', 'best_epoch'):
        assert hist[k] == ref_hist[k]
    assert torch.equal(final['clean'], ref_final['clean']) and torch.equal(best['sr4'], ref_best['sr4'])
