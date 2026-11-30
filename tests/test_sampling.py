import math

import torch

from alps import sampling


def test_anneal_endpoints_and_monotone():
    ts = [sampling.anneal_temperature(1.0, 1e-5, s, 100) for s in range(100)]
    assert ts[0] == 1.0 and math.isclose(ts[-1], 1e-5, rel_tol=1e-12)
    assert all(a > b for a, b in zip(ts, ts[1:]))


def test_uniform_batch_is_a_function_of_its_seed():
    pool = torch.arange(500)
    a, b = (sampling.UniformBatchSampler(torch.rand(500, 2), 40, seed=3) for _ in range(2))
    for _ in range(3):
        (ia, qa), (ib, _) = a.draw_batch(pool), b.draw_batch(pool)
        assert torch.equal(ia, ib) and ia.shape == (40,) and int(ia.max()) < 500
        assert torch.allclose(qa, torch.full((40,), 1 / 500))


def test_gaussian_batch_is_continuous_around_an_anchor_in_the_box():
    s = sampling.GaussianBatchSampler([-1, -1], [1, 1], 2000, 0.1, seed=0)
    pts, anchor = s.draw_batch()
    assert pts.shape == (2000, 2) and (anchor.abs() <= 1).all()
    assert torch.allclose(pts.mean(0), anchor, atol=0.02)
    assert torch.allclose(pts.std(0), torch.full((2,), 0.1), atol=0.01)


def test_gaussian_groups_shape_and_spread():
    s = sampling.GaussianBatchSampler([-1, -1], [1, 1], 1, 1e-3, seed=0)
    pts, anchors = s.draw_groups(16, 34)
    assert pts.shape == (16, 34, 2) and anchors.shape == (16, 2)
    assert (pts - anchors[:, None]).abs().max() < 0.01
