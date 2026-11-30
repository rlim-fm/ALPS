import csv
import json
import shutil

import pytest

from conftest import EXPERIMENT, REPO, TINY

from alps import cli, experiment, pipeline, report


def test_the_alps_grid():
    exp = experiment.load(EXPERIMENT)
    assert [n for _, n in exp['tasks']] == ['parrot', 'cameraman', 'butterfly']
    for cfg, _ in exp['tasks']:
        assert [a for a, _, _ in pipeline.arms(cfg)] == [
            'uniform-gradient', 'gaussian-multi-anneal1k-variance_sigma2', 'gaussian-multi-cold-variance_sigma2']
        cells = pipeline.cells(cfg)
        assert len(cells) == 4 * 10 * 6
        lams = {(a, l) for a, _, l, _ in cells}
        assert lams == {('uniform-gradient', 0.0), ('uniform-gradient', 1e-4), ('uniform-gradient', 1e-3),
                        ('uniform-gradient', 1e-2), ('gaussian-multi-anneal1k-variance_sigma2', 1e-4),
                        ('gaussian-multi-cold-variance_sigma2', 1e-4)}
        assert cfg['optim'] == {'lr': 1e-4, 'warmup': 0.05, 'schedule': 'cosine', 'epochs': 8000}
        cold = pipeline.arm_config(cfg, 'gaussian-multi', 'variance_sigma2', 'gaussian-multi-cold-variance_sigma2')
        assert cold['penalty']['sigma_hot'] == cold['penalty']['sigma_cold'] == 1e-5
        assert cold['penalty']['anchors'] == 16 and cold['penalty']['reduce'] == 'mean'
    names = pipeline.arm_names(exp['tasks'][0][0], exp['names'])
    assert list(names.values()) == ['autograd,uniform', 'normed-var,gaussian-anneal1k-k16',
                                    'normed-var,gaussian-cold-k16']


def test_arm_variants_are_checked():
    cfg = cli.load_config(REPO / 'configs' / 'parrot.yaml')
    for bad in ({'variance_sigma2': [{'sampler': 'gaussian', 'penalty': {}}]},
                {'variance_sigma2': [{'sampler': 'gaussian', 'tag': 'x', 'penalty': {'kind': 'gradient'}}]},
                {'variance': ['uniform']}, {'gradient': ['uniform-multi']}):
        cfg['penalties'] = bad
        with pytest.raises(SystemExit):
            pipeline.arms(cfg)


def test_shards_partition_the_grid():
    c = pipeline.cells(experiment.load(EXPERIMENT)['tasks'][0][0])
    for n in (1, 4, 7):
        parts = [c[i::n] for i in range(n)]
        assert sorted(x for p in parts for x in p) == sorted(c)
    for bad in ('5/5', '-1/3'):
        with pytest.raises(SystemExit):
            pipeline.parse_shard(bad)


def test_paired_stats_and_holm():
    t = report.paired({0: 1.0, 1: 2.0, 2: 3.0}, {0: 0.0, 1: 1.5, 2: 2.0, 3: 9.0})
    assert t['n'] == 3 and abs(t['diff'] - 2.5 / 3) < 1e-12 and 0 < t['p'] < 1
    assert list(report.holm([0.01, 0.04, float('nan'), 0.03])[[0, 1, 3]]) == [0.03, 0.06, 0.06]


def test_grid_and_report_end_to_end(tmp_path):
    store, out = tmp_path / 'store', tmp_path / 'report'
    args = ['--experiment', str(EXPERIMENT), '--store', str(store)]
    cli.main(['grid', *args, '--task', 'cameraman', '--todo-out', str(tmp_path / 'todo.json'), *TINY])
    todo = json.loads((tmp_path / 'todo.json').read_text())
    assert len(todo) == 2 * 2 * 6
    cli.main(['grid', *args, '--task', 'cameraman', '--todo', str(tmp_path / 'todo.json'),
              '--shard', '0/2', '--workers', '1', *TINY])
    exp = experiment.load(EXPERIMENT, TINY)
    cfg = experiment.task(exp, 'cameraman')
    assert len(pipeline.missing(cfg, store)) == 12
    cli.main(['experiment', str(EXPERIMENT), *args[2:], '--tasks', 'cameraman', '--workers', '1',
              '--out', str(out), '--no-pdf', *TINY])
    assert not pipeline.missing(cfg, store)
    cli.main(['report', *args, '--tasks', 'cameraman', '--out', str(out), *TINY])
    task = out / 'cameraman'
    for cond in ('clean', 'jitter'):
        assert (task / f'compare_curves_{cond}.pdf').exists()
        for x in ('x1', 'x2', 'x4'):
            for view in ('', '_grad', '_lap'):
                assert (task / f'compare_fits_{cond}_{x}{view}.png').exists()
    rows = list(csv.DictReader(open(task / 'results_summary.csv')))
    assert len(rows) == 24 and {r['arm'] for r in rows} == {
        'control', 'uniform-gradient', 'gaussian-multi-anneal1k-variance_sigma2',
        'gaussian-multi-cold-variance_sigma2'}
    tex = (out / 'results.tex').read_text()
    assert 'normed-var,gaussian-cold-k16' in tex.replace('\\_', '_') and 'control' in tex
    assert 'verdict' not in tex.lower() and 'helped' not in tex.lower()
    if shutil.which('pdflatex'):
        assert (out / 'results.pdf').exists()

    # A copied store with predictions for seed 0 only still reports and plots.
    for f in store.glob('*_s1-*.pt'):
        f.unlink()
    assert not pipeline.missing(cfg, store)
    cli.main(['report', *args, '--tasks', 'cameraman', '--out', str(out), '--no-pdf', *TINY])
    cli.main(['figures', *args, '--tasks', 'cameraman', '--out', str(tmp_path / 'figs'),
              '--sampler-task', 'cameraman', *TINY, '--epochs', '0', '3'])
    figs = tmp_path / 'figs'
    assert (figs / 'sampler.pdf').exists()
    for cond in ('clean', 'jitter'):
        assert (figs / 'cameraman' / f'curves_{cond}.pdf').exists()
        assert (figs / 'cameraman' / f'fits_{cond}_x4.pdf').exists()


def test_the_sampler_figure_shows_the_training_batches(monkeypatch):
    from alps import figures, sampling, train
    exp = experiment.load(EXPERIMENT, TINY + ['optim.epochs=12', 'penalty.multi_anchors=4'])
    cfg = experiment.task(exp, 'cameraman')
    arm = 'gaussian-multi-anneal1k-variance_sigma2'
    seen = []
    real = sampling.GaussianBatchSampler.draw_groups

    def record(self, K, m):
        out = real(self, K, m)
        seen.append((self.sigma, out[0].clone()))
        return out
    monkeypatch.setattr(sampling.GaussianBatchSampler, 'draw_groups', record)
    _, sampler, kind = next(a for a in pipeline.arms(cfg) if a[0] == arm)
    train.run(pipeline.arm_config(cfg, sampler, kind, arm), 'jitter', 1e-4, 1, train.device('cpu'))
    monkeypatch.setattr(sampling.GaussianBatchSampler, 'draw_groups', real)
    draws, _ = figures.sampler_draws(cfg, arm, 1, [0, 5, 11])
    for ep in (0, 5, 11):
        assert draws[ep][0] == seen[ep][0] and (draws[ep][1] == seen[ep][1].numpy()).all()


def test_files_lists_what_the_report_reads():
    cfg = experiment.task(experiment.load(EXPERIMENT), 'parrot')
    files = pipeline.store_files(cfg)
    exts = [f.split('-')[-1].split('.', 1)[1] for f in files]
    assert exts.count('json') == exts.count('spec.json') == 240 and exts.count('pt') == 24
    assert all('_s0-' in f for f in files if f.endswith('.pt'))
