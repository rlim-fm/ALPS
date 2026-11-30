"""Command line.

    python -m alps experiment experiments/alps.yaml [--tasks "parrot"] [--workers N] [key=value ...]
        every task's grid (only the runs not in the store yet), then the report
    python -m alps grid --experiment E --task T [--shard i/n] [--seeds a:b] [--count]
                        [--todo-out FILE | --todo FILE] [key=value ...]
        one task's grid, or a shard of it (Slurm array tasks)
    python -m alps report --experiment E [--tasks "parrot"] [--no-pdf] [key=value ...]
        the report alone, rebuilt from the run store
    python -m alps figures --experiment E [--tasks "parrot"] [--sampler-task cameraman]
        the paper's figures, from the run store
    python -m alps files --experiment E [--all-pt]
        the store files the report and figures read, one per line (rsync --files-from)

``key=value`` overrides a config entry by its dotted path, the value parsed as
YAML (``optim.epochs=300``, ``seeds=2``, ``conditions=[clean]``), over every
task. ``--store DIR`` points any command at another run store.
"""
import argparse
from pathlib import Path

import yaml


def _merge(base, over):
    """``over`` laid over ``base``, mappings merged key by key."""
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def read_config(path):
    """The YAML at ``path``; a top-level ``base: other.yaml`` (relative to its
    directory) is read first and this file laid over it."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    base = cfg.pop('base', None)
    if base is not None:
        cfg = _merge(read_config(path.parent / base), cfg)
    return cfg


def load_config(path, overrides=()):
    cfg = read_config(path)
    for item in overrides:
        key, _, value = item.partition('=')
        if not _:
            raise SystemExit(f'override {item!r} is not key=value')
        node, parts = cfg, key.split('.')
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(value)
    return cfg


def _experiment(a):
    from alps import experiment
    exp = experiment.load(a.experiment, a.overrides)
    if a.store:
        exp['store'] = Path(a.store)
    return exp


def cmd_experiment(a):
    from alps import experiment, pipeline
    exp = _experiment(a)
    exp['tasks'] = experiment.subset(exp, a.tasks)
    if a.out:
        exp['report'] = Path(a.out)
    pipeline.run_experiment(exp, a.workers, a.fresh, pdf=not a.no_pdf)


def cmd_grid(a):
    from alps import experiment, pipeline
    exp = _experiment(a)
    cfg = experiment.task(exp, a.task)
    seeds = pipeline.parse_seeds(a.seeds) if a.seeds else None
    if a.count:
        print(len(pipeline.cells(cfg, seeds)))
    elif a.todo_out:
        print(pipeline.write_todo(cfg, a.todo_out, exp['store'], seeds))
    else:
        shard = pipeline.parse_shard(a.shard) if a.shard else None
        pipeline.grid(cfg, a.task, a.workers, a.fresh, store=exp['store'], shard=shard,
                      seeds=seeds, todo=a.todo)


def cmd_report(a):
    from alps import experiment, pipeline
    exp = _experiment(a)
    pipeline.report_all(experiment.subset(exp, a.tasks), a.out or exp['report'], store=exp['store'],
                        pdf=not a.no_pdf, title=exp['title'], names=exp['names'],
                        lam_fit=exp['lam_fit'])


def cmd_figures(a):
    from alps import experiment, figures
    exp = _experiment(a)
    out = Path(a.out) if a.out else exp['report'] / 'figures'
    for p in figures.figures(experiment.subset(exp, a.tasks), out, exp['store'], exp['names'],
                             exp['lam_fit'], sampler_task=a.sampler_task, epochs=a.epochs):
        print(p)


def cmd_files(a):
    from alps import experiment, pipeline
    exp = _experiment(a)
    names = {}
    for cfg, _ in experiment.subset(exp, a.tasks):
        names.update(dict.fromkeys(pipeline.store_files(cfg, None if a.all_pt else (0,))))
    print('\n'.join(names))


def cmd_show(a):
    from alps import experiment
    exp = _experiment(a)
    print({'tasks': ' '.join(n for _, n in experiment.subset(exp, a.tasks)),
           'report': exp['report'], 'store': exp['store'], 'name': exp['name']}[a.what])


def main(argv=None):
    p = argparse.ArgumentParser(prog='alps')
    sub = p.add_subparsers(dest='cmd', required=True)

    def common(s, positional=False, overrides=True):
        if positional:
            s.add_argument('experiment', metavar='EXPERIMENT', help='experiments/<name>.yaml')
        else:
            s.add_argument('--experiment', required=True, help='experiments/<name>.yaml')
        s.add_argument('--store', help="the run store (default: the experiment's)")
        s.set_defaults(takes_overrides=overrides)
        if overrides:
            s.epilog = 'Any number of key=value config overrides may follow, applied to every task.'

    s = sub.add_parser('experiment', help="every task's grid, then the report")
    common(s, positional=True)
    s.add_argument('--tasks', help='a subset of its tasks, space-separated')
    s.add_argument('--workers', type=int, help='default: allocated CPUs (CPU), else 1')
    s.add_argument('--fresh', action='store_true', help='retrain runs already in the store')
    s.add_argument('--out', help="the report directory (default: the experiment's)")
    s.add_argument('--no-pdf', action='store_true', help='write the LaTeX without compiling it')
    s.set_defaults(fn=cmd_experiment)

    s = sub.add_parser('grid', help="train one task's grid (or a shard of it)")
    common(s)
    s.add_argument('--task', required=True, help="the experiment's task")
    s.add_argument('--workers', type=int, help='default: allocated CPUs (CPU), else 1')
    s.add_argument('--fresh', action='store_true', help='retrain runs already in the store')
    s.add_argument('--shard', metavar='i/n', help='train only cells i, i+n, i+2n, ...')
    s.add_argument('--seeds', metavar='a:b', help='only seed indices a <= s < b')
    s.add_argument('--count', action='store_true', help='print the number of cells and exit')
    s.add_argument('--todo-out', metavar='FILE',
                   help='write the cells not in the store to FILE, print their number and exit')
    s.add_argument('--todo', metavar='FILE', help='train (a --shard of) the cells listed in FILE')
    s.set_defaults(fn=cmd_grid)

    s = sub.add_parser('report', help='the results report, rebuilt from the run store')
    common(s)
    s.add_argument('--tasks', help='a subset of its tasks, space-separated')
    s.add_argument('--out', help="default: the experiment's report directory")
    s.add_argument('--no-pdf', action='store_true', help='write the LaTeX without compiling it')
    s.set_defaults(fn=cmd_report)

    s = sub.add_parser('figures', help="the paper's figures, from the run store")
    common(s)
    s.add_argument('--tasks', help='a subset of its tasks, space-separated')
    s.add_argument('--out', help="default: <the experiment's report directory>/figures")
    s.add_argument('--sampler-task', help='the image under the sampler figure (default: the first task)')
    s.add_argument('--epochs', type=int, nargs='+', default=[0, 200, 400, 1000],
                   help='the epochs the sampler figure shows (default: 0 200 400 1000)')
    s.set_defaults(fn=cmd_figures)

    s = sub.add_parser('files', help='list the store files the report and figures read (for rsync)')
    common(s)
    s.add_argument('--tasks', help='a subset of its tasks, space-separated')
    s.add_argument('--all-pt', action='store_true',
                   help="every run's predictions (.pt), not only seed 0's")
    s.set_defaults(fn=cmd_files)

    s = sub.add_parser('show', help='print one setting of an experiment (for scripts)')
    s.add_argument('what', choices=('tasks', 'report', 'store', 'name'))
    common(s, overrides=False)
    s.add_argument('--tasks', help='a subset of its tasks, space-separated')
    s.set_defaults(fn=cmd_show)

    # key=value overrides may come anywhere among the options.
    a, rest = p.parse_known_args(argv)
    bad = [r for r in rest if r.startswith('-') or '=' not in r or not a.takes_overrides]
    if bad:
        p.error(f'unrecognized arguments: {" ".join(bad)}')
    a.overrides = rest
    a.fn(a)


if __name__ == '__main__':
    main()
