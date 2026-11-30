"""The configs must name exactly the runs reported in the paper.

``data/alps_run_ids.json`` lists the store id of every reported run (task,
arm, condition, lam, seed), computed by the code that trained them. If a
change to a config or to ``store.spec`` alters an id, the published run store
no longer matches this repository."""
import json

from conftest import EXPERIMENT, REPO

from alps import experiment, pipeline, store


def test_every_reported_run_keeps_its_id():
    want = {(r['task'], r['arm'], r['cond'], r['lam'], r['seed']): r['id']
            for r in json.loads((REPO / 'tests' / 'data' / 'alps_run_ids.json').read_text())}
    got = {}
    for cfg, name in experiment.load(EXPERIMENT)['tasks']:
        for arm, cond, lam, seed in pipeline.cells(cfg):
            key = (name, 'control' if lam == 0 else arm, cond, lam, seed)
            got[key] = store.run_id(pipeline.cell_spec(cfg, arm, cond, lam, seed))
    assert len(want) == 720
    assert got == want
