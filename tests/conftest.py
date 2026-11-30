from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EXPERIMENT = REPO / 'experiments' / 'alps.yaml'
# A tiny version of every task: a synthetic image, few epochs, a small network.
TINY = ['image.source=synthetic:64x48', 'image.sidelength=64', 'seeds=2', 'optim.epochs=6',
        'model.width=16', 'model.depth=2', 'sr_every=2', 'device=cpu', 'penalty.multi_anchors=2',
        'conditions=[clean,jitter]']
