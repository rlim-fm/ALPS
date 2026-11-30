"""Fetch the task images into ``data/`` and check their sha256.

* ``parrot.png``, ``butterfly.png``: the images WIRE (Saragadam et al.,
  CVPR 2023) uses. Its README links a Dropbox folder for the data; this
  downloads that folder as one zip and keeps these two.
* ``cameraman.png``: scikit-image's ``data.camera()`` (512 x 512, grayscale),
  the file as shipped in scikit-image v0.24.0.

Usage:
    python scripts/fetch_data.py           # download what is missing, then check
    python scripts/fetch_data.py --check   # check only; exit 1 if missing or wrong
"""
import argparse
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / 'data'
WIRE_ZIP = 'https://www.dropbox.com/sh/qhesdb7shqa7rdt/AADQqMNCQ120VJGawX2of8nTa?dl=1'
SKIMAGE_CAMERA = ('https://raw.githubusercontent.com/scikit-image/scikit-image/'
                  'v0.24.0/skimage/data/camera.png')
SHA256 = {'parrot.png': '26af6bcdeea90b9900a021bf20a0550d9a1e107c59b4f05c96e8bccf0ab35db8',
          'butterfly.png': 'de81c82e13d499226fd96505b6a72f59b6b8506c03ff0b6d06b6393d066f68a4',
          'cameraman.png': 'b0793d2adda0fa6ae899c03989482bff9a42d3d5690fc7e3648f2795d730c23a'}
FROM_WIRE = ('parrot.png', 'butterfly.png')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def fetch(url):
    print(f'downloading {url} ...')
    with urllib.request.urlopen(url) as response:
        return response.read()


def download(names):
    DATA_DIR.mkdir(exist_ok=True)
    wire = [n for n in names if n in FROM_WIRE]
    if wire:
        archive = zipfile.ZipFile(io.BytesIO(fetch(WIRE_ZIP)))
        members = {Path(m).name: m for m in archive.namelist()}
        for name in wire:
            if name not in members:
                print(f'not in the folder: {name}')
                continue
            (DATA_DIR / name).write_bytes(archive.read(members[name]))
            print(f'wrote {DATA_DIR / name}')
    if 'cameraman.png' in names:
        (DATA_DIR / 'cameraman.png').write_bytes(fetch(SKIMAGE_CAMERA))
        print(f'wrote {DATA_DIR / "cameraman.png"}')


def check():
    bad = 0
    for name, want in SHA256.items():
        path = DATA_DIR / name
        if not path.exists():
            print(f'missing: {path}')
            bad += 1
        elif sha256(path) != want:
            print(f'sha256 mismatch: {path} ({sha256(path)})')
            bad += 1
        else:
            print(f'ok: {path}')
    return bad


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--check', action='store_true')
    a = p.parse_args()
    if not a.check:
        missing = [n for n in SHA256 if not (DATA_DIR / n).exists()]
        if missing:
            download(missing)
    sys.exit(1 if check() else 0)


if __name__ == '__main__':
    main()
