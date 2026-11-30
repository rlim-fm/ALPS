# ALPS

## Abstract

<!-- TODO: abstract -->

## Reproducing the results

**Setup.** Python ≥ 3.10:

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
```

```bash
.venv/bin/python scripts/fetch_data.py
```

```bash
.venv/bin/python -m pytest
```

`fetch_data.py` downloads the three images into `data/` and checks their SHA-256: the parrot
and the butterfly from the data folder linked by WIRE (Saragadam et al., CVPR 2023), and the
cameraman from scikit-image (v0.24.0). The tests include a check that the configs name exactly
the runs reported in the paper (`tests/test_run_ids.py`).

**The experiment** (`experiments/alps.yaml`): a SIREN is fitted to each of three images
(parrot, cameraman, butterfly) under four training conditions (`clean`, coordinate `jitter`,
`gaussian` pixel noise, `poisson` photon noise), 10 seeds each, with 8000 full-batch Adam
steps (peak rate 1e-4, 5% linear warmup, then cosine to 0). Each image has a control
(λ = 0) and three arms:

| arm | penalty | batch | λ |
|---|---|---|---|
| `autograd,uniform` | mean ‖∇ₓf‖² by autodiff | 5% of the training pixels, uniform | 1e-4, 1e-3, 1e-2 |
| `normed-var,gaussian-anneal1k-k16` | Var f / σ² within each of 16 anchor groups | anchor + N(0, σ²I), σ annealed 1 → 1e-5 over the first 1000 epochs, then held | 1e-4 |
| `normed-var,gaussian-cold-k16` | the same | σ held at 1e-5 | 1e-4 |

That is 720 runs (240 per image), all evaluated against clean targets at the training
resolution and at ×2 and ×4 super-resolution. The configs are in `configs/`.

**Locally**, every grid and then the report:

```bash
.venv/bin/python -m alps experiment experiments/alps.yaml
```

`--tasks "cameraman"` runs one image, `--workers N` sets the number of parallel runs (default:
every core), and `key=value` overrides any config entry (`seeds=2`, `optim.epochs=500`) for a
quick look. A run takes on the order of half a core-hour (the `autograd` arm a little more),
so the full experiment is several hundred core-hours. On CPU, one thread per run, every run is
bit-for-bit reproducible.

**On a Slurm cluster:**

```bash
scripts/slurm.sh --plan
```

```bash
scripts/slurm.sh --partition <partition> --cpus 8 --time 24:00:00
```

This submits one job array per image (only the runs not in the store yet), then one report job
once the arrays have finished. `--plan` lists the jobs without submitting anything; anything
else `sbatch` needs goes in `SBATCH_EXTRA` (for example `SBATCH_EXTRA="--account=..."`). Every
run checkpoints every 10 minutes, so resubmitting after a job is killed resumes it.

**The run store.** Every run is filed in `results/` under a hash of the settings it depends on
(`alps/store.py`), so a grid trains only what is missing, and stores from different machines
merge by copying files (`rsync -a a/ b/`). To rebuild the report from an existing store
without training:

```bash
.venv/bin/python -m alps report --experiment experiments/alps.yaml
```

**The report** (`reports/alps/results.pdf`, compiled when `pdflatex` is installed;
`--no-pdf` writes the LaTeX only) has one part per image and, per condition, a table of
final-model PSNR at every eval (seed mean ± sd, with the mean paired difference from the
control and a paired t-test, Holm-corrected over each arm's λs), the training and test curves,
and seed-0 fit mosaics with their gradient and Laplacian. Every run's final and best PSNR, one
row per run, is in `reports/alps/<image>/results_summary.csv`.

## Repository structure

```
configs/             one config per image (cameraman and butterfly inherit parrot.yaml)
experiments/         alps.yaml: the images, the report and the arms' display names
alps/
  train.py           one run: the SIREN fit, the penalties, the schedules
  sampling.py        the uniform and Gaussian penalty batches and the σ anneal
  data.py            the images, the training conditions and the evaluation lattices
  models.py          SIREN
  seeding.py         every random draw from the config's seed
  progress.py        mid-run checkpoints
  store.py           the content-addressed run store
  pipeline.py        the grid (all runs of a config) and the report's assembly
  plot.py            curves and fit mosaics
  report.py          tables, paired statistics and the LaTeX report
  latex.py, templates/results.tex.j2
  experiment.py, cli.py
scripts/
  fetch_data.py      downloads and checks the images
  slurm.sh           submits an experiment to Slurm
tests/
```

## Citation

<!-- TODO: citation -->

```bibtex
```
