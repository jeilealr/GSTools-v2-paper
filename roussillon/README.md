# Roussillon aquifer: conditional 3-D facies ensemble

This folder regenerates the Roussillon example of the paper. It emulates, with GSTools Direct
Sampling, the DeeSse workflow of Dall'Alba et al. (2020) for six facies of the Continental Pliocene
aquifer (Roussillon plain, southern France):

* successive 2-D layer simulations on a flattened grid;
* conditioning on 52 boreholes and geological-map points;
* guidance by an auxiliary trend and rotation maps;
* optional vertical sampling that links adjacent layers.

The workflow produces 100 full 3-D models: 50 seeds with and 50 without vertical sampling, plus their
analysis and figures. Everything runs as SLURM jobs.

```
roussillon/
├── run.sh            the only command you call
├── site.env          the only file you may need to edit (Python, sbatch flags)
├── config/           frozen scientific settings (science.json) and the plot palette
├── input_data/       download.sh; the Zenodo ZIP is stored here
├── scripts/          Python steps called by run.sh (table below)
├── slurm/            the SLURM task script
├── vendor/           frozen Roussillon helper and trend hook (do not edit)
├── results/          figures and tables of the paper (see results/README.md)
└── output/           created by the workflow; one timestamped folder per submission
```

## Quick start (on a SLURM login node)

```bash
./run.sh download    # 1. the published Zenodo archive (131 MiB), MD5-checked
./run.sh check       # 2. Python, GSTools versions, input and SLURM; submits nothing
./run.sh pilot       # 3. 6 single-layer runs + scoring (a few minutes of compute)
./run.sh status      # 4. repeat until it reports "Pilot GO"
./run.sh ensemble    # 5. the 100 models + analysis + figures
./run.sh status      # 6. repeat until 100/100 succeeded and the figures are listed
```

Set `PYTHON_EXEC` and `SBATCH_ARGS` (account, partition, QoS) in `site.env` first. On EVE we used
`SBATCH_ARGS="--partition=compute"`.

`check`, `pilot` and `ensemble` accept the following options:

* `--threads N`: CPU cores and DS threads per model; default 28.
* `--concurrency N`: maximum number of models running at once; default 8.
* `--sbatch-args 'FLAGS'`
* `--archive ZIP`

Each model requests N cores, 1 GB per core and 90 minutes. A full model needs about 1.2 GiB and took
about 1.5 min with 28 threads on an Intel Xeon Gold 6348 node.

## What the stages do

**Pilot.** Simulates the bottom layer for seeds 0, 1 and 2, each with the released trend (RAW) and
with the inverted trend (INV1, below). The scoring job checks every field: mask, facies codes and
exact reproduction of all hard data. It then applies an orientation gate: the mean left-minus-right
alluvial-fan fraction of INV1 must be positive and larger than that of RAW, with at least 2 of 3
INV1 seeds positive. The result (`GO` or `INCONCLUSIVE`) is written to `pilot_metrics.json` and
`PILOT_REPORT.md`.

**Ensemble.** Needs the newest GO pilot made with the same thread count, package versions and input
(or pass `--pilot output/pilot_…`). It runs in three steps:

1. Seed 0 is run with both strategies. Each model must succeed with zero hard-data mismatches within
   60 minutes.
2. The other 98 models follow.
3. One job runs the analysis, the plots and an independent verification from the raw fields.

There are no automatic retries. If a stage fails, the later stages stay pending in SLURM with reason
`DependencyNeverSatisfied`, and `./run.sh status` shows the failing run and its logs.

## Output of a batch (`output/<stage>_<UTC timestamp>/`)

| Path | Content |
|---|---|
| `submission.json` | job IDs, `sbatch` commands, package versions, status |
| `logs/` | SLURM stdout/stderr and `/usr/bin/time -v` per task |
| `runs/<run>/field.npy` | facies, uint8, (z, y, x) = (110, 504, 407); 255 = inactive |
| `runs/<run>/record.json` | seed, settings, host, QA results, timings, peak memory |
| `runs/<run>/aux_trend_trace.jsonl` | per-layer statistics of the trend before and after inversion |
| `analysis/` | `proportions.csv`, `timings.csv`, `plot_arrays.npz`, `plot_metadata.json` |
| `plots/` | the six figures (PNG and PDF) |
| `verification.json` | plot arrays recomputed from the raw fields, fan statistics, timings |

The seed of member `i` is `202010 + 1000000·i`. The representative member shown in the figures is
the model with vertical sampling that is closest to the ensemble median of facies proportions.

## Scripts

| Script | Role |
|---|---|
| `scripts/submit_workflow.py` | checks, batch folder, `sbatch` submission with dependencies |
| `scripts/status.py` | read-only batch summary |
| `slurm/workflow_task.sh` | one SLURM task: maps the array index to seed, strategy and variant |
| `scripts/run_ds.py` | one simulation through the frozen helper (`--execute`; dry run otherwise) |
| `scripts/validate_pilot.py` | pilot QA and the GO gate |
| `scripts/analyze.py` | QA of the 100 fields, proportions, timings, compact plot arrays |
| `scripts/plot_results.py` | figures from the compact arrays |
| `scripts/verify_ensemble.py` | independent recheck of a finished batch from the raw fields |
| `scripts/inspect_archive.py` | measures the published archive (`results/ARCHIVE_CHECK.md`) |
| `scripts/common.py` | shared loader, constants, version report |

The figures can be redrawn from the compact arrays in `results/` without simulating:
`python scripts/plot_results.py --results results/analysis --output /tmp/plots`.

## Scientific settings

All settings are in `config/science.json` and are not tuned:

* 24 facies neighbours and 5 trend neighbours;
* radius 20 cells, scan fraction 0.75, threshold 0.05;
* the mean rotation map;
* vertical sampling of facies 1, 2 and 4.

Grid: (z, y, x) = (110, 504, 407), 100 m × 100 m × 2 m, 3,824,771 active cells.

**Inverted trend (INV1).** The released simulation-grid trend decreases from west to east. The
article instead defines the trend as running from the sediment sources in the west to the coast. With
the released trend, the alluvial fans form in the east. INV1 replaces the trend at active cells by
`1 − trend`, after the helper's missing-value fill, without clipping. The training-image trend,
rotation, mask, hard data and DS parameters are unchanged. The inversion is not confirmed as the
original preprocessing.

## Input data

The archive is used unmodified: doi:10.5281/zenodo.4110278, MD5 `4d598a59c64bf5eb28362987dceba432`,
checked before every run. The released files differ in several points from the specifications in the
article. `results/ARCHIVE_CHECK.md` lists each point with the measured values.
