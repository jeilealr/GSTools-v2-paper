# Herten aquifer analog: unconditional 3-D Direct Sampling

This folder regenerates the Herten example of the paper. Bayer et al. (2015) published 100
unconditional 3-D realizations of the Herten gravel aquifer analog, each 320 × 200 × 140 cells
(16 × 10 × 7 m at 0.05 m resolution), plus one large realization of 1000 × 1000 × 140 cells, with
ten hydrofacies.

The workflow has four steps:

1. Take one published realization (`sim_003`) as a 3-D training image.
2. Simulate ten fields of the size of the authors' large realization (1000 × 1000 × 140 cells) with
   GSTools Direct Sampling (DSBC, Rust backend).
3. Compare them with 20 other published realizations (`sim_021`–`sim_040`, the holdout). The holdout
   was not used to choose any setting.
4. For the large case, also compare them with the authors' large realization.

```
herten/
├── run.sh            the only command you call
├── site.env          the only file you may need to edit (Python, sbatch flags, paths)
├── config/           herten_v4.json: DS settings, cases, validation targets
├── herten3d/         Python package (simulation, diagnostics, validation, figures)
├── slurm/            job script used by './run.sh submit'
├── input_data/       download.sh and the SHA-256 list of the files used
├── tests/            unit tests (./run.sh test)
├── results/          figures and tables of the paper (see results/README.md)
└── output/           created by the workflow
```

## Quick start

```bash
./run.sh download          # Herten-analog.zip from PANGAEA (250 MB); unzips 2 folders, checks SHA-256
./run.sh check             # versions, input data, small 3D test with 1 and 4 threads
./run.sh prepare           # training image + statistics of the 20 holdout realizations
./run.sh run quick         # 2 realizations of 320 x 200 x 140 on this machine
./run.sh validate quick    # discrepancies vs the holdout, targets, copy test
./run.sh figures quick
```

On a SLURM cluster, use `./run.sh submit CASE` instead of `./run.sh run CASE`. It submits one job
per realization; set `SBATCH_ARGS` in `site.env` first. On EVE we used
`SBATCH_ARGS="--partition=compute --constraint=Gold6348"`. For the `big` case, run
`./run.sh prepare --big` before `validate big`. This adds the statistics of the authors' large
realization.

| Case | Shape (cells) | Seeds | Threads | Peak memory | Paper |
|---|---|---|---:|---:|---|
| `quick` | 320 × 200 × 140 (9 M) | 20261201–02 | 32 | 2.5 GiB (3 min on Gold 6348) | quick check of the setup |
| `big` | 1000 × 1000 × 140 (140 M) | 20261301–10 | 20 | 33 GiB (about 1 h on Gold 6348) | main result: figures `big_blocks`, `big_checks` |

The data and output folders can be moved with `HERTEN_DATA` and `HERTEN_OUTPUT` (see `site.env`).
Results do not depend on the number of threads.

## Method

The settings are in `config/herten_v4.json`:

* Categorical Direct Sampling in best-candidate mode (DSBC, `threshold` None).
* 16 neighbours within 24 cells, scan fraction 4.32 × 10⁻⁴, random path.
* Neighbour distances weighted with power 3.
* A penalty matrix that halves the mismatch cost of facies 1–5.
* A normalized elevation as a second, continuous training-image variable (weight 0.1). It is given
  everywhere on the simulation grid with `set_condition`, while the facies stay unconditioned.

The settings were chosen on published realizations `sim_006`–`sim_020`, never on the holdout.

**Validation.** Each realization is cut into tiles of 320 × 200 × 140 cells (15 per large
realization, 150 in total), and every tile is compared with every holdout realization. The authors'
large realization is cut and compared in the same way. Three discrepancies are computed
(`herten3d/diagnostics.py`):

* total-variation distance of the facies proportions;
* the same distance per horizontal layer (vertical profile);
* the error of the intrinsic connectivity (Renard and Allard 2013), using 6-neighbour adjacency.

The targets are twice the median discrepancy between pairs of holdout realizations. `validate` also
records each realization's median summed discrepancy; `figures` shows the realization with the
lowest one (for `big`: seed 20261304).

**Copy test.** Measures the share of 6 × 6 × 6-cell blocks with more than one facies that occur
verbatim in the training image, compared with the same share for published realizations.

## Data

Bayer, P., Comunian, A., Höyng, D. and Mariethoz, G. (2015): Physicochemical properties and 3D
geostatistical simulations of the Herten and the Descalvado aquifer analogs. PANGAEA,
doi:10.1594/PANGAEA.844167, CC BY 3.0. Only `sim-unc_320x200x140/` and `sim-big_1000x1000x140/` are
used. `input_data/Herten-analog.sha256` lists the 23 files that are read.
