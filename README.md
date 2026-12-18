# GSTools v2 paper: application examples

This repository reproduces the multiple-point statistics (MPS) examples of the GSTools v2 paper.
Both use Direct Sampling in [GSTools](https://github.com/GeoStat-Framework/GSTools) with its
multithreaded Rust backend [GSTools-Core](https://github.com/GeoStat-Framework/GSTools-Core).

| Example | What it shows | Size | Folder |
|---|---|---|---|
| **Roussillon aquifer** (Dall'Alba et al. 2020) | Conditional 3-D facies model built layer by layer from boreholes, geological maps, an auxiliary trend and rotation maps; an ensemble of 100 models on a cluster | 3.8 M active cells per model; 100 models | [`roussillon/`](roussillon/README.md) |
| **Herten aquifer analog** (Bayer et al. 2015) | Unconditional 3-D simulation from a 3-D training image, checked against published realizations | up to 140 M cells per realization | [`herten/`](herten/README.md) |
| **DWD station gap filling** | Multivariate fill of 12–23 h outages of six weather variables at a station, compared with a regression on the neighbouring stations | 256 test gaps at 41 stations; 10 members each | [`gapfill/`](gapfill/README.md) |
| **Landsat to Sentinel-2 downscaling** (Land2Sent, Wang et al. 2026) | 30 m to 10 m downscaling of the residual of a log-linear regression, compared with the regression and a pre-trained RDN | 5 scenes of 480 × 480 pixels; 3 realizations | [`satellite/`](satellite/README.md) |

The Roussillon and Herten folders have their own `run.sh` (the single entry point) and a `site.env`
for local settings; the gap-filling and downscaling folders are plain Python scripts, run in the
order given in their READMEs. Every folder has a `results/` folder with the figures and tables
shown in the paper.

## Computing environment

The results in `results/` were produced, or reproduced bit-identically, on the **EVE** high-performance
computing cluster of the Helmholtz Centre for Environmental Research (UFZ). It runs Rocky Linux 9.8 and SLURM. Only CPU
nodes were used:

| Node type | CPU | Cores | RAM |
|---|---|---:|---:|
| Ice Lake | 2 × Intel Xeon Gold 6348, 2.6 GHz | 56 | 503 GiB |
| Skylake | 2 × Intel Xeon Gold 6148, 2.4 GHz | 40 | 377 GiB or 1.5 TiB |

Software: Python 3.12, NumPy 2.2, SciPy 1.15, GSTools 2.0.0, GSTools-Core 1.4.0. The code needs no
GPU and no EVE-specific feature. It runs on any Linux machine, or any SLURM cluster, with enough
memory:

| Run | Threads | Memory | Time on Gold 6348 |
|---|---:|---:|---:|
| Roussillon, one full model | 28 | 1.2 GiB | about 1.5 min |
| Herten `quick` (320 × 200 × 140) | 32 | 2.5 GiB | 3 min |
| Herten `big` (1000 × 1000 × 140) | 20 | 33 GiB | about 1 h |

Results do not depend on the number of threads.

## Installation

Install GSTools and GSTools-Core as described in the
[GSTools documentation](https://geostat-framework.readthedocs.io/projects/gstools/en/latest/#installation),
then the few other packages:

```bash
pip install -r requirements.txt     # gstools==2.0.0, gstools-core==1.4.0, numpy, scipy, matplotlib, rasterio, pytest
```

Both workflows report the installed versions. If they differ from the ones above, they warn, but
they still run.

## Quick start

```bash
# Roussillon (SLURM cluster)
cd roussillon
./run.sh download        # published Zenodo archive, 131 MiB, MD5-checked
./run.sh check           # software, input data and SLURM; submits nothing
./run.sh pilot           # 6 short bottom-layer runs + GO/NO-GO decision
./run.sh ensemble        # 100 models + analysis + figures

# Herten (one machine or SLURM)
cd herten
./run.sh download        # PANGAEA data, 250 MB, checksums verified
./run.sh prepare         # training image and holdout statistics
./run.sh run quick       # two 320 x 200 x 140 realizations
./run.sh validate quick
./run.sh figures quick
```

Before the first run, set `PYTHON_EXEC` and, on a cluster, `SBATCH_ARGS` in each `site.env`.

## Data

The input data are not stored in this repository. The download scripts fetch them from the
original publications:

* **Roussillon**: Dall'Alba, V. (2020). *Roussillon MPS 2020 dataset Dall'Alba*. Zenodo,
  doi:[10.5281/zenodo.4110278](https://doi.org/10.5281/zenodo.4110278). CC BY 4.0.
  Article: Dall'Alba et al. (2020), *Hydrol. Earth Syst. Sci.* 24, 4997–5013,
  doi:[10.5194/hess-24-4997-2020](https://doi.org/10.5194/hess-24-4997-2020).
* **Herten**: Bayer, P., Comunian, A., Höyng, D. and Mariethoz, G. (2015). PANGAEA,
  doi:[10.1594/PANGAEA.844167](https://doi.org/10.1594/PANGAEA.844167). CC BY 3.0.
  Article: Bayer et al. (2015), *Scientific Data* 2, 150033,
  doi:[10.1038/sdata.2015.33](https://doi.org/10.1038/sdata.2015.33).
* **DWD gap filling**: hourly station observations of the Deutscher Wetterdienst Climate Data Center,
  [opendata.dwd.de](https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/);
  `gapfill/download.py` fetches the listed files and checks their SHA-256.
* **Landsat to Sentinel-2**: the Land2Sent benchmark and RDN weights of Wang et al. (2026), which are
  not redistributed here; see `satellite/README.md` for the expected file layout.

The simulated fields (about 2.2 GB for Roussillon, 1.4 GB for the large Herten case) are not
published. They can be regenerated with the workflows.

## License

LGPL-3.0, the same licence as GSTools (see `LICENSE`). The input data keep their own licences
(above).
