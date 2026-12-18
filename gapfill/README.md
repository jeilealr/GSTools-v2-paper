# Filling station outages with Direct Sampling

Hourly gaps at DWD stations are filled with Direct Sampling (`gs.mps`) and
compared with a regression on the neighbouring stations.

## Files

- `download.py`: downloads the DWD zips in `lists/products.json` and checks them against `lists/manifest.json`.
- `data.py`: reads the zips into hourly pools, 2004–2025 (cached in `out/pools.npz`).
- `method.py`: the regression baseline and the Direct Sampling fill of one gap.
- `run.py`: fills every gap of a test set and writes the scores.
- `figures.py`: the workflow, results and example figures.
- `lists/`: the station files and the 256 gaps of the test set D.

## Run

```bash
python download.py zips
python run.py --workers 6 --zips zips
python figures.py --zips zips
```

The download is about 640 MB from the
[DWD Open Data server](https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/).
DWD replaces these files when it updates the archive. A file that is missing
or prints `MISMATCH` is a newer version, and the results may then differ
slightly from the paper.

## Runtime

The zips are read once and cached. The gaps are independent and run in parallel
workers (`--workers`).
Each worker holds all station data in memory (the cache `out/pools.npz` is
about 600 MB), so use fewer workers on a machine with little memory.

## Outputs

- `out/<set>/<gap>.npz`: the DS members (`ds`), the regression (`reg`) and the observations (`truth`) of each gap.
- `results/scores_D.md` and `.json`: the scores table and the numbers of the results figure.
- `results/fig*.pdf` and `.png`: the figures.
