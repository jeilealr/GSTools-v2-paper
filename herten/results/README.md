# Herten results

The results of the paper: ten realizations of 1000 × 1000 × 140 cells (seeds 20261301–10),
compared with the 20 holdout realizations and with the authors' large realization. They also
include the two-seed `quick` check. All files were written by `./run.sh validate` and
`./run.sh figures`.

| File | Content |
|---|---|
| `big_validation.json` | discrepancies of the 150 tiles to the holdout (median, min, max), targets, copy test, summed discrepancy per realization, best realization |
| `big_vs_simbig.json` | the same measures for the tiles of the authors' large realization, and the whole-domain comparison |
| `big_per_facies.csv` | mean facies proportion and intrinsic connectivity per facies: training image, DS tiles, holdout |
| `big_runs.csv` | wall time, peak memory and CPU of the timing runs (see below) |
| `quick_*` | the same tables for the `quick` case (2 realizations of 320 × 200 × 140) |
| `figures/big_blocks` | paper figure: training image, published and simulated large realization (best of the ten, seed 20261304) |
| `figures/big_checks` | paper figure: proportions, vertical profiles and connectivity of the 150 tiles, the 15 tiles of the published large realization and the holdout |
| `figures/big_checks_full` | the same checks for whole 1000 × 1000 × 140 domains |
| `figures/big_sections`, `figures/big_ensemble` | vertical sections and three realizations side by side |
| `figures/quick_*` | figures of the `quick` case |

Headline numbers (`big`):

* Medians of the 150 tiles vs. the holdout: proportions 0.057 (target 0.07), vertical profiles
  0.124 (0.17), connectivity 0.067 (0.09). All targets are met.
* Summed discrepancy to the holdout: 0.258 for the DS tiles, 0.255 for the tiles of the
  published large realization.
* Copy test (6 × 6 × 6 blocks found verbatim in the training image): 5.3–6.2 %, compared with
  8.1 % for the published large realization.

**Timings.** `big_runs.csv` lists four runs made with the released code: 3.7–4.0 h and at most
206 GiB per realization with 20 threads on Intel Xeon Gold 6348 nodes. The ten realizations
themselves were produced earlier with a slower version of the GSTools conditioning setup (about
twice the time and 287 GiB). The fields are bit-identical with both versions: all four reruns
(seeds 20261301, 08, 07 and 09) reproduce the original `field.npy` exactly.
