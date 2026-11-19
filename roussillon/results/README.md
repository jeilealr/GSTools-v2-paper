# Roussillon results

These are the results of the 100-model ensemble shown in the paper: 50 seeds with and 50 without
vertical sampling, INV1 trend, 28 threads per model, run on EVE.

| File | Content |
|---|---|
| `summary.json` | headline numbers: fan fractions, runtime per CPU type, thread scaling, pilot decision |
| `analysis/proportions.csv` | whole-volume facies fractions of every model |
| `analysis/timings.csv` | wall time, CPU time and peak memory of every model, with the CPU type |
| `analysis/plot_arrays.npz`, `plot_metadata.json` | compact inputs of the figures (redraw with `scripts/plot_results.py`) |
| `figures/` | realization layers, facies probabilities, entropy, facies proportions, paired vertical sections (PNG and PDF) |
| `ARCHIVE_CHECK.md`, `archive_measurements.json` | article vs. released archive, measured with `scripts/inspect_archive.py` |

Headline numbers:

* All 100 models reproduce the hard data exactly.
* Alluvial fans occupy on average 34.6 % of the bottom layer (range 32.2–37.8 %).
* Over the whole volume, fans occupy 25.7 % with vertical sampling and 25.0 % without.
* The median time per model was 4.9 min on Intel Xeon Gold 6348 nodes (73 models) and 7.1 min on
  Gold 6148 nodes (27 models); peak memory was 1.2 GiB.
* The same model took 38.4 min with 1 thread and 5.5 min with 28 threads, with identical fields.
