"""Check the 100 full-volume fields of one ensemble batch and derive plot inputs.

QA per field: success, zero hard-data mismatches, INV1 trend applied to all
110 layers, shape/dtype/mask/facies codes and the recorded field hash. All
records must come from the same GSTools versions and thread count, and every
(seed, strategy) pair must appear exactly once.

Outputs in ``--output`` (must not exist yet):

* ``proportions.csv``: whole-volume facies fractions per model.
* ``timings.csv``: wall time, CPU time and peak RSS per model, from the records.
* ``plot_arrays.npz`` + ``plot_metadata.json``: compact inputs for
  ``plot_results.py`` (facies counts for layers 0/20/40/60, representative
  member layers and two vertical sections).

The representative member is the with-vertical-sampling model whose facies
proportions are closest to the ensemble median, with each facies scaled by its
inter-quartile range. Its index and seed are written to the metadata.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from common import (
    GRID_SHAPE,
    INACTIVE,
    N_FACIES,
    N_LAYERS,
    N_SEEDS,
    STRATEGIES,
    load,
    options,
    science_config,
    seed_for,
)

LAYERS = [0, 20, 40, 60]
SECTION_X = 203
SECTION_Y = 252
#: Loading data does not use the DS thread count; any value gives identical arrays.
UNUSED_THREADS = 1


def collect_records(runs):
    """Map (seed, strategy) -> (run folder, record), rejecting duplicates."""
    records = {}
    for path in sorted(runs.glob("*/record.json")):
        rec = json.loads(path.read_text())
        key = (rec.get("seed"), rec.get("strategy"))
        if key in records:
            raise RuntimeError(f"Duplicate run identity {key}")
        records[key] = (path.parent, rec)
    if len(records) != len(STRATEGIES) * N_SEEDS:
        raise RuntimeError(f"Expected 100 run records in {runs}, found {len(records)}")
    for key in ("requested_threads", "gstools", "gstools_core"):
        values = {str(r.get(key, r.get("runtime", {}).get(key))) for _, r in records.values()}
        if len(values) != 1:
            raise RuntimeError(f"Runs mix different {key}: {sorted(values)}")
    return records


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True, help="Folder with the 100 run folders")
    p.add_argument("--output", type=Path, required=True, help="New analysis folder")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)

    h = load()
    data = h.load_hess_data(options(h, a.archive, science_config(), UNUSED_THREADS))
    active = data.sim_grid
    strategies = list(STRATEGIES)
    records = collect_records(a.runs)

    rows, timings, allcounts = [], [], []
    for strategy in strategies:
        counts = np.zeros((N_FACIES, len(LAYERS), *GRID_SHAPE[1:]), np.uint16)
        for i in range(N_SEEDS):
            job, r = records[(seed_for(i), strategy)]
            assert r["success"] and r["hard_mismatches"] == 0, job
            assert r["trend_variant"] == "INV1" and r["trend_hook_calls"] == N_LAYERS, job
            f = np.load(job / "field.npy", mmap_mode="r", allow_pickle=False)
            assert f.shape == GRID_SHAPE and f.dtype == np.uint8, job
            assert np.array_equal(f != INACTIVE, active) and np.all(f[active] < N_FACIES), job
            assert h.array_sha256(f) == r["field_sha256"], job
            for c in range(N_FACIES):
                counts[c] += f[LAYERS] == c
            fractions = np.bincount(f[active], minlength=N_FACIES) / active.sum()
            rows.append(
                {
                    "strategy": strategy,
                    "index": i,
                    "seed": r["seed"],
                    **{f"facies_{c}": float(fractions[c]) for c in range(N_FACIES)},
                }
            )
            timings.append(
                {
                    "strategy": strategy,
                    "index": i,
                    "seed": r["seed"],
                    "threads": r.get("requested_threads"),
                    "hostname": r.get("hostname"),
                    "elapsed_seconds_end_to_end": r.get("elapsed_seconds_end_to_end"),
                    "elapsed_seconds_simulation": r.get("elapsed_seconds_simulation"),
                    "user_cpu_seconds": r.get("user_cpu_seconds"),
                    "max_rss_kib": r.get("max_rss_platform_units", r.get("max_rss_kib_process")),
                }
            )
        assert np.all(counts.sum(axis=0)[active[LAYERS]] == N_SEEDS)
        allcounts.append(counts)

    for name, table in [("proportions.csv", rows), ("timings.csv", timings)]:
        with (a.output / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=table[0].keys())
            w.writeheader()
            w.writerows(table)

    # Representative member: median/IQR distance on with-VS facies proportions.
    x = np.array(
        [
            [r[f"facies_{c}"] for c in range(N_FACIES)]
            for r in rows
            if r["strategy"] == strategies[0]
        ]
    )
    scale = np.subtract(*np.percentile(x, [75, 25], axis=0))
    scale = np.where(scale > 0, scale, 1)
    selected = int(np.argmin(np.linalg.norm((x - np.median(x, axis=0)) / scale, axis=1)))
    fields = [
        np.load(records[(seed_for(selected), s)][0] / "field.npy", mmap_mode="r")
        for s in strategies
    ]

    summary = {
        s: {
            "facies_proportions": {
                str(c): float(np.mean([r[f"facies_{c}"] for r in rows if r["strategy"] == s]))
                for c in range(N_FACIES)
            }
        }
        for s in strategies
    }
    props = h.facies_proportion_panel_data(data, h.Domain(0, 0, 0, *active.shape), summary)
    np.savez_compressed(
        a.output / "plot_arrays.npz",
        counts=np.stack(allcounts),
        active=active[LAYERS],
        layers=LAYERS,
        selected_index=selected,
        representative_layers=fields[0][LAYERS],
        sections_yz=np.stack([f[:, :, SECTION_X] for f in fields]),
        sections_xz=np.stack([f[:, SECTION_Y, :] for f in fields]),
    )
    metadata = {
        "strategies": strategies,
        "n": N_SEEDS,
        "selected_index": selected,
        "proportions": props,
        "conditioning_population": (
            "rows inside rectangular grid bounds; includes inactive rows; no deduplication"
        ),
        "selected_seed": seed_for(selected),
        "selection_rule": (
            "argmin over with_vertical_sampling members of the L2 norm of "
            "(facies fractions - ensemble median) / IQR"
        ),
        "section_x_index": SECTION_X,
        "section_y_index": SECTION_Y,
    }
    (a.output / "plot_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
