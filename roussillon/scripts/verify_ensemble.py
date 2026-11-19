"""Independently verify a finished ensemble batch and summarise its results.

Read-only for the batch; writes ``verification.json`` into it (refuses to overwrite).
Run after the analysis job, on a compute node (reads all 100 fields):

    sbatch --mem-per-cpu=8G --wrap "python scripts/verify_ensemble.py output/ensemble_<stamp>"

The ensemble's analysis job already runs it (with ``--reference $REFERENCE_RUNS``
when that variable is set in site.env).

Checks, recomputed from the raw ``field.npy`` files rather than taken from analyze.py:

* each field's SHA256 equals its record; 100 distinct fields; seeds paired 0..49;
* ``plot_arrays.npz``: facies counts at the plotted layers, the representative
  member's layers and both vertical sections are identical to the fields;
* ``plot_metadata.json`` ensemble proportions equal the mean of ``proportions.csv``;
* all six figure types exist as PNG and PDF;
* optionally, bit-identity with a reference ensemble (``--reference``) by hash.

Reported statistics: bottom-layer (layer 0) and whole-volume alluvial-fan
fractions per strategy, and wall-time / peak-RSS summaries from the records.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from common import INACTIVE, N_SEEDS, STRATEGIES, load, seed_for

FAN = 4
FIGURES = [
    "realization_layers",
    "facies_probabilities",
    "entropy_with_vertical_sampling",
    "entropy_without_vertical_sampling",
    "facies_proportions",
    "paired_vertical_sections",
]


def summary(values):
    v = np.asarray(values, float)
    return {
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "min": float(v.min()),
        "max": float(v.max()),
        "n": int(v.size),
    }


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("batch", type=Path, help="output/ensemble_<stamp> folder")
    p.add_argument("--reference", type=Path, help="Folder of reference run folders")
    a = p.parse_args()
    batch = a.batch.resolve()
    out = batch / "verification.json"
    if out.exists():
        raise SystemExit(f"{out} exists; not overwriting")
    h = load()
    db = np.load(batch / "analysis/plot_arrays.npz", allow_pickle=False)
    meta = json.loads((batch / "analysis/plot_metadata.json").read_text())
    layers = [int(x) for x in db["layers"]]
    selected = int(meta["selected_index"])
    checks, stats, reference = {}, {}, {"identical": 0, "different": [], "missing": []}
    hashes = set()
    proportions = list(csv.DictReader((batch / "analysis/proportions.csv").open()))

    for k, strategy in enumerate(STRATEGIES):
        counts = np.zeros_like(db["counts"][k])
        bottom_fan, volume_fan, elapsed, rss, cpu_ratio = [], [], [], [], []
        for i in range(N_SEEDS):
            run = batch / "runs" / f"i{i:03d}_{strategy}_t{meta.get('threads', 28)}"
            if not run.is_dir():
                run = next((batch / "runs").glob(f"i{i:03d}_{strategy}_t*"))
            rec = json.loads((run / "record.json").read_text())
            assert rec["seed"] == seed_for(i) and rec["strategy"] == strategy, run
            f = np.load(run / "field.npy", allow_pickle=False)
            digest = h.array_sha256(f)
            assert digest == rec["field_sha256"], run
            hashes.add(digest)
            active = f != INACTIVE
            for c in range(counts.shape[0]):
                counts[c] += f[layers] == c
            bottom_fan.append(float(np.mean(f[0][active[0]] == FAN)))
            volume_fan.append(float(np.mean(f[active] == FAN)))
            elapsed.append(rec["elapsed_seconds_end_to_end"] / 60)
            rss.append(rec.get("max_rss_platform_units", rec.get("max_rss_kib_process")) / 1024**2)
            cpu_ratio.append(rec["user_cpu_seconds"] / rec["elapsed_seconds_end_to_end"])
            if i == selected:
                checks[f"representative_layers_{strategy}"] = (
                    bool(np.array_equal(db["representative_layers"], f[layers])) if k == 0 else None
                )
                checks[f"section_yz_{strategy}"] = bool(
                    np.array_equal(db["sections_yz"][k], f[:, :, int(meta["section_x_index"])])
                )
                checks[f"section_xz_{strategy}"] = bool(
                    np.array_equal(db["sections_xz"][k], f[:, int(meta["section_y_index"]), :])
                )
            if a.reference:
                ref = a.reference / f"i{i:03d}_{strategy}_t8" / "record.json"
                if not ref.is_file():
                    reference["missing"].append(str(ref))
                elif json.loads(ref.read_text())["field_sha256"] == digest:
                    reference["identical"] += 1
                else:
                    reference["different"].append(run.name)
        checks[f"counts_{strategy}"] = bool(np.array_equal(counts, db["counts"][k]))
        rows = [r for r in proportions if r["strategy"] == strategy]
        csv_mean = {
            str(c): float(np.mean([float(r[f"facies_{c}"]) for r in rows])) for c in range(6)
        }
        label = strategy.replace("_", " ")
        checks[f"proportions_panel_{strategy}"] = bool(
            np.allclose(
                [meta["proportions"][label][str(c)] for c in range(6)],
                [csv_mean[str(c)] for c in range(6)],
                rtol=0,
                atol=1e-12,
            )
        )
        stats[strategy] = {
            "bottom_layer_fan_fraction": summary(bottom_fan),
            "whole_volume_fan_fraction": summary(volume_fan),
            "whole_volume_facies_fractions_mean": csv_mean,
            "elapsed_minutes_end_to_end": summary(elapsed),
            "peak_rss_gib": summary(rss),
            "user_cpu_over_wall": summary(cpu_ratio),
        }

    checks["distinct_fields"] = len(hashes)
    checks["figures_png_pdf_present"] = all(
        (batch / "plots" / f"{name}.{ext}").is_file() for name in FIGURES for ext in ("png", "pdf")
    )
    result = {
        "batch": str(batch),
        "selected_index": selected,
        "selected_seed": seed_for(selected),
        "checks": checks,
        "all_checks_pass": all(v is not False for v in checks.values() if not isinstance(v, int))
        and checks["distinct_fields"] == 2 * N_SEEDS,
        "statistics": stats,
    }
    if a.reference:
        result["reference"] = {"path": str(a.reference.resolve()), **reference}
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
