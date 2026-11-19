"""Check the six pilot bottom-layer runs and apply the predeclared GO gate.

Technical checks (every run): record success, seed, threads, trend trace and
field hashes, the exact RAW/INV1 trend digests, shape/dtype/mask/codes and
equality with every hard-data cell.

Orientation gate (descriptive, not predictive validation): the active cells of
layer 0 are split into x terciles. ``orientation = fan fraction (facies 4) in
the left third - fan fraction in the right third``. GO requires a positive
mean INV1 orientation, larger than the RAW mean, and at least 2 of 3 INV1 seeds
positive.

Writes ``pilot_metrics.json`` and ``PILOT_REPORT.md`` into ``--root`` and exits
non-zero if the gate is not GO.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from common import (
    GRID_SHAPE,
    INACTIVE,
    N_FACIES,
    ROOT,
    load,
    options,
    runtime,
    science_config,
    seed_for,
    sha,
)

FAN = 4
PILOT_SEEDS = 3
VARIANTS = ("RAW", "INV1")


def tercile_masks(mask):
    """Left and right thirds of the active cells along x (by cell count)."""
    _, xs = np.where(mask)
    cumulative = np.bincount(xs, minlength=GRID_SHAPE[2]).cumsum()
    left_hi = int(np.searchsorted(cumulative, len(xs) / 3)) + 1
    right_lo = int(np.searchsorted(cumulative, 2 * len(xs) / 3)) + 1
    _, xx = np.indices(mask.shape)
    return mask & (xx < left_hi), mask & (xx >= right_lo), left_hi, right_lo


def check_run(h, folder, index, variant, threads, expected, mask, known, hard, digest):
    """Assert all technical checks for one run and return its field."""
    rec = json.loads((folder / "record.json").read_text())
    lines = (folder / "aux_trend_trace.jsonl").read_text().splitlines()
    assert len(lines) == 1, f"{folder}: expected one trend-trace line"
    trace = json.loads(lines[0])
    field = np.load(folder / "field.npy", allow_pickle=False)

    assert rec["success"] and rec["hard_mismatches"] == 0
    assert rec["trend_hook_calls"] == 1 and rec["mode"] == "layer"
    assert rec["seed"] == seed_for(index) and rec["requested_threads"] == threads
    assert rec["trend_variant"] == variant
    assert rec["trend_trace_sha256"] == sha(folder / "aux_trend_trace.jsonl")
    assert rec["field_sha256"] == h.array_sha256(field)
    assert trace["variant"] == variant and trace["layer_index"] == 0
    assert trace["source_postfill_sha256"] == digest(expected["RAW"])
    assert trace["kernel_input_sha256"] == digest(expected[variant])
    assert field.shape == GRID_SHAPE[1:] and field.dtype == np.uint8
    assert np.array_equal(field != INACTIVE, mask) and np.all(field[mask] < N_FACIES)
    assert np.all(field[known] == hard[known])
    return field


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--root", type=Path, required=True, help="Pilot batch directory")
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--threads", type=int, required=True)
    a = p.parse_args()

    h = load()
    data = h.load_hess_data(options(h, a.archive, science_config(), a.threads))
    mask = data.sim_grid[0]
    left, right, left_hi, right_lo = tercile_masks(mask)

    sys.path.insert(0, str(ROOT / "vendor"))
    from trend_hook_inv1 import _digest

    raw = h.fill_nan_2d(data.trend[0], float(np.nanmean(data.ti_trend)))
    inv = raw.copy()
    inv[mask] = 1 - raw[mask]
    assert np.isfinite(raw[mask]).all() and np.max(np.abs(inv[mask] + raw[mask] - 1)) <= 1e-12
    expected = {"RAW": raw, "INV1": inv}
    hard, _ = h.hard_data_layer_conditions(data, h.Domain(0, 0, 0, *data.sim_grid.shape), 0)
    known = mask & np.isfinite(hard)

    metrics = []
    for i in range(PILOT_SEEDS):
        for variant in VARIANTS:
            folder = a.root / "runs" / f"{variant.lower()}_i{i:03d}_z0_t{a.threads}"
            field = check_run(
                h, folder, i, variant, a.threads, expected, mask, known, hard, _digest
            )
            fl = float(np.mean(field[left] == FAN))
            fr = float(np.mean(field[right] == FAN))
            metrics.append(
                {
                    "index": i,
                    "variant": variant,
                    "fan_fraction_left": fl,
                    "fan_fraction_right": fr,
                    "orientation_index": fl - fr,
                    "global_facies_fractions": (
                        np.bincount(field[mask], minlength=N_FACIES) / mask.sum()
                    ).tolist(),
                }
            )

    rawmean = float(np.mean([r["orientation_index"] for r in metrics if r["variant"] == "RAW"]))
    new = [r["orientation_index"] for r in metrics if r["variant"] == "INV1"]
    invmean = float(np.mean(new))
    positive = sum(x > 0 for x in new)
    go = invmean > 0 and invmean > rawmean and positive >= 2
    result = {
        "decision": "GO" if go else "INCONCLUSIVE",
        "threads": a.threads,
        "gstools": runtime()["gstools"],
        "gstools_core": runtime()["gstools_core"],
        "archive_md5": sha(a.archive, "md5"),
        "metrics": metrics,
        "raw_mean_orientation": rawmean,
        "inv1_mean_orientation": invmean,
        "positive_inv1_seeds": positive,
        "left_x_exclusive_upper": left_hi,
        "right_x_inclusive_lower": right_lo,
    }
    with (a.root / "pilot_metrics.json").open("x") as f:
        json.dump(result, f, indent=2)
    (a.root / "PILOT_REPORT.md").write_text(
        f"# Bottom-layer pilot\n\nDecision: **{result['decision']}**. Six matched runs; "
        f"{a.threads} threads each.\n\nMean left-minus-right fan fraction: RAW {rawmean:.4f}; "
        f"INV1 {invmean:.4f}. Positive INV1 seeds: {positive}/3. Mask, hard conditions, "
        "field hashes and supplied trend digests checked. This descriptive gate is not "
        "predictive validation or confirmation of the authors' preprocessing.\n"
    )
    print(json.dumps(result, indent=2))
    if not go:
        sys.exit("Orientation gate inconclusive; full ensemble must not launch")


if __name__ == "__main__":
    main()
