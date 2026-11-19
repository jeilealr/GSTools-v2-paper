"""Run one Direct Sampling simulation of the Roussillon aquifer.

Dry run (prints the resolved settings) unless ``--execute`` is given.
Normally started by ``slurm/workflow_task.sh``; not intended for login nodes.

Two modes:

* ``volume``: full 110-layer conditioned model, INV1 trend only.
* ``layer``: one isolated layer (the pilot), RAW or INV1 trend, no vertical
  sampling (an isolated layer has no previous layer to sample from).

Outputs in ``--output`` (must not exist yet): ``field.npy`` (uint8, facies 0-5,
inactive 255), ``config.json``, ``aux_trend_trace.jsonl`` (one line per
simulated layer from the trend hook) and ``record.json`` (QA and timing).
"""

import argparse
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np

from common import (
    INACTIVE,
    N_FACIES,
    N_LAYERS,
    N_SEEDS,
    ROOT,
    STRATEGIES,
    load,
    options,
    runtime,
    science_config,
    seed_for,
    sha,
)

TIMING_SCOPE = "wrapper loading, setup, simulation and field save; excludes initial imports"


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--archive", type=Path, required=True, help="Published Zenodo ZIP")
    p.add_argument("--output", type=Path, required=True, help="New run directory")
    p.add_argument("--index", type=int, required=True, help="Seed index 0..49")
    p.add_argument("--strategy", choices=STRATEGIES, required=True)
    p.add_argument("--threads", type=int, default=28, help="Rust DS threads")
    p.add_argument("--mode", choices=["volume", "layer"], default="volume")
    p.add_argument("--layer", type=int, default=0, help="Layer for --mode layer")
    p.add_argument("--trend-variant", choices=["RAW", "INV1"], default="INV1")
    p.add_argument("--execute", action="store_true", help="Actually simulate")
    a = p.parse_args()
    if not 0 <= a.index < N_SEEDS or a.threads < 1:
        p.error("index must be 0..49 and threads positive")
    if a.trend_variant == "RAW" and a.mode != "layer":
        p.error("RAW control is restricted to the layer pilot")
    if a.mode == "layer" and a.strategy != "without_vertical_sampling":
        p.error("Isolated layers do not inherit vertical samples")
    if not 0 <= a.layer < N_LAYERS:
        p.error("layer must be 0..109")
    return a


def simulate(h, data, ti, domain, opts, cfg, a, record):
    """Run the requested mode; return (field, active mask, hard mismatches)."""
    if a.mode == "volume":
        field, diag = h.simulate_volume(
            data,
            ti,
            domain,
            opts,
            cfg["seed"],
            a.strategy == "with_vertical_sampling",
            h.transition_matrix_from_hard_data(data),
        )
        record["layer_seconds"] = diag["layer_seconds"]
        record["volume_diagnostics"] = diag
        return field, data.sim_grid, sum(diag["hard_condition_mismatches_per_layer"])

    # Isolated layer: same per-layer preparation as the helper's simulate_volume.
    active = data.sim_grid[a.layer]
    hard, _ = h.hard_data_layer_conditions(data, domain, a.layer)
    trend = h.fill_nan_2d(data.trend[a.layer], float(np.nanmean(data.ti_trend)))
    rotation = h.choose_rotation_layer(data, a.layer, domain, opts.rotation_map)
    field = h.simulate_layer(ti, opts, trend, rotation, hard, cfg["seed"], active_mask=active)
    known = active & np.isfinite(hard)
    return field, active, int(np.count_nonzero(field[known] != hard[known]))


def main():
    a = parse_args()
    cfg = science_config()
    cfg["seed"] = seed_for(a.index)
    cfg["trend_variant"] = a.trend_variant
    assert cfg["active_mask"] and cfg["clip_trend"] is None
    h = load()
    software = runtime()
    opts = options(h, a.archive, cfg, a.threads)
    if not a.execute:
        dry = {"status": "DRY_RUN_NO_SIMULATION", "config": cfg, "runtime": software}
        dry.update(mode=a.mode, output=str(a.output))
        print(json.dumps(dry, indent=2))
        return
    a.output.mkdir(parents=True, exist_ok=False)  # never reuse a previous result
    started = time.perf_counter()
    record = {
        "success": False,
        "seed": cfg["seed"],
        "index": a.index,
        "strategy": a.strategy,
        "requested_threads": a.threads,
        "mode": a.mode,
        "runtime": software,
        "hostname": platform.node(),
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "command": sys.argv,
        "input_archive_md5": sha(a.archive, "md5"),
        "config": cfg,
        "trend_variant": a.trend_variant,
        "timing_scope": TIMING_SCOPE,
    }
    (a.output / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    try:
        data = h.load_hess_data(opts)
        ti = h.build_training_image(data, opts)
        domain = h.Domain(0, 0, 0, *data.sim_grid.shape)
        sys.path.insert(0, str(ROOT / "vendor"))
        from trend_hook_inv1 import install

        state = install(
            h,
            variant=a.trend_variant,
            trace_path=a.output / "aux_trend_trace.jsonl",
            layer_start=0 if a.mode == "volume" else a.layer,
        )
        begin = time.perf_counter()
        field, active, mismatches = simulate(h, data, ti, domain, opts, cfg, a, record)
        record["elapsed_seconds_simulation"] = time.perf_counter() - begin

        assert np.array_equal(field != INACTIVE, active), "mask mismatch"
        assert np.all(field[active] < N_FACIES), "facies code out of range"
        assert mismatches == 0, f"{mismatches} hard-data mismatches"
        expected_calls = N_LAYERS if a.mode == "volume" else 1
        assert state.calls == expected_calls, f"trend hook ran {state.calls} times"

        np.save(a.output / "field.npy", field, allow_pickle=False)
        record.update(
            success=True,
            hard_mismatches=mismatches,
            field_sha256=h.array_sha256(field),
            trend_hook_calls=state.calls,
            trend_trace_sha256=sha(a.output / "aux_trend_trace.jsonl"),
            active_cells=int(active.sum()),
        )
    except Exception as exc:
        record["error"] = repr(exc)
        raise
    finally:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        record["elapsed_seconds_end_to_end"] = time.perf_counter() - started
        record["max_rss_platform_units"] = usage.ru_maxrss  # KiB on Linux
        record["user_cpu_seconds"] = usage.ru_utime
        record["system_cpu_seconds"] = usage.ru_stime
        (a.output / "record.json").write_text(json.dumps(record, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
