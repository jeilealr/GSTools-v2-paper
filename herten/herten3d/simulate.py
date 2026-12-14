"""One unconditional 3D realization with GSTools Direct Sampling (DSBC, Rust backend).

The training image (TI) is the published realization sim_003. A second, continuous
TI variable holds the normalized elevation z / (nz - 1). On the simulation grid the
elevation is supplied everywhere with ``set_condition`` while the facies stay unknown,
so the simulation is unconditional for the facies.
"""

import os
from pathlib import Path

import numpy as np

from . import paths
from .util import ResourceTimer, read_json, software_versions, system_info, utc_now, write_json


def elevation_field(nz, shape_xy):
    """Normalized elevation in [0, 1], broadcast to (nx, ny, nz)."""
    z = np.arange(nz, dtype=float) / (nz - 1)
    return np.broadcast_to(z, (*shape_xy, nz)).copy()


def build_ds(ti, cfg):
    """DirectSampling generator with the facies and the elevation variable."""
    import gstools as gs

    alg, elev = cfg["algorithm"], cfg["elevation_auxiliary"]
    training_image = gs.mps.TrainingImage(
        [
            gs.mps.Variable(
                "facies",
                ti.astype(float),
                categorical=True,
                weight=float(elev["facies_weight"]),
                n_neighbors=int(alg["n_neighbors"]),
                max_radius=alg["max_radius_cells"],
                penalty_matrix=alg["penalty_matrix"],
                distance_power=float(alg["distance_power"]),
            ),
            gs.mps.Variable(
                "elevation",
                elevation_field(ti.shape[2], ti.shape[:2]),
                categorical=False,
                weight=float(elev["weight"]),
                distance="l1",
                n_neighbors=int(elev["n_neighbors"]),
                max_radius=float(elev["max_radius_cells"]),
            ),
        ]
    )
    model = gs.mps.MPSModel(
        training_image,
        scan_fraction=float(alg["scan_fraction"]),
        threshold=alg["threshold"],
        boundary=alg["boundary"],
        scan_path=alg["scan_path"],
        post_processing=alg["post_processing"],
    )
    return gs.mps.DirectSampling(model)


def simulate(ti, cfg, shape, seed, num_threads):
    """Return the simulated facies field, int8 [x, y, z]."""
    ds = build_ds(ti, cfg)
    if shape[2] != ti.shape[2]:
        raise ValueError("the elevation variable requires the same nz as the TI")
    axes = [cfg["spacing_m"] * np.arange(n, dtype=float) for n in shape]
    grid = np.meshgrid(*axes, indexing="ij")
    n = int(np.prod(shape))
    elevation = elevation_field(shape[2], shape[:2])
    ds.set_condition(
        [g.ravel() for g in grid], {"facies": np.full(n, np.nan), "elevation": elevation.ravel()}
    )
    del grid
    # Multivariate calls return the fields in training-image order.
    facies, simulated_elevation = ds(
        axes,
        seed=int(seed),
        path=cfg["algorithm"]["path"],
        num_threads=int(num_threads),
        post_process=False,
        store=False,
    )
    if not np.allclose(simulated_elevation, elevation):
        raise RuntimeError("the elevation variable was not reproduced exactly")
    return check_field(facies, shape, np.unique(ti))


def check_field(field, shape, allowed):
    """Check shape, completeness and facies codes; return int8."""
    field = np.asarray(field)
    if field.shape != tuple(shape):
        raise ValueError(f"field shape {field.shape} != {tuple(shape)}")
    if not np.isfinite(field).all():
        raise ValueError("unsimulated nodes left")
    out = np.rint(field).astype(np.int8)
    if not np.isin(out, allowed).all():
        raise ValueError("facies code not present in the TI")
    return out


def run(cfg, case, seed, num_threads):
    """Simulate one realization into ``output/runs/<case>/<case>-s<seed>/``."""
    shape = tuple(cfg["cases"][case]["shape"])
    run_dir = paths.RUNS / case / f"{case}-s{seed}"
    if (run_dir / "field.npy").exists():
        raise FileExistsError(f"{run_dir} already holds a result")
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_id": run_dir.name,
        "case": case,
        "shape_xyz": list(shape),
        "cells": int(np.prod(shape)),
        "seed": int(seed),
        "num_threads": int(num_threads),
        "start_utc": utc_now(),
        "software": software_versions(),
        "system": system_info(),
        "status": "running",
    }
    write_json(run_dir / "manifest.json", manifest)
    try:
        ti = np.load(paths.TI_FILE, allow_pickle=False)
        with ResourceTimer() as timer:
            field = simulate(ti, cfg, shape, seed, num_threads)
        tmp = run_dir / "field.npy.tmp"
        with open(tmp, "wb") as fh:
            np.save(fh, field)
        os.replace(tmp, run_dir / "field.npy")
        manifest.update(resources=timer.as_dict(), status="passed")
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest["end_utc"] = utc_now()
        write_json(run_dir / "manifest.json", manifest)
    return manifest


def passed_runs(case):
    """Run folders of a case whose simulation finished."""
    root = paths.RUNS / case
    if not root.is_dir():
        return []
    return [
        d
        for d in sorted(root.iterdir())
        if (d / "field.npy").is_file() and read_json(d / "manifest.json")["status"] == "passed"
    ]


def load_field(run_dir):
    return np.load(Path(run_dir) / "field.npy", allow_pickle=False)
