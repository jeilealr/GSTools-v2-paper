"""Reference statistics, validation against the holdout and the large-domain comparison.

Each realization is cut into tiles of the published size (320 x 200 x 140). Every tile
is compared with each of the 20 holdout realizations (sim_021-040) using
``diagnostics.compare``; the medians are tested against the targets in the config
(2x the spread between pairs of holdout realizations).
"""

import csv
import itertools

import numpy as np

from . import diagnostics, paths
from .simulate import load_field, passed_runs
from .util import read_json, utc_now, write_json
from .vtk_io import read_vtk

TERMS = ("tv_proportions", "tv_vertical", "intrinsic_conn_error")
COPY_BLOCK = 6


# ----------------------------------------------------------------------------- helpers
def tiles(field, tile):
    nx, ny, _ = field.shape
    for x0 in range(0, nx - tile[0] + 1, tile[0]):
        for y0 in range(0, ny - tile[1] + 1, tile[1]):
            yield (x0, y0), field[x0 : x0 + tile[0], y0 : y0 + tile[1], :]


def cached_summary(path, array_fn):
    """Diagnostics of an array, cached as JSON."""
    if not path.exists():
        write_json(path, diagnostics.summarize(array_fn()))
    return read_json(path)


def tile_summaries(field, out_dir, tile):
    return [
        cached_summary(out_dir / f"tile_x{x0}_y{y0}_metrics.json", lambda t=t: t)
        for (x0, y0), t in tiles(field, tile)
    ]


def stats(pairs):
    """Median/min/max of each discrepancy term and of their sum Q."""
    out = {}
    for t in (*TERMS, "Q"):
        v = np.array([sum(c[k] for k in TERMS) if t == "Q" else c[t] for c in pairs])
        out[t] = {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())}
    out["n_pairs"] = len(pairs)
    return out


def cross(a, b):
    return stats([diagnostics.compare(x, y) for x in a for y in b])


def within(a):
    return stats([diagnostics.compare(x, y) for x, y in itertools.permutations(a, 2)])


def block_hashes(a, b=COPY_BLOCK):
    """Hash of every b x b x b block and a mask of blocks with more than one facies."""
    a = a.astype(np.uint64)
    nx, ny, nz = (n - b + 1 for n in a.shape)
    rng = np.random.default_rng(0)
    h = np.zeros((nx, ny, nz), np.uint64)
    lo = np.full((nx, ny, nz), 255, np.uint8)
    hi = np.zeros((nx, ny, nz), np.uint8)
    for i, j, k in itertools.product(range(b), repeat=3):
        s = a[i : i + nx, j : j + ny, k : k + nz]
        h += s * np.uint64(rng.integers(1, 2**63))
        lo = np.minimum(lo, s.astype(np.uint8))
        hi = np.maximum(hi, s.astype(np.uint8))
    return h, hi > lo


def copy_rate(field, ti_hashes, n=20000, seed=1):
    """Share of sampled mixed blocks of ``field`` that occur verbatim in the TI."""
    h, mixed = block_hashes(field)
    cand = h[mixed]
    pick = np.random.default_rng(seed).choice(cand.size, size=min(n, cand.size), replace=False)
    return float(np.isin(cand[pick], ti_hashes).mean())


def ti_block_hashes():
    h, mixed = block_hashes(np.load(paths.TI_FILE))
    return np.unique(h[mixed])


def holdout_summaries():
    return [read_json(paths.HOLDOUT_DIR / f"sim_{i:03d}.json") for i in paths.HOLDOUT_IDS]


def published_connectivity():
    """Mean and std of intrinsic connectivity over the 100 published realizations."""
    rows = {}
    for line in (paths.SIM_UNC / "intrinsic-connectivity.txt").read_text().splitlines()[1:]:
        parts = line.split()
        rows[parts[0]] = np.array(parts[1:], dtype=float)
    return {"mean": rows["mean"], "std": rows["std"]}


# ----------------------------------------------------------------------------- prepare
def prepare():
    """Training image (sim_003) and diagnostics of the 20 holdout realizations."""
    paths.PREPARED.mkdir(parents=True, exist_ok=True)
    if not paths.TI_FILE.exists():
        ti, _ = read_vtk(paths.sim_unc_path(paths.TI_ID))
        np.save(paths.TI_FILE, ti.astype(np.int8))
    cached_summary(paths.TI_METRICS, lambda: np.load(paths.TI_FILE))
    for i in paths.HOLDOUT_IDS:
        cached_summary(
            paths.HOLDOUT_DIR / f"sim_{i:03d}.json",
            lambda i=i: read_vtk(paths.sim_unc_path(i))[0].astype(np.int8),
        )
        print(f"holdout sim_{i:03d}", flush=True)


def prepare_big(tile):
    """The authors' large realization sim-big (1000 x 1000 x 140): array and diagnostics."""
    npy = paths.SIM_BIG_DIR / "sim_big.npy"
    if not npy.exists():
        paths.SIM_BIG_DIR.mkdir(parents=True, exist_ok=True)
        np.save(npy, read_vtk(paths.SIM_BIG_VTK)[0].astype(np.int8))
    big = np.load(npy)
    cached_summary(paths.SIM_BIG_DIR / "full_metrics.json", lambda: big)
    tile_summaries(big, paths.SIM_BIG_DIR, tile)


# ----------------------------------------------------------------------------- validate
def validate(cfg, case):
    """Compare all realizations of a case with the holdout; write results/<case>_*."""
    val = cfg["validation"]
    tile = val["tile_shape"][:2]
    targets = val["targets_median_vs_holdout"]
    run_dirs = passed_runs(case)
    if not run_dirs:
        raise SystemExit(f"no finished runs for case '{case}'")
    hold = holdout_summaries()
    ti_summ = read_json(paths.TI_METRICS)
    manifests = [read_json(d / "manifest.json") for d in run_dirs]

    by_run, ti_hashes, copy = [], ti_block_hashes(), {}
    x0, y0 = cfg["cases"][case]["copy_tile_origin"]
    for d in run_dirs:
        field = load_field(d)
        by_run.append(tile_summaries(field, d, tile))
        copy[d.name] = copy_rate(field[x0 : x0 + tile[0], y0 : y0 + tile[1]], ti_hashes)
    all_tiles = [t for run in by_run for t in run]
    between_seeds = [
        diagnostics.compare(a, b)
        for (i, ra), (j, rb) in itertools.permutations(enumerate(by_run), 2)
        for a in ra
        for b in rb
    ]
    vs_hold = cross(all_tiles, hold)
    # Median summed discrepancy Q of each realization's tiles to the holdout; figures show the lowest.
    q_by_run = {d.name: cross(run, hold)["Q"]["median"] for d, run in zip(run_dirs, by_run, strict=True)}
    result = {
        "timestamp_utc": utc_now(),
        "case": case,
        "n_realizations": len(run_dirs),
        "n_tiles": len(all_tiles),
        "tile_shape": val["tile_shape"],
        "tiles_vs_holdout": vs_hold,
        "targets": targets,
        "targets_met": {t: vs_hold[t]["median"] <= targets[t] for t in TERMS},
        "holdout_vs_holdout": within(hold),
        "tiles_vs_ti": cross(all_tiles, [ti_summ]),
        "holdout_vs_ti": cross(hold, [ti_summ]),
        "between_seeds": stats(between_seeds) if between_seeds else None,
        "Q_median_by_realization": q_by_run,
        "best_realization": min(q_by_run, key=q_by_run.get),
        "copy_test": {
            "block_cells": COPY_BLOCK,
            "tile_origin_xy": [x0, y0],
            "runs": copy,
            "holdout": {
                f"sim_{i:03d}": copy_rate(read_vtk(paths.sim_unc_path(i))[0], ti_hashes)
                for i in paths.HOLDOUT_IDS[:3]
            },
        },
        "proportions_mean": {
            "ti": ti_summ["proportions"],
            "ds_tiles": np.mean([s["proportions"] for s in all_tiles], 0).tolist(),
            "holdout": np.mean([s["proportions"] for s in hold], 0).tolist(),
        },
        "intrinsic_connectivity_mean": {
            "ti": ti_summ["intrinsic_connectivity"],
            "ds_tiles": np.nanmean([s["intrinsic_connectivity"] for s in all_tiles], 0).tolist(),
            "holdout": np.nanmean([s["intrinsic_connectivity"] for s in hold], 0).tolist(),
        },
    }
    paths.RESULTS.mkdir(parents=True, exist_ok=True)
    write_json(paths.RESULTS / f"{case}_validation.json", result)
    write_runs_csv(case, manifests)
    write_per_facies_csv(paths.RESULTS / f"{case}_per_facies.csv", cfg["facies"], result)
    print(f"{case}: {len(all_tiles)} tiles vs 20 holdout realizations")
    for t in TERMS:
        print(
            f"  {t:22s} median {vs_hold[t]['median']:.3f}  target {targets[t]:.2f}  "
            f"{'met' if result['targets_met'][t] else 'NOT met'}"
        )
    print("  copy test:", {k: round(v, 4) for k, v in copy.items()})
    return result


def write_runs_csv(case, manifests):
    with open(paths.RESULTS / f"{case}_runs.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run_id", "seed", "shape", "threads", "walltime_h", "peak_rss_gib", "cpu_model"])
        for m in manifests:
            r = m["resources"]
            w.writerow(
                [
                    m["run_id"],
                    m["seed"],
                    "x".join(map(str, m["shape_xyz"])),
                    m["num_threads"],
                    f"{r['walltime_s'] / 3600:.2f}",
                    r["peak_rss_gib"],
                    m["system"]["cpu_model"],
                ]
            )


def write_per_facies_csv(path, facies, result):
    p, g = result["proportions_mean"], result["intrinsic_connectivity_mean"]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["code", "facies", "p_ti", "p_ds", "p_holdout", "gamma_ti", "gamma_ds", "gamma_holdout"])
        for k, name in enumerate(facies):
            w.writerow(
                [k, name, *(f"{p[s][k]:.5f}" for s in p), *(f"{g[s][k]:.5f}" for s in g)]
            )


# ----------------------------------------------------------------------------- big domain
def compare_big(cfg):
    """Large domain: the 'big' realizations against the authors' sim-big and the holdout."""
    tile = cfg["validation"]["tile_shape"][:2]
    run_dirs = passed_runs("big")
    hold = holdout_summaries()
    big = np.load(paths.SIM_BIG_DIR / "sim_big.npy")
    big_full = read_json(paths.SIM_BIG_DIR / "full_metrics.json")
    big_tiles = tile_summaries(big, paths.SIM_BIG_DIR, tile)
    ti_summ = read_json(paths.TI_METRICS)
    ds_full, ds_tiles = [], []
    for d in run_dirs:
        field = load_field(d)
        ds_full.append(cached_summary(d / "full_metrics.json", lambda f=field: f))
        ds_tiles += tile_summaries(field, d, tile)
    x0, y0 = cfg["cases"]["big"]["copy_tile_origin"]
    result = {
        "timestamp_utc": utc_now(),
        "n_realizations": len(run_dirs),
        "ds_tiles_vs_holdout": cross(ds_tiles, hold),
        "simbig_tiles_vs_holdout": cross(big_tiles, hold),
        "holdout_vs_holdout": within(hold),
        "ds_tiles_vs_simbig_tiles": cross(ds_tiles, big_tiles),
        "ds_full_vs_simbig_full": cross(ds_full, [big_full]),
        "ds_full_vs_ti": cross(ds_full, [ti_summ]),
        "simbig_full_vs_ti": cross([big_full], [ti_summ]),
        "copy_test_simbig": copy_rate(
            big[x0 : x0 + tile[0], y0 : y0 + tile[1]], ti_block_hashes()
        ),
        "intrinsic_connectivity_full_domain": {
            "simbig": big_full["intrinsic_connectivity"],
            "ds_mean": np.nanmean([s["intrinsic_connectivity"] for s in ds_full], 0).tolist(),
        },
        "proportions_full_domain": {
            "simbig": big_full["proportions"],
            "ds_mean": np.mean([s["proportions"] for s in ds_full], 0).tolist(),
        },
    }
    write_json(paths.RESULTS / "big_vs_simbig.json", result)
    for k in ("ds_tiles_vs_holdout", "simbig_tiles_vs_holdout", "ds_full_vs_simbig_full"):
        print(f"{k:26s} Q median {result[k]['Q']['median']:.3f}")
    return result
