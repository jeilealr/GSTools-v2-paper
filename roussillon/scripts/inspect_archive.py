"""Measure the published Roussillon archive against the specifications stated in the article.

Read-only: opens the ZIP in place (no extraction) and writes a JSON with the values quoted
in the manuscript: grid shapes and active cells, training-image size, the simulation-grid
trend (construction, range on active cells, west-east orientation), the conditioning files
and the released realizations. Needs about 8 GB RAM; run it on a compute node, e.g.
  sbatch --mem-per-cpu=16G --wrap "python scripts/inspect_archive.py \
      input_data/roussillon_mps_2020_dallalba.zip results/archive_measurements.json"

Grid geometry (origin, 100 m cells, crop of the 512 x 409 auxiliary grids) follows the frozen
helper in vendor/. Columns are ordered west to east: the 52 boreholes fall into active cells
only with this orientation.
"""

import csv
import io
import json
import pickle
import sys
import zipfile

import numpy as np

PREFIX = "roussillon_mps_2020_valentin_dallalba/data/"
ORIGIN_X, ORIGIN_Y, DXY, Z_ORIGIN, DZ = 664328.1865, 6153000.2413, 100.0, -201.0, 2.0
AUX_Y_OFFSET, AUX_X_OFFSET = 6, 1
FAN = 4


def main(archive, output):
    zf = zipfile.ZipFile(archive)

    def pk(rel):
        with zf.open(PREFIX + rel) as f:
            return np.asarray(pickle.load(f))

    def rows(rel):
        return list(csv.DictReader(io.TextIOWrapper(zf.open(PREFIX + rel))))

    out = {"archive": "doi:10.5281/zenodo.4110278"}

    # Grids: original and flattened (transformed) Pliocene grid.
    for name in ("simulation_grid", "simulation_grid_transfo"):
        g = pk(f"simulation_grid/pickle/{name}.pickle").astype(bool)
        out[name] = {
            "shape_zyx": list(g.shape),
            "active_cells": int(g.sum()),
            "layers_with_active_cells": int(g.reshape(g.shape[0], -1).any(1).sum()),
        }
    sg = pk("simulation_grid/pickle/simulation_grid_transfo.pickle").astype(bool)

    # Training image (GSLIB: header "nx ny nz ...", number of variables, names, values).
    lines = zf.read(PREFIX + "tis/ti_roussillon.gslib").decode().splitlines()
    nx, ny, nz = map(int, lines[0].split()[:3])
    nvar = int(lines[1])
    vals = np.array([ln.split() for ln in lines[2 + nvar :] if ln.strip()], float)
    fac = vals[:, 0].reshape(nz, ny, nx)[0]
    trend_ti = vals[:, 1].reshape(nz, ny, nx)[0]
    out["training_image"] = {
        "nx_ny_nz": [nx, ny, nz],
        "variables": lines[2 : 2 + nvar],
        "facies_codes": np.unique(fac).astype(int).tolist(),
        "trend_range": [float(trend_ti.min()), float(trend_ti.max())],
        "mean_trend_at_fan_cells": float(trend_ti[fac == FAN].mean()),
    }

    # Simulation-grid trend, cropped to the simulation grid as in the helper.
    raw = pk("auxiliary_variables/pickle/trend_map.pickle").astype(float)
    t = raw[:, AUX_Y_OFFSET : AUX_Y_OFFSET + sg.shape[1], AUX_X_OFFSET : AUX_X_OFFSET + sg.shape[2]]
    act = t[sg]
    act = act[np.isfinite(act)]

    def max_diff(a, b):
        both = np.isfinite(t[a]) & np.isfinite(t[b])
        return float(np.abs(t[a][both] - t[b][both]).max())

    n = t.shape[0]
    within = max(
        max_diff(a, b)
        for g0 in range(0, n, 10)
        for a in range(g0, min(g0 + 10, n))
        for b in range(g0, min(g0 + 10, n))
    )
    boundaries = [max_diff(k, k + 1) for k in range(9, n - 1, 10)]
    cols = np.broadcast_to(np.arange(sg.shape[2]), sg.shape)
    lo, hi = np.quantile(cols[sg], [1 / 3, 2 / 3])
    west, east = sg & (cols < lo), sg & (cols >= hi)
    out["trend"] = {
        "raw_shape_zyx": list(raw.shape),
        "construction": f"{len(range(0, n, 10))} maps, each repeated over 10 layers",
        "max_abs_difference_within_10_layer_groups": within,
        "min_abs_difference_at_group_boundaries": min(boundaries),
        "active_range": [float(act.min()), float(act.max())],
        "active_fraction_outside_0_1": float(((act < 0) | (act > 1)).mean()),
        "active_mean_western_third": float(np.nanmean(t[west])),
        "active_mean_eastern_third": float(np.nanmean(t[east])),
    }

    # Rotation maps: two bounds per layer.
    rot = pk("auxiliary_variables/pickle/rotation_map.pickle").astype(float)
    diff = rot[1] - rot[0]
    diff = diff[np.isfinite(diff)]
    out["rotation"] = {
        "shape": list(rot.shape),
        "difference_range_deg": [float(diff.min()), float(diff.max())],
    }
    del rot

    # Conditioning data.
    files = (
        "hd_diag_RGF93.csv",
        "hd_diag_RGF93_transfo.csv",
        "hd_geol_RGF93.csv",
        "hd_geol_transfo_RGF93.csv",
        "hd_merge.csv",
    )
    hd = {f: rows("hard_data/" + f) for f in files}
    merge = hd["hd_merge.csv"]
    out["hard_data"] = {
        "rows": {f: len(r) for f, r in hd.items()},
        "merge_is_diag_transfo_plus_geol_transfo": len(merge)
        == len(hd["hd_diag_RGF93_transfo.csv"]) + len(hd["hd_geol_transfo_RGF93.csv"]),
        "merge_unique_xyz": len({(r["X"], r["Y"], r["Z"]) for r in merge}),
        "boreholes": len({(r["X"], r["Y"]) for r in hd["hd_diag_RGF93.csv"]}),
        "geological_map_facies": sorted({r["facies"] for r in hd["hd_geol_transfo_RGF93.csv"]}),
    }
    x = np.array([float(r["X"]) for r in merge])
    y = np.array([float(r["Y"]) for r in merge])
    z = np.array([float(r["Z"]) for r in merge])
    for flip in (False, True):
        ix = np.rint((x - ORIGIN_X) / DXY).astype(int) - AUX_X_OFFSET
        iy = np.rint((y - ORIGIN_Y) / DXY).astype(int) - AUX_Y_OFFSET
        iz = np.rint((z - Z_ORIGIN) / DZ).astype(int)
        if flip:
            ix = sg.shape[2] - 1 - ix
        ok = (iz >= 0) & (iz < sg.shape[0]) & (iy >= 0) & (iy < sg.shape[1])
        ok &= (ix >= 0) & (ix < sg.shape[2])
        ok[ok] &= sg[iz[ok], iy[ok], ix[ok]]
        key = "rows_in_active_cells_" + ("x_reversed" if flip else "west_to_east")
        out["hard_data"][key] = int(ok.sum())

    # Released realizations.
    for name in ("with_vs", "without_vs"):
        w = pk(f"simulation_outputs/pickle/output_simulation_{name}.pickle")
        r = w[0]
        out[f"output_simulation_{name}"] = {
            "shape": list(w.shape),
            "fan_fraction_western_third": float(np.mean(r[west] == FAN)),
            "fan_fraction_eastern_third": float(np.mean(r[east] == FAN)),
            "bottom_layer_fan_fraction": float(np.mean(r[0][sg[0]] == FAN)),
        }
    with open(output, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:3])
