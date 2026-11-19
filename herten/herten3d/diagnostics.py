"""Geological diagnostics for categorical [x, y, z] facies volumes.

All statistics are computed on full-resolution arrays.

* proportions p_k and per-z-layer proportions p_k(z)
* connectivity with face (6-neighbour) adjacency by default:
  intrinsic Gamma_k = sum_i n_i^2 / n_k^2 and total = sum_i n_i^2 / N^2
  (Renard and Allard 2013, as used in the PANGAEA statistics files),
  largest-component fraction, component count and axis spanning.
"""

import numpy as np
from scipy import ndimage

N_CLASSES = 10


def proportions(a, n_classes=N_CLASSES):
    """Global class proportions."""
    return np.bincount(np.asarray(a).ravel(), minlength=n_classes)[:n_classes] / a.size


def vertical_profile(a, n_classes=N_CLASSES):
    """(nz, n_classes) proportions of each horizontal z-layer."""
    nz = a.shape[2]
    out = np.zeros((nz, n_classes))
    for z in range(nz):
        out[z] = proportions(a[:, :, z], n_classes)
    return out


def connectivity(a, n_classes=N_CLASSES, adjacency=6):
    """Per-class connectivity metrics."""
    structure = ndimage.generate_binary_structure(3, 1 if adjacency == 6 else 3)
    n_total = a.size
    res = {k: {} for k in range(n_classes)}
    for k in range(n_classes):
        ind = a == k
        n_k = int(ind.sum())
        if n_k == 0:
            res[k] = dict(n_cells=0, n_components=0, intrinsic=np.nan, total=0.0,
                          largest_fraction=np.nan, spans=[False, False, False])
            continue
        labels, n_comp = ndimage.label(ind, structure=structure)
        sizes = np.bincount(labels.ravel())[1:].astype(np.float64)
        spans = []
        for axis in range(3):
            first = np.unique(np.take(labels, 0, axis=axis))
            last = np.unique(np.take(labels, -1, axis=axis))
            common = np.intersect1d(first[first > 0], last[last > 0])
            spans.append(bool(common.size))
        sum_sq = float((sizes**2).sum())
        res[k] = dict(
            n_cells=n_k,
            n_components=int(n_comp),
            intrinsic=sum_sq / float(n_k) ** 2,
            total=sum_sq / float(n_total) ** 2,
            largest_fraction=float(sizes.max() / n_k),
            spans=spans,
        )
    return res


def summarize(a, n_classes=N_CLASSES, adjacency=6):
    """All diagnostics of one volume as plain arrays/lists (JSON-friendly)."""
    a = np.asarray(a)
    conn = connectivity(a, n_classes, adjacency)
    return {
        "shape": list(a.shape),
        "proportions": proportions(a, n_classes).tolist(),
        "vertical_profile": vertical_profile(a, n_classes).tolist(),
        "connectivity_adjacency": adjacency,
        "intrinsic_connectivity": [conn[k]["intrinsic"] for k in range(n_classes)],
        "total_connectivity": [conn[k]["total"] for k in range(n_classes)],
        "largest_component_fraction": [conn[k]["largest_fraction"] for k in range(n_classes)],
        "n_components": [conn[k]["n_components"] for k in range(n_classes)],
        "spans_xyz": [conn[k]["spans"] for k in range(n_classes)],
    }


def compare(sim, ref):
    """Scalar discrepancies of a simulation summary against a reference summary.

    * tv_proportions: total-variation distance of global proportions
    * tv_vertical: mean over z-layers of TV distance of layer proportions
      (only when both have the same nz)
    * intrinsic_conn_error: proportion-weighted mean |Gamma_sim - Gamma_ref|
    """
    p_s, p_r = np.array(sim["proportions"]), np.array(ref["proportions"])
    out = {"tv_proportions": float(0.5 * np.abs(p_s - p_r).sum())}
    vs, vr = np.array(sim["vertical_profile"]), np.array(ref["vertical_profile"])
    if vs.shape == vr.shape:
        out["tv_vertical"] = float(0.5 * np.abs(vs - vr).sum(axis=1).mean())
    g_s = np.array(sim["intrinsic_connectivity"], dtype=float)
    g_r = np.array(ref["intrinsic_connectivity"], dtype=float)
    ok = np.isfinite(g_s) & np.isfinite(g_r)
    out["intrinsic_conn_error"] = float(np.sum(np.abs(g_s - g_r)[ok] * p_r[ok]) / np.sum(p_r[ok]))
    return out
