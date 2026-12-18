r"""
Land2Sent tiles
---------------

Read one scene of the Land2Sent data: the target and the training image,
each as Sentinel-2 at 10 m and Landsat at 30 m, four bands in the order
blue, green, red, NIR. The files are not part of this folder.
"""

import json
import os

import numpy as np
import rasterio

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "land2sent")

###############################################################################
# Scene list shipped with the code: file names of the target and training tile.


def scenes():
    """Dict of scene id -> scene entry (name, pre, target, ti, window)."""
    with open(os.path.join(HERE, "lists", "tiles.json")) as f:
        return {s["id"]: s for s in json.load(f)}


def path(data_dir, split, sensor, pre, cell):
    """Path of one tile file: `split` is 'test' (target) or 'train_sel' (TI)."""
    return os.path.join(
        data_dir, split, f"{sensor}_float32", f"{pre}_{cell}.tif"
    )


def read(file):
    """Float64 array (4, H, W) and the bounds of a GeoTIFF."""
    with rasterio.open(file) as src:
        return src.read().astype(np.float64), src.bounds


###############################################################################
# Scene loader with the shape, finiteness, bounds and Landsat fill checks.


def load(k, data_dir=DATA_DIR):
    """Scene `k` as (tg_s2 (4, 480, 480), tg_ls (4, 160, 160), ti_s2, ti_ls) float64."""
    s = scenes()[k]
    out = {}
    for key, split, cell in (
        ("tg", "test", s["target"]),
        ("ti", "train_sel", s["ti"]),
    ):
        s2, b2 = read(path(data_dir, split, "Sentinel", s["pre"], cell))
        ls, bl = read(path(data_dir, split, "Landsat", s["pre"], cell))
        assert s2.shape == (4, 480, 480) and ls.shape == (4, 160, 160), (
            key,
            s2.shape,
            ls.shape,
        )
        assert np.isfinite(s2).all() and np.isfinite(ls).all(), key
        assert tuple(b2) == tuple(bl), (key, b2, bl)
        assert int((ls <= -0.2 + 1e-6).sum()) == 0, key  # Landsat fill value
        out[key] = (s2, ls)
    return out["tg"] + out["ti"]
