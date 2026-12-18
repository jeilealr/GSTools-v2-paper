r"""
Downscaling method
------------------

Landsat 30 m to Sentinel-2 10 m for one window. A log-linear regression on
the coarse bands gives a smooth trend; Direct Sampling simulates the fine-
scale residual of the training image, conditioned on the local contrast and
brightness of the trend. Arrays use the band order blue, green, red, NIR.
"""

import numpy as np
from scipy.ndimage import uniform_filter, zoom

import gstools as gs

ORDER = ("blue", "green", "red", "nir")  # band order of the files
BANDS = ("red", "green", "blue", "nir")  # order of the simulated variables
FILE = {b: i for i, b in enumerate(ORDER)}

###############################################################################
# Helpers: floor, block means and resampling.


def lg(a):
    """Natural log with the reflectance floor 1e-4."""
    return np.log(np.maximum(a, 1e-4))


def block(a):
    """3 x 3 block mean over the last two axes (10 m to 30 m)."""
    return a.reshape(
        *a.shape[:-2], a.shape[-2] // 3, 3, a.shape[-1] // 3, 3
    ).mean((-3, -1))


def up3(a):
    """Bicubic zoom by 3 of each band of a (4, H, W) array."""
    return np.stack(
        [zoom(x, 3, order=3, mode="nearest", grid_mode=True) for x in a]
    )


def nn3(a):
    """Nearest-neighbour zoom by 3 of each band of a (4, H, W) array."""
    return np.stack([np.kron(x, np.ones((3, 3))) for x in a])


###############################################################################
# Windows of the 480 x 480 target tile: 4 x 4 windows of 120 x 120 pixels.


def window(j):
    """Slices (Landsat 40 x 40, Sentinel-2 120 x 120) of window `j` (0 to 15)."""
    r, c = divmod(j, 4)
    ls = (slice(40 * r, 40 * r + 40), slice(40 * c, 40 * c + 40))
    fine = (slice(120 * r, 120 * r + 120), slice(120 * c, 120 * c + 120))
    return ls, fine


###############################################################################
# Step 1: log-linear trend at 30 m, fitted on the training image.


def design(ls):
    """Matrix of log Landsat bands (red, green, blue, NIR) and an intercept, one row per pixel."""
    cols = [lg(ls[FILE[b]]).ravel() for b in BANDS]
    return np.column_stack(cols + [np.ones(cols[0].size)])


def trend(ti_s2, ti_ls, tg_ls):
    """Log trend at 30 m of the training image (4, 160, 160) and of the target (4, 40, 40)."""
    X_ti, X_tg = design(ti_ls), design(tg_ls)
    c_ti, c_tg = np.empty(ti_ls.shape), np.empty(tg_ls.shape)
    y = lg(block(ti_s2))
    for b in BANDS:
        i = FILE[b]
        w = np.linalg.lstsq(X_ti, y[i].ravel(), rcond=None)[0]
        c_ti[i] = (X_ti @ w).reshape(ti_ls.shape[1:])
        c_tg[i] = (X_tg @ w).reshape(tg_ls.shape[1:])
    return c_ti, c_tg


###############################################################################
# Given variables: local contrast and brightness of the trend.


def contrast(c):
    """Local contrast of a 30 m log trend (4, H, W), nearest-upsampled to 10 m."""
    return nn3(np.stack([x - uniform_filter(x, 3, mode="nearest") for x in c]))


def anchor(t, c_ti):
    """Mean over bands of the 10 m log trend `t`, standardised with the 30 m training image trend."""
    return np.mean(
        [
            (t[FILE[b]] - c_ti[FILE[b]].mean()) / c_ti[FILE[b]].std()
            for b in BANDS
        ],
        0,
    )


###############################################################################
# Step 2 and 3: Direct Sampling of the residual, then trend times exp(residual).


def downscale(ti_s2, ti_ls, tg_ls, seed, num_threads=None):
    """Reflectance (4, 120, 120) of one window; `tg_ls` is its Landsat block (4, 40, 40)."""
    c_ti, c_tg = trend(ti_s2, ti_ls, tg_ls)
    t_ti, t_tg = up3(c_ti), up3(c_tg)
    resid = lg(ti_s2) - t_ti
    kw = dict(
        categorical=False, n_neighbors=10, max_radius=75.0, distance="l1"
    )
    V = [gs.mps.Variable("r_" + b, resid[FILE[b]], **kw) for b in BANDS]
    k_ti, k_tg = contrast(c_ti), contrast(c_tg)
    V += [gs.mps.Variable("k_" + b, k_ti[FILE[b]], **kw) for b in BANDS]
    V += [gs.mps.Variable("anchor", anchor(t_ti, c_ti), **kw)]
    model = gs.mps.MPSModel(
        gs.mps.TrainingImage(V),
        scan_fraction=1.0,
        threshold=0.005,
        post_processing=0,
    )
    grid = [np.arange(120, dtype=float)] * 2
    xx, yy = np.meshgrid(*grid, indexing="ij")
    cond = {"r_" + b: np.full(xx.size, np.nan) for b in BANDS}
    cond |= {"k_" + b: k_tg[FILE[b]].ravel() for b in BANDS}
    cond["anchor"] = anchor(t_tg, c_ti).ravel()
    ds = gs.mps.DirectSampling(model)
    ds.set_condition([xx.ravel(), yy.ravel()], cond)
    r = ds(grid, seed=seed, path="random", num_threads=num_threads)
    res = np.stack([np.asarray(r["r_" + b]) for b in ORDER])
    return np.exp(t_tg) * np.exp(res)


###############################################################################
# Regression baseline: linear on the whole tile, bicubic x3.


def regression(ti_s2, ti_ls, tg_ls):
    """Linear regression of the 3 x 3 block means on the Landsat bands, bicubic x3: (4, 480, 480)."""

    def X(ls):
        return np.column_stack(
            [ls[i].ravel() for i in range(4)] + [np.ones(ls[0].size)]
        )

    Y = block(ti_s2)
    Xti, Xtg = X(ti_ls), X(tg_ls)
    c = np.stack(
        [
            (Xtg @ np.linalg.lstsq(Xti, Y[i].ravel(), rcond=None)[0]).reshape(
                tg_ls.shape[1:]
            )
            for i in range(4)
        ]
    )
    return up3(c)
