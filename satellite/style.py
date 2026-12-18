r"""
Figure style
------------

Matplotlib settings, colours and names used by the figures:
17 cm wide figures, DejaVu Sans, PDF output with embedded fonts.
"""

import matplotlib.pyplot as plt
import numpy as np

###############################################################################
# Full page width and the rcParams of all figures.

W = 17 / 2.54  # full page width in inches
RC = {
    "font.family": "DejaVu Sans",
    "font.size": 7,
    "axes.titlesize": 7,
    "axes.labelsize": 7,
    "legend.fontsize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.4,
    "xtick.major.size": 2,
    "ytick.major.size": 2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.edgecolor": "#cccccc",
    "legend.fancybox": False,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
}


def use():
    """Apply the paper rcParams to matplotlib."""
    plt.rcParams.update(RC)


###############################################################################
# Colours, names and scenes.

NAME = {
    "landsat": "Landsat",
    "regression": "Regression",
    "ds": "Regression + DS",
    "mean3": "Regression + DS, mean of 3",
    "rdn": "RDN",
    "truth": "Sentinel-2",
}

COL = {
    "regression": "#404040",
    "ds": "#0072B2",
    "mean3": "#56B4E9",
    "rdn": "#009E73",
    "truth": "#cccccc",
}

SCENES = {
    1: "Mexico, dry valley",
    2: "Mexico, town",
    3: "Mexico, irrigated fields",
    4: "France, fields",
    5: "Turkey, town",
}

###############################################################################
# Helpers for image panels and saving.


def stretch(ref, order=("red", "green", "blue")):
    """Return a true-colour function, 1-99 % stretch of the reference bands."""
    lo = {b: np.percentile(ref[b], 1) for b in order}
    hi = {b: np.percentile(ref[b], 99) for b in order}
    return lambda f: np.clip(
        np.dstack([(f[b] - lo[b]) / (hi[b] - lo[b]) for b in order]), 0, 1
    )


def show(ax, img, km=0.01, **kwargs):
    """Show an image framed, with axes in km (10 m pixels by default)."""
    h, w = img.shape[:2]
    ax.imshow(
        img,
        extent=(0, w * km, h * km, 0),
        interpolation="nearest",
        **kwargs,
    )
    step = 0.5 if max(h, w) * km <= 2 else 2
    ax.xaxis.set_major_locator(plt.MultipleLocator(step))
    ax.yaxis.set_major_locator(plt.MultipleLocator(step))
    ax.tick_params(pad=1)
    return ax.images[-1]


def outer(axes, x=True, y=True):
    """Keep tick labels and axis labels on the bottom row and left column."""
    for ax in axes.flat:
        spec = ax.get_subplotspec()
        if not spec.is_last_row():
            ax.set_xticklabels([])
        elif x:
            ax.set_xlabel("x (km)")
        if not spec.is_first_col():
            ax.set_yticklabels([])
        elif y:
            ax.set_ylabel("y (km)")


def save(fig, path_without_ext):
    """Save a figure as PDF and as 300 dpi PNG."""
    for ext in ("pdf", "png"):
        fig.savefig(
            f"{path_without_ext}.{ext}",
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.02,
        )
