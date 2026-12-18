r"""
Figure style
------------

Matplotlib settings, colours and names used by the figures:
17 cm wide figures, DejaVu Sans, PDF output with embedded fonts.
"""

import matplotlib.pyplot as plt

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
# Colours.

COL = {
    "members": "#2a78d6",
    "gap_regression": "#eb6834",
    "gap": "#f1f0ec",
    "ensemble_mean": "#8a8984",
}

###############################################################################
# Saving.


def save(fig, path_without_ext):
    """Save a figure as PDF and as 300 dpi PNG."""
    for ext in ("pdf", "png"):
        fig.savefig(
            f"{path_without_ext}.{ext}",
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.02,
        )
