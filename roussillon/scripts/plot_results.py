"""Draw the manuscript figures from the compact arrays written by analyze.py.

No simulation is run. Each figure is saved as PNG (300 dpi) and PDF in
``--output`` (must not exist yet):

* ``realization_layers``: representative member, layers 0/20/40/60.
* ``facies_probabilities``: per-facies probability, with vertical sampling.
* ``entropy_<strategy>``: normalized Shannon entropy (log base 6), per strategy.
* ``facies_proportions``: training image vs hard data vs both ensembles.
* ``paired_vertical_sections``: representative member, x=203 and y=252.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from common import ROOT  # noqa: E402

COLOURS = ["#6f8891", "#d3bc7c", "#d38255", "#1e847e", "#28587e", "#85bdb4"]
NAMES = [
    "Floodplain",
    "Braided river",
    "Meandering river",
    "Crevasse splay",
    "Alluvial fan",
    "Levee",
]
BAR_COLOURS = ["#aedae9", "#d2b48d", "#0c8281", "#a6292a"]


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--results", type=Path, required=True, help="analyze.py output folder")
    p.add_argument("--output", type=Path, required=True, help="New figure folder")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)

    meta = json.loads((a.results / "plot_metadata.json").read_text())
    db = np.load(a.results / "plot_arrays.npz", allow_pickle=False)
    cm = ListedColormap(COLOURS)
    cm.set_bad("white")
    norm = BoundaryNorm(np.arange(-0.5, 6.5), 6)
    palette = np.loadtxt(ROOT / "config/continuous_palette.csv", delimiter=",", skiprows=1)
    continuous = ListedColormap(palette)
    continuous.set_bad("white")
    active = db["active"]
    layers = db["layers"]
    legend = [Patch(facecolor=c, label=n) for c, n in zip(COLOURS, NAMES, strict=False)]

    def save(fig, name):
        for ext in ["png", "pdf"]:
            fig.savefig(a.output / f"{name}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # Representative realization, four layers.
    fig, axs = plt.subplots(1, 4, figsize=(13, 5.5))
    fig.subplots_adjust(top=0.82, wspace=0.25)
    for j, ax in enumerate(axs):
        ax.imshow(
            np.ma.array(db["representative_layers"][j], mask=~active[j]),
            origin="lower",
            cmap=cm,
            norm=norm,
            interpolation="nearest",
        )
        ax.set(title=f"Layer {layers[j]}", xlabel="x index", ylabel="y index")
    fig.legend(handles=legend, loc="upper center", ncol=3)
    save(fig, "realization_layers")

    for k, s in enumerate(meta["strategies"]):
        probability = db["counts"][k] / meta["n"]
        assert np.allclose(probability.sum(axis=0)[active], 1)
        entropy = -np.sum(
            np.where(probability > 0, probability * np.log(np.maximum(probability, 1e-30)), 0),
            axis=0,
        ) / np.log(6)

        fig, axs = plt.subplots(2, 2, figsize=(8, 9), layout="constrained")
        for j, ax in enumerate(axs.flat):
            m = ax.imshow(
                np.ma.array(entropy[j], mask=~active[j]),
                origin="lower",
                cmap=continuous,
                vmin=0,
                vmax=1,
                interpolation="nearest",
            )
            ax.set(title=f"Layer {layers[j]}", xticks=[], yticks=[])
        fig.colorbar(m, ax=axs, label="Normalized Shannon entropy", shrink=0.65)
        save(fig, f"entropy_{s}")

        if k == 0:
            fig, axs = plt.subplots(6, 4, figsize=(11, 16))
            fig.subplots_adjust(left=0.14, right=0.84, wspace=0.1, hspace=0.1)
            for c in range(6):
                for j in range(4):
                    ax = axs[c, j]
                    m = ax.imshow(
                        np.ma.array(probability[c, j], mask=~active[j]),
                        origin="lower",
                        cmap=continuous,
                        vmin=0,
                        vmax=1,
                        interpolation="nearest",
                    )
                    ax.set(xticks=[], yticks=[])
                    if c == 0:
                        ax.set_title(f"Layer {layers[j]}")
                    if j == 0:
                        ax.set_ylabel(NAMES[c])
            fig.colorbar(
                m,
                cax=fig.add_axes([0.88, 0.32, 0.025, 0.36]),
                label=f"Probability, {meta['n']} realizations",
            )
            save(fig, "facies_probabilities")

    # Facies proportions bar chart (levee omitted, as in the manuscript).
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    keys = ["training image", "hard data", "with vertical sampling", "without vertical sampling"]
    for j, (key, c) in enumerate(zip(keys, BAR_COLOURS, strict=True)):
        ax.bar(
            np.arange(5) + (j - 1.5) * 0.18,
            [meta["proportions"][key][str(i)] for i in range(5)],
            0.18,
            color=c,
            label=key,
        )
    ax.set(xticks=range(5), xticklabels=NAMES[:5], ylabel="Facies proportion", ylim=(0, 0.72))
    ax.tick_params(axis="x", rotation=30)
    ax.legend(fontsize=9)
    save(fig, "facies_proportions")

    # Paired vertical sections plus a bottom-layer locator.
    fig = plt.figure(figsize=(12, 9), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.4])
    for row, k in enumerate([1, 0]):
        for col, key in enumerate(["sections_yz", "sections_xz"]):
            ax = fig.add_subplot(gs[row, col])
            ax.imshow(
                np.ma.masked_equal(db[key][k], 255),
                origin="lower",
                cmap=cm,
                norm=norm,
                aspect="auto",
                interpolation="nearest",
            )
            ax.set(
                title=f"{'Without' if k else 'With'} vertical sampling; "
                f"{'x=203' if col == 0 else 'y=252'}",
                ylabel="Transformed layer",
                xlabel="y index" if col == 0 else "x index",
            )
    ax = fig.add_subplot(gs[2, :])
    ax.imshow(
        np.ma.array(db["representative_layers"][0], mask=~active[0]),
        origin="lower",
        cmap=cm,
        norm=norm,
        interpolation="nearest",
    )
    ax.axvline(203, color="black")
    ax.axhline(252, color="black")
    ax.set(title="Bottom-layer locator", xlabel="x index", ylabel="y index")
    fig.legend(handles=legend, loc="center right", bbox_to_anchor=(0.98, 0.22))
    save(fig, "paired_vertical_sections")
    db.close()


if __name__ == "__main__":
    main()
