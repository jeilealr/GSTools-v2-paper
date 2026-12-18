r"""
Figures of the satellite paper
------------------------------

Fig 1 is the workflow on one window of scene 4, Fig 2 the errors and the
variability of the methods and Fig 3 one window of each scene. Fig 2 is drawn
from results/scores.json; Figs 1 and 3 need the stored simulations in out/.

    python figures.py --data land2sent
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
import data  # noqa: E402
import evaluate  # noqa: E402
import method  # noqa: E402
import run  # noqa: E402
import style  # noqa: E402

RESULTS = os.path.join(HERE, "results")
COL, NAME, W = style.COL, style.NAME, style.W
ORANGE = "#D55E00"
CM = 1 / 2.54


def bands(a):
    """Dict band name -> image of an array (4, H, W) in file order."""
    return dict(zip(method.ORDER, a))


###############################################################################
# Fig 1: workflow, scene 4 window 7, realization 1.

INK, MUTED, GREY, BLUE = "#0b0b0b", "#52514e", "#f4f3f0", "#dfeafa"
H = 7.2  # height of the schematic in cm


def fig1(data_dir):
    """Workflow schematic with the images of one window."""
    k, j = 4, 7
    _, tg_ls, ti_s2, ti_ls = data.load(k, data_dir)
    ls, fine = method.window(j)
    tg_w = tg_ls[(slice(None),) + ls]
    c_ti, c_tg = method.trend(ti_s2, ti_ls, tg_w)
    t_ti = method.up3(c_ti)
    r_ti = np.mean(method.lg(ti_s2) - t_ti, 0)
    trend = np.exp(method.up3(c_tg))
    with np.load(run.path_of(k, 1, j)) as z:
        res = np.stack([z[b] for b in method.ORDER])
    r_tg = np.mean(np.log(res / trend), 0)
    rgb = style.stretch(bands(ti_s2))
    v = np.percentile(np.abs(r_ti), 99)
    cmap = LinearSegmentedColormap.from_list(
        "div", [COL["ds"], "#f0efec", ORANGE]
    )

    f = plt.figure(figsize=(17 * CM, H * CM))
    ax = f.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 17)
    ax.set_ylim(0, H)
    ax.axis("off")

    def box(x, y, bw, bh, title, fc, ec=INK):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                bw,
                bh,
                boxstyle="round,pad=0,rounding_size=0.15",
                fc=fc,
                ec=ec,
                lw=0.8,
            )
        )
        ax.text(
            x + bw / 2,
            y + bh - 0.18,
            title,
            ha="center",
            va="top",
            fontsize=7.6,
            weight="bold",
            linespacing=1.15,
        )

    def thumb(x, y, s, img, cap=None, **kw):
        a = f.add_axes((x / 17, y / H, s / 17, s / H))
        a.imshow(img, interpolation="nearest", **kw)
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_linewidth(0.5)
        if cap:
            ax.text(
                x + s / 2, y - 0.12, cap, ha="center", va="top", fontsize=6.5
            )

    def note(x, y, t):
        ax.text(
            x, y, t, ha="center", va="center", fontsize=6.6, linespacing=1.25
        )

    def label(x, y, t):
        ax.text(
            x,
            y,
            t,
            ha="center",
            va="center",
            fontsize=6.6,
            color=MUTED,
            bbox=dict(fc="white", ec="none", pad=1.2),
            linespacing=1.2,
        )

    def arrow(p0, p1, dashed=False, rad="arc3"):
        ax.annotate(
            "",
            xy=p1,
            xytext=p0,
            arrowprops=dict(
                arrowstyle="-|>",
                lw=0.9,
                color=INK,
                mutation_scale=8,
                shrinkA=0,
                shrinkB=0,
                ls="--" if dashed else "-",
                connectionstyle=rad,
            ),
        )

    box(0.1, 3.95, 3.6, 3.15, "Training image", GREY)
    thumb(0.3, 5.0, 1.4, rgb(bands(method.nn3(ti_ls))), "Landsat\n30 m")
    thumb(1.95, 5.0, 1.4, rgb(bands(ti_s2)), "Sentinel-2\n10 m")
    note(1.9, 4.18, "neighbouring tile")
    box(0.1, 0.25, 3.6, 3.15, "Target", GREY)
    thumb(1.15, 0.95, 1.5, rgb(bands(method.nn3(tg_w))), "Landsat 30 m")
    box(5.1, 1.55, 3.4, 3.95, "Step 1  Regression", BLUE, COL["ds"])
    thumb(6.0, 2.75, 1.6, rgb(bands(trend)))
    note(6.8, 2.15, "log-linear in the four\nLandsat bands, per band")
    box(
        9.15,
        1.55,
        3.7,
        3.95,
        "Step 2  Direct Sampling\nof the residual",
        BLUE,
        COL["ds"],
    )
    thumb(10.2, 2.75, 1.6, r_tg, cmap=cmap, vmin=-v, vmax=v)
    note(11.0, 2.15, "log(Sentinel-2 / trend),\nnew realization per seed")
    box(13.5, 1.55, 3.4, 3.95, "Step 3  Result", BLUE, COL["ds"])
    thumb(14.4, 2.75, 1.6, rgb(bands(res)))
    note(15.2, 2.15, "trend × exp(residual)")
    arrow((3.7, 5.0), (5.1, 4.4))
    label(4.4, 5.25, "fit")
    arrow((3.7, 1.9), (5.1, 2.6))
    label(4.4, 1.6, "apply")
    arrow((8.5, 3.5), (9.15, 3.5))
    arrow((12.85, 3.5), (13.5, 3.5))
    arrow(
        (3.7, 6.75),
        (11.0, 5.5),
        dashed=True,
        rad="angle,angleA=0,angleB=90,rad=0",
    )
    label(7.3, 6.75, "residual of the training image")
    ax.plot([6.8, 6.8, 11.0], [1.55, 0.85, 0.85], color=INK, lw=0.9, ls="--")
    arrow((11.0, 0.85), (11.0, 1.55), dashed=True)
    label(8.9, 0.85, "local contrast and brightness of the trend (given)")
    style.save(f, os.path.join(RESULTS, "fig1_workflow"))
    plt.close(f)


###############################################################################
# Fig 2: errors relative to the regression and variability by lag.

K2 = ("ds", "mean3", "rdn")
MARK = {"regression": "D", "ds": "o", "mean3": "s", "rdn": "^"}
ROWS = ("Blue", "Green", "Red", "NIR", "NDVI")


def fig2():
    """Error ratios (a) and variogram ratios (b) from results/scores.json."""
    with open(os.path.join(RESULTS, "scores.json")) as f:
        res = json.load(f)
    scenes = sorted(res["scenes"])
    ratio = {
        m: np.array(
            [
                [
                    res["scenes"][k][m][q] / res["scenes"][k]["regression"][q]
                    for q in evaluate.KEYS[:5]
                ]
                for k in scenes
            ]
        )
        for m in K2
    }
    f, (a, b) = plt.subplots(
        1,
        2,
        figsize=(W, W * 0.42),
        gridspec_kw=dict(wspace=0.35, width_ratios=[1, 1.15]),
    )
    for n, m in enumerate(K2):
        y = ratio[m]
        mean = y.mean(0)
        for i, row in enumerate(ROWS):
            a.errorbar(
                mean[i],
                i + (n - 1) * 0.25,
                xerr=[[mean[i] - y[:, i].min()], [y[:, i].max() - mean[i]]],
                fmt=MARK[m],
                ms=4.5,
                color=COL[m],
                elinewidth=0.9,
                capsize=0,
            )
            print(
                m,
                row,
                "RMSE / regression: mean %.3f, min %.3f, max %.3f"
                % (mean[i], y[:, i].min(), y[:, i].max()),
            )
    a.axvline(1, color="k", lw=0.8)
    a.text(1.005, -0.65, "regression", fontsize=6.5, va="center")
    a.set_yticks(range(5), list(ROWS))
    a.set_ylim(4.6, -0.95)
    a.set_xlabel("RMSE / RMSE of the regression (–)")
    a.set_title("(a) Error")
    lags = evaluate.LAGS
    methods = ("regression",) + K2
    for m in methods:
        curve = np.mean([res["log_vario_ratio"][k][m] for k in scenes], 0)
        g = np.exp(curve)
        b.plot(lags * 10, g, color=COL[m])
        print(
            m,
            "variogram ratio 10-20 m %.2f, 60-300 m min-max %.2f-%.2f"
            % (np.exp(curve[:2].mean()), g[lags > 5].min(), g[lags > 5].max()),
        )
    b.axvspan(0, 30, color="#eeeeee", zorder=0)
    b.axhline(1, color="k", lw=0.8, ls="--")
    b.text(295, 1.07, "Sentinel-2", fontsize=6.5, ha="right")
    b.set_yscale("log")
    b.yaxis.set_minor_formatter(plt.NullFormatter())
    b.set_yticks([0.125, 0.25, 0.5, 1, 2], ["1/8", "1/4", "1/2", "1", "2"])
    b.set_ylim(0.1, 1.6)
    b.set_xlim(0, 300)
    b.set_xlabel("Lag distance (m)")
    b.set_ylabel("Variogram / Sentinel-2 (–)")
    b.set_title("(b) Fine-scale variability")
    handles = [
        plt.Line2D([], [], color=COL[m], marker=MARK[m], ms=4.5, lw=1.4)
        for m in methods
    ]
    f.legend(
        handles,
        [NAME[m] for m in methods],
        loc="lower center",
        ncol=4,
        frameon=True,
        bbox_to_anchor=(0.5, 0.97),
        handlelength=2,
        columnspacing=1.2,
    )
    style.save(f, os.path.join(RESULTS, "fig2_results"))
    plt.close(f)


###############################################################################
# Fig 3: one window of each scene.

COLUMNS = (
    ("landsat", "(a) Landsat"),
    ("regression", "(b) Regression"),
    ("ds", "(c) Regression\n+ DS"),
    ("mean3", "(d) DS,\nmean of 3"),
    ("rdn", "(e) RDN"),
    ("truth", "(f) Sentinel-2"),
)


def fig3(data_dir):
    """Landsat, regression, DS, DS mean of 3, RDN and Sentinel-2 in one window per scene."""
    scenes = data.scenes()
    f, ax = plt.subplots(
        len(scenes),
        6,
        figsize=(W * 0.96, W * 0.9),
        gridspec_kw=dict(hspace=0.08, wspace=0.08),
    )
    for i, k in enumerate(sorted(scenes)):
        tg_s2, tg_ls, ti_s2, ti_ls = data.load(k, data_dir)
        _, fine = method.window(scenes[k]["window"])
        w = (slice(None),) + fine
        ds = [run.stitch(k, s) for s in run.SEEDS]
        rdn = np.load(os.path.join(run.OUT, f"rdn_img{k}.npy")).astype(float)
        images = {
            "landsat": method.nn3(tg_ls),
            "regression": method.regression(ti_s2, ti_ls, tg_ls),
            "ds": ds[0],
            "mean3": np.mean(ds, 0),
            "rdn": rdn,
            "truth": tg_s2,
        }
        win = {m: bands(img[w]) for m, img in images.items()}
        rgb = style.stretch(win["truth"])
        for j, (m, title) in enumerate(COLUMNS):
            style.show(ax[i, j], rgb(win[m]))
            if i == 0:
                ax[i, j].set_title(title)
    style.outer(ax, y=False)
    for i, k in enumerate(sorted(scenes)):
        name = style.SCENES[k].replace(", ", ",\n")
        ax[i, 0].set_ylabel(name + "\ny (km)")
    style.save(f, os.path.join(RESULTS, "fig3_scenes"))
    plt.close(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--data", default=data.DATA_DIR)
    args = ap.parse_args()
    style.use()
    os.makedirs(RESULTS, exist_ok=True)
    fig1(args.data)
    fig2()
    fig3(args.data)
    print("FIG_OK")


if __name__ == "__main__":
    main()
