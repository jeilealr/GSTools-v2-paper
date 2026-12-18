r"""
Figures of the gap-fill paper
-----------------------------

Fig 0 is the workflow schematic (synthetic series, no data). Fig 1 shows one
gap of test set D with its DS members and the regression. Fig 2 is drawn from
the scores in results/scores_D.json.

    python figures.py --zips zips
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
import data  # noqa: E402
import run  # noqa: E402
import style  # noqa: E402

T, RH, P, PRES, WIND, CLOUD = range(6)
CM = 1 / 2.54
W = style.W  # 17 cm
DS_BLUE = style.COL["members"]
REG_ORANGE = style.COL["gap_regression"]
GREY = style.COL["ensemble_mean"]
INK, MUTED = "black", "#52514e"
CTX = 12  # hours of observed context on each side of the gap in Fig 1
EXAMPLE_EID = 132  # station 7341, 2022-02-22 14 UTC, 14 h

###############################################################################
# Paper rcParams: 8 pt text as in the earlier gap-fill figures.


def use_style():
    """Apply the shared style with the 8 pt text of the gap-fill figures."""
    style.use()
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.8,
            "legend.edgecolor": "0.6",
        }
    )


###############################################################################
# Fig 0: workflow schematic with small synthetic graphics.


def fig_workflow():
    """Workflow of the method as a schematic; the series are synthetic."""
    h = 7.2
    fig = plt.figure(figsize=(W, h * CM))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 17)
    ax.set_ylim(0, h)
    ax.axis("off")
    rng = np.random.default_rng(3)
    grey, blue_fc, band = "#f4f3f0", "#dfeafa", "#ecebe7"

    def box(x, y, w, hh, title, fc, ec=INK, fs=8):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                hh,
                fc=fc,
                ec=ec,
                lw=0.8,
                boxstyle="round,pad=0,rounding_size=0.15",
            )
        )
        ax.text(
            x + w / 2,
            y + hh - 0.18,
            title,
            ha="center",
            va="top",
            fontsize=fs,
            weight="bold",
            linespacing=1.15,
        )

    def text(x, y, s, fs=6.8, color=INK, **kw):
        kw.setdefault("ha", "center")
        ax.text(
            x,
            y,
            s,
            va="center",
            fontsize=fs,
            color=color,
            linespacing=1.25,
            **kw,
        )

    def inset(x, y, w, hh):
        a = fig.add_axes((x / 17, y / h, w / 17, hh / h))
        a.set_xticks([])
        a.set_yticks([])
        a.patch.set_alpha(0)
        for sp in a.spines.values():
            sp.set_visible(False)
        return a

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

    def label(x, y, s):
        text(x, y, s, color=MUTED, bbox=dict(fc="white", ec="none", pad=1.2))

    ###########################################################################
    # One synthetic hourly series for the small panels; the gap is hours
    # 30 to 47.

    t = np.arange(78)
    g0, g1 = 30, 48
    L = g1 - g0

    def smooth(x, k):
        return np.convolve(x, np.ones(k) / k, "same")

    interp = 1.8 * np.sin(2 * np.pi * (t - 8) / 24)
    interp += 0.3 * np.sin(2 * np.pi * t / 70)
    resid_true = smooth(rng.normal(0, 1.0, 78), 9) * 1.6
    resid_true += smooth(rng.normal(0, 0.35, 78), 2)
    obs = interp + resid_true
    lin = np.linspace(0, 1, L + 2)[1:-1]
    edge = resid_true[g0 - 1] + (resid_true[g1] - resid_true[g0 - 1]) * lin

    def bridge():
        w = np.cumsum(rng.normal(0, 0.17, L + 2))
        return (w - np.linspace(0, 1, L + 2) * w[-1])[1:-1]

    resid = np.array([edge + bridge() for _ in range(10)])
    members = interp[g0:g1] + resid

    def series(a):
        a.axvspan(g0 - 0.5, g1 - 0.5, color=band, lw=0)
        a.set_xlim(0, 77)

    ###########################################################################
    # Inputs: the neighbouring stations and the station record.

    box(0.1, 4.25, 3.5, 2.8, "Neighbouring stations", grey, fs=7.5)
    a = inset(0.2, 4.4, 2.1, 2.0)
    ang = np.deg2rad([15, 60, 105, 150, 200, 240, 290, 330])
    rad = np.array([0.8, 1.0, 0.65, 0.95, 0.75, 1.0, 0.7, 0.9])
    xs, ys = rad * np.cos(ang), rad * np.sin(ang)
    for x, y in zip(xs, ys):
        a.plot([0, x], [0, y], color=MUTED, lw=0.5, zorder=1)
    a.scatter(xs, ys, s=16, color=MUTED, zorder=2)
    a.scatter(
        [0], [0], s=46, facecolor="white", edgecolor=INK, lw=1.2, zorder=3
    )
    a.set_xlim(-1.25, 1.25)
    a.set_ylim(-1.15, 1.15)
    a.set_aspect("equal")
    ax.scatter([2.4], [5.75], s=22, facecolor="white", edgecolor=INK, lw=1)
    text(2.57, 5.75, "station\nwith gap", fs=6.3, ha="left")
    ax.scatter([2.4], [5.05], s=10, color=MUTED)
    text(2.57, 5.05, "up to 8\nnearest", fs=6.3, ha="left")

    box(0.1, 0.25, 3.5, 2.8, "Station record", grey, fs=7.5)
    a = inset(0.3, 0.9, 3.1, 1.25)
    series(a)
    a.plot(t[:g0], obs[:g0], color=INK, lw=0.8)
    a.plot(t[g1:], obs[g1:], color=INK, lw=0.8)
    a.text(
        38.5,
        obs.max() + 0.3,
        "gap",
        fontsize=6,
        ha="center",
        va="top",
        color=MUTED,
    )
    text(1.85, 0.6, "hourly, 2004–2021")

    ###########################################################################
    # Steps 1 to 3 and the arrows between them.

    box(
        5.15,
        1.65,
        3.4,
        3.75,
        "Step 1  Regression\ninterpolation",
        blue_fc,
        DS_BLUE,
    )
    a = inset(5.6, 2.55, 2.5, 1.75)
    xa = rng.normal(0, 1, 90)
    a.scatter(xa, 0.9 * xa + rng.normal(0, 0.35, 90), s=3, color=MUTED, lw=0)
    xx = np.array([-2.4, 2.4])
    a.plot(xx, 0.9 * xx, color=REG_ORANGE, lw=1.1)
    a.text(1.1, -1.6, "slope β", fontsize=6, color=REG_ORANGE, ha="left")
    for sp in ("left", "bottom"):
        a.spines[sp].set_visible(True)
        a.spines[sp].set_linewidth(0.5)
    a.set_xlabel("neighbour anomaly", fontsize=6, labelpad=1)
    a.set_ylabel("station anomaly", fontsize=6, labelpad=1)
    text(6.85, 2.0, "T, dewpoint, pressure, wind")

    box(
        9.2,
        1.65,
        3.8,
        3.75,
        "Step 2  Direct Sampling\nof the residual",
        blue_fc,
        DS_BLUE,
        fs=7.6,
    )
    a = inset(9.4, 2.55, 3.4, 1.65)
    series(a)
    a.set_xlim(12, 66)
    a.axhline(0, color=MUTED, lw=0.4)
    a.plot(t[:g0], resid_true[:g0], color=INK, lw=0.8)
    a.plot(t[g1:], resid_true[g1:], color=INK, lw=0.8)
    for r in resid:
        a.plot(
            t[g0 - 1 : g1 + 1],
            np.r_[resid_true[g0 - 1], r, resid_true[g1]],
            color=DS_BLUE,
            lw=0.5,
            alpha=0.6,
        )
    text(11.1, 2.1, "observed − interpolation,\nwith rain and cloud")

    box(13.65, 1.65, 3.25, 3.75, "Step 3  Fill", blue_fc, DS_BLUE)
    a = inset(13.85, 2.75, 2.85, 1.6)
    series(a)
    a.set_xlim(12, 66)
    a.plot(t[:g0], obs[:g0], color=INK, lw=0.8)
    a.plot(t[g1:], obs[g1:], color=INK, lw=0.8)
    for m in members:
        a.plot(
            t[g0 - 1 : g1 + 1],
            np.r_[obs[g0 - 1], m, obs[g1]],
            color=DS_BLUE,
            lw=0.5,
            alpha=0.6,
        )
    a.plot(
        t[g0 - 4 : g1 + 4],
        interp[g0 - 4 : g1 + 4],
        color=REG_ORANGE,
        lw=0.9,
        ls="--",
    )
    for y, col, ls, s in (
        (2.5, REG_ORANGE, "--", "interpolation"),
        (2.15, DS_BLUE, "-", "10 members"),
        (1.85, INK, "-", "observed"),
    ):
        ax.plot([14.0, 14.4], [y, y], color=col, lw=0.9, ls=ls)
        ax.text(14.5, y, s, fontsize=6.3, va="center")

    arrow((3.6, 4.8), (5.15, 4.25))
    label(4.38, 5.25, "hourly\nanomaly")
    arrow((3.6, 2.45), (5.15, 2.95))
    label(4.38, 2.0, "climatology\nand β")
    arrow((8.55, 3.5), (9.2, 3.5))
    arrow((13.0, 3.5), (13.65, 3.5))
    arrow((3.6, 6.65), (11.1, 5.4), True, "angle,angleA=0,angleB=90,rad=0")
    label(7.4, 6.65, "neighbours' rain and cloud")
    arrow((3.6, 1.15), (10.1, 1.65), True, "angle,angleA=0,angleB=-90,rad=0")
    label(6.85, 1.15, "observed hours around the gap")
    arrow((3.6, 0.5), (12.1, 1.65), True, "angle,angleA=0,angleB=-90,rad=0")
    label(8.4, 0.5, "training image")
    style.save(fig, os.path.join(run.RESULTS, "fig0_workflow"))
    plt.close(fig)


###############################################################################
# Fig 1: one gap of set D, with the observed context.


def fig_example(zip_dir):
    """Five panels of one gap: observed context, DS members, regression."""
    ev = next(e for e in run.load_events("D") if e["eid"] == EXAMPLE_EID)
    s, L, sid = int(ev["start"]), int(ev["length"]), int(ev["sid"])
    with np.load(os.path.join(run.OUT, "D", f"{EXAMPLE_EID}.npz")) as z:
        ds, reg = z["ds"], z["reg"][0]
    raw = data.load_pools(zip_dir)
    hrs = np.arange(-CTX, L + CTX)
    rows = (
        (T, "temperature (°C)"),
        (RH, "humidity (%)"),
        (PRES, "pressure (hPa)"),
        (CLOUD, "cloud (oktas)"),
        (P, "rain (mm/h)"),
    )
    fig, axs = plt.subplots(
        len(rows),
        1,
        figsize=(W, 15 * CM),
        sharex=True,
        gridspec_kw=dict(hspace=0.25),
    )
    for ax, (j, ylabel) in zip(axs, rows):
        X, sids = raw[data.VARS[j]]
        col = np.flatnonzero(sids == sid)[0]
        obs = X[s - CTX : s + L + CTX, col]
        ax.axvspan(-0.5, L - 0.5, color=style.COL["gap"], lw=0)
        for m in ds[:, :, j]:
            ax.plot(np.arange(L), m, color=DS_BLUE, lw=0.7, alpha=0.45)
        ax.plot(np.arange(L), reg[:, j], color=REG_ORANGE, lw=1.0)
        ax.plot(hrs, obs, color=INK, lw=1.2)
        ax.set_ylabel(ylabel)
        if j == CLOUD:
            ax.set_ylim(-0.3, 8.3)
    axs[-1].set_xlabel("hours from gap start")
    fig.align_ylabels(axs)
    handles = [
        Line2D([], [], color=INK, lw=1.2),
        Line2D([], [], color=DS_BLUE, lw=0.9),
        Line2D([], [], color=REG_ORANGE, lw=1.0),
    ]
    fig.legend(
        handles,
        ["observed", "DS, ten members", "regression"],
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.89),
    )
    style.save(fig, os.path.join(run.RESULTS, "fig1_example"))
    plt.close(fig)


###############################################################################
# Fig 2: errors and realism, numbers from the scores file.


def fig_results(res):
    """(a) MAE of DS relative to the regression; (b) filled over truth."""
    names = ("Temperature", "Humidity", "Rain", "Pressure", "Wind", "Cloud")
    rows_b = (
        ("Hour-to-hour change", "change"),
        ("Clear or overcast hours", "clear_overcast"),
        ("Heavy-rain hours\n(≥ 1 mm/h)", "heavy_rain"),
    )
    fig, axs = plt.subplots(
        1, 2, figsize=(W, 8 * CM), gridspec_kw=dict(wspace=0.75)
    )
    for key, dy, mk, col in (
        ("single_member", -0.12, "o", DS_BLUE),
        ("ensemble_mean", 0.12, "s", GREY),
    ):
        r = res["fig2a"][key]
        for j in range(len(names)):
            v, lo, hi = r["value"][j], r["lo"][j], r["hi"][j]
            axs[0].errorbar(
                v,
                j + dy,
                xerr=[[v - lo], [hi - v]],
                fmt=mk,
                color=col,
                ms=5,
                lw=1.2,
                capsize=0,
            )
    axs[0].set_yticks(range(len(names)), names)
    axs[0].set_ylim(len(names) - 0.5, -0.7)
    axs[0].axvline(1, color=INK, lw=0.8)
    axs[0].text(1, -0.55, " regression", fontsize=7, va="center")
    axs[0].set_xlim(0.7, 1.5)
    axs[0].set_xlabel("MAE of DS / MAE of the regression")
    axs[0].set_title("(a) Error")
    for key, dy, mk, col in (
        ("DS", -0.12, "o", DS_BLUE),
        ("regression", 0.12, "D", REG_ORANGE),
    ):
        for i, (_, k) in enumerate(rows_b):
            d = res["fig2b"][k][key]
            v, lo, hi = d["value"], d["lo"], d["hi"]
            axs[1].errorbar(
                v,
                i + dy,
                xerr=[[v - lo], [hi - v]],
                fmt=mk,
                color=col,
                ms=5,
                lw=1.2,
                capsize=0,
            )
    axs[1].set_yticks(range(len(rows_b)), [r[0] for r in rows_b])
    axs[1].set_ylim(len(rows_b) - 0.5, -0.7)
    axs[1].axvline(1, color=INK, lw=0.8)
    axs[1].text(1, -0.55, " truth", fontsize=7, va="center")
    axs[1].set_xlim(0.4, 1.25)
    axs[1].set_xlabel("filled / truth")
    axs[1].set_title("(b) Realism")
    handles = [
        Line2D([], [], color=c, marker=m, ls="none")
        for c, m in ((DS_BLUE, "o"), (GREY, "s"), (REG_ORANGE, "D"))
    ]
    fig.legend(
        handles,
        ["DS, members", "DS, ensemble mean", "regression"],
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.93),
    )
    style.save(fig, os.path.join(run.RESULTS, "fig2_results"))
    plt.close(fig)


def main():
    """Draw the three figures into results/."""
    parser = argparse.ArgumentParser(description="Gap-fill figures.")
    parser.add_argument("--zips", default=os.path.join(HERE, "zips"))
    args = parser.parse_args()
    use_style()
    with open(os.path.join(run.RESULTS, "scores_D.json")) as f:
        res = json.load(f)
    fig_workflow()
    fig_example(args.zips)
    fig_results(res)
    print("FIG_OK")


if __name__ == "__main__":
    main()
