"""Figures: TI vs DS realization, geological checks and large-domain sections.

Everything is drawn from full-resolution arrays; block diagrams show the true
outer faces of the volumes at physical aspect ratio (no resampling). The block
faces are rasterized in the PDF output to keep the files small.
"""

from pathlib import Path

import matplotlib
import matplotlib.ticker
import matplotlib.transforms

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from mpl_toolkits.mplot3d import proj3d  # noqa: E402

SPACING_M = 0.05
#: Resolution of PNG files and of the rasterized parts (block faces, sections) of PDF files.
DPI = 600

# Codes 0-9 as in Bayer et al. (2015) Table 2, coloured by hydrofacies group:
# Gcm (browns), Gcg,a (blues/greens), GS-x (purple), S-x (pink).
FACIES = ["Gcm", "cGcm", "sGcm", "Gcg,o", "cGcg,o", "sGcg,o", "sGcm,b", "fGcm,b", "GS-x", "S-x"]
FACIES_COLORS = ["#8c510a", "#d08c2a", "#e8cf8a", "#08306b", "#2f7fc1", "#8ec4e8",
                 "#b5e3a0", "#2e8b3e", "#7b3294", "#e7298a"]
CMAP = ListedColormap(FACIES_COLORS)
SERIES = {"TI": "#444444", "DS": "#0072b2", "PUB": "#d55e00", "BIG": "#009e73"}
# Legend texts; "{n}" is replaced by the number of volumes in the series.
LABELS = {"TI": "Training image", "DS": "GSTools DS ({n} volumes)",
          "PUB": "Published holdout ({n} realizations)", "BIG": "Published large realization ({n} tiles)"}

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                     "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": DPI})


def _facies_handles():
    pairs = zip(FACIES, FACIES_COLORS, strict=True)
    return [Patch(color=c, label=f"{k} {n}") for k, (n, c) in enumerate(pairs)]


def _faces(ax, a, offset=(0.0, 0.0, 0.0)):
    """Draw the top (z max), front (y = 0) and right (x max) faces of a [x, y, z] volume."""
    nx, ny, nz = a.shape
    h = SPACING_M
    ox, oy, oz = offset
    xe = ox + h * np.arange(nx + 1)
    ye = oy + h * np.arange(ny + 1)
    ze = oz + h * np.arange(nz + 1)
    kw = dict(rstride=1, cstride=1, shade=False, linewidth=0, antialiased=False, rasterized=True)

    def pad(c):
        return np.pad(c, ((0, 1), (0, 1), (0, 0)), mode="edge")

    rgba = np.array([matplotlib.colors.to_rgba(c) for c in FACIES_COLORS])
    X, Y = np.meshgrid(xe, ye, indexing="ij")
    ax.plot_surface(X, Y, np.full_like(X, ze[-1]), facecolors=pad(rgba[a[:, :, -1]]), **kw)
    X, Z = np.meshgrid(xe, ze, indexing="ij")
    ax.plot_surface(X, np.full_like(X, ye[0]), Z, facecolors=pad(rgba[a[:, 0, :]]), **kw)
    Y, Z = np.meshgrid(ye, ze, indexing="ij")
    ax.plot_surface(np.full_like(Y, xe[-1]), Y, Z, facecolors=pad(rgba[a[-1, :, :]]), **kw)


def _block(ax, a, title, extent_ref, z_exaggeration=1.0):
    _faces(ax, a)
    ex, ey, ez = (n * SPACING_M for n in extent_ref)
    ax.set_xlim(0, ex)
    ax.set_ylim(0, ey)
    ax.set_zlim(0, ez)
    ax.set_box_aspect((ex, ey, ez * z_exaggeration))
    step = (10.0 if max(ex, ey) > 40 else 8.0 if max(ex, ey) > 24 else 4.0 if max(ex, ey) > 12
            else 2.0 if max(ex, ey) > 6 else 1.0)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(matplotlib.ticker.MultipleLocator(step))
    ax.zaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2.0))
    ax.view_init(elev=24, azim=-58)
    ax.set_xlabel("x (m)", labelpad=-2)
    ax.set_ylabel("y (m)", labelpad=-2)
    ax.set_zlabel("z (m)", labelpad=-4)
    ax.tick_params(pad=-1, labelsize=6)
    ax.set_title(title, pad=-4)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_visible(False)
    ax.grid(False)


def _zlabel_above_ticks(ax, dx_pt=10, dy_pt=6):
    """Replace the z label of a 3D block by a short label above its tick column.

    For flat blocks side by side, matplotlib puts the z label next to the neighbouring panel.
    Call after the figure layout is final.
    """
    fig = ax.figure
    fig.canvas.draw()
    x, y, _ = proj3d.proj_transform(ax.get_xlim()[1], ax.get_ylim()[1], ax.get_zlim()[1], ax.get_proj())
    xf, yf = fig.transFigure.inverted().transform(ax.transData.transform((x, y)))
    ax.set_zlabel("")
    shifted = matplotlib.transforms.offset_copy(fig.transFigure, fig, x=dx_pt, y=dy_pt, units="points")
    fig.text(xf, yf, "z (m)", transform=shifted, ha="center", va="bottom",
             fontsize=plt.rcParams["axes.labelsize"])


def _slice(ax, img, extent, title, xlabel, ylabel):
    ax.imshow(img.T, origin="lower", cmap=CMAP, vmin=-0.5, vmax=9.5, extent=extent,
              interpolation="nearest", aspect="equal")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def figure_ti_vs_sg(ti, sg, out_base, sg_label):
    """Figure 1: TI and SG block diagrams at a shared physical scale plus orthogonal slices."""
    fig = plt.figure(figsize=(7.2, 7.6))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.55, 0.75, 0.75], width_ratios=[1, 1, 1],
                          hspace=0.45, wspace=0.28)
    ax_ti = fig.add_subplot(gs[0, 0], projection="3d")
    ax_sg = fig.add_subplot(gs[0, 1:], projection="3d")
    _block(ax_ti, ti, f"(a) TI {ti.shape[0]}×{ti.shape[1]}×{ti.shape[2]}", ti.shape)
    _block(ax_sg, sg, f"(b) {sg_label} {sg.shape[0]}×{sg.shape[1]}×{sg.shape[2]}", sg.shape)
    h = SPACING_M
    for row, (vol, name) in enumerate([(ti, "TI"), (sg, "DS")], start=1):
        nx, ny, nz = vol.shape
        jy, ix, kz = ny // 2, nx // 2, nz // 2
        letter = "cde" if row == 1 else "fgh"
        _slice(fig.add_subplot(gs[row, 0]), vol[:, jy, :], [0, nx * h, 0, nz * h],
               f"({letter[0]}) {name} xz, y = {jy * h:.2f} m", "x (m)", "z (m)")
        _slice(fig.add_subplot(gs[row, 1]), vol[ix, :, :], [0, ny * h, 0, nz * h],
               f"({letter[1]}) {name} yz, x = {ix * h:.2f} m", "y (m)", "z (m)")
        _slice(fig.add_subplot(gs[row, 2]), vol[:, :, kz], [0, nx * h, 0, ny * h],
               f"({letter[2]}) {name} xy, z = {kz * h:.2f} m", "x (m)", "y (m)")
    handles = _facies_handles()
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.005),
               title="Hydrofacies code (Bayer et al. 2015, Table 2)")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.97, bottom=0.11)
    _save(fig, out_base)


def figure_ti_vs_ds_blocks(ti, sg, out_base):
    """Compact figure: TI and DS block diagrams plus one xz section of each at the same scale."""
    h = SPACING_M
    fig = plt.figure(figsize=(7.2, 4.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.7, 0.62], width_ratios=[ti.shape[0], sg.shape[0]],
                          hspace=0.25, wspace=0.12)
    _block(fig.add_subplot(gs[0, 0], projection="3d"), ti,
           f"(a) Training image {ti.shape[0]}×{ti.shape[1]}×{ti.shape[2]}", ti.shape)
    _block(fig.add_subplot(gs[0, 1], projection="3d"), sg,
           f"(b) GSTools DS realization {sg.shape[0]}×{sg.shape[1]}×{sg.shape[2]}", sg.shape)
    for col, (vol, name, letter) in enumerate([(ti, "Training image", "c"), (sg, "DS realization", "d")]):
        nx, ny, nz = vol.shape
        jy = ny // 2
        ax = fig.add_subplot(gs[1, col])
        title = f"({letter}) {name}, xz section, y = {jy * h:.1f} m"
        _slice(ax, vol[:, jy, :], [0, nx * h, 0, nz * h], title, "x (m)", "z (m)")
        if col:
            ax.set_ylabel("")
    handles = _facies_handles()
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.01),
               title="Hydrofacies (Bayer et al. 2015)")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.97, bottom=0.17)
    _save(fig, out_base)


def figure_big_blocks(ti, big, ds, out_base, ds_label, z_exaggeration=2.0):
    """Large domain: TI, published sim-big and a DS realization as blocks, plus one xz section each.

    Each block is drawn at its own extent (TI 16 x 10 x 7 m, large realizations 50 x 50 x 7 m).
    Vertical exaggeration as given (state it in the caption).
    """
    h = SPACING_M
    fig = plt.figure(figsize=(7.2, 6.6))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.45, 1, 1], hspace=0.3, wspace=0.12)
    blocks = [
        (ti, f"(a) Training image, {ti.shape[0]}×{ti.shape[1]}×{ti.shape[2]}"),
        (big, f"(b) Published large realization,\n{big.shape[0]}×{big.shape[1]}×{big.shape[2]}"),
        (ds, f"(c) {ds_label},\n{ds.shape[0]}×{ds.shape[1]}×{ds.shape[2]}"),
    ]
    block_axes = []
    for col, (vol, title) in enumerate(blocks):
        block_axes.append(fig.add_subplot(gs[0, col], projection="3d"))
        _block(block_axes[-1], vol, title, vol.shape, z_exaggeration)
    sections = [(big, "Published large realization", "d"), (ds, ds_label, "e")]
    for row, (vol, name, letter) in enumerate(sections, start=1):
        nx, ny, nz = vol.shape
        jy = ny // 2
        ax = fig.add_subplot(gs[row, :])
        title = f"({letter}) {name}, xz section, y = {jy * h:.1f} m"
        _slice(ax, vol[:, jy, :], [0, nx * h, 0, nz * h], title, "x (m)" if row == 2 else "", "z (m)")
        ax.set_aspect(z_exaggeration)
        if row == 1:
            ax.tick_params(labelbottom=False)
    fig.legend(handles=_facies_handles(), loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.01), title="Hydrofacies (Bayer et al. 2015)")
    fig.subplots_adjust(left=0.06, right=0.95, top=0.93, bottom=0.14)
    for ax in block_axes:
        _zlabel_above_ticks(ax)
    _save(fig, out_base)


def figure_big_ensemble(big, fields, labels, out_base, z_m=1.75):
    """Plan views at one depth: published sim-big and several DS realizations."""
    h = SPACING_M
    kz = int(round(z_m / h))
    vols = [big, *fields]
    names = ["Published large\nrealization", *labels]
    fig, axes = plt.subplots(1, len(vols), figsize=(7.2, 7.2 / len(vols) * 1.5), sharey=True)
    for i, (ax, vol, name) in enumerate(zip(axes, vols, names, strict=True)):
        nx, ny, _ = vol.shape
        _slice(ax, vol[:, :, kz], [0, nx * h, 0, ny * h], f"({chr(97 + i)}) {name}", "x (m)",
               "y (m)" if i == 0 else "")
    fig.legend(handles=_facies_handles(), loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.02), title=f"Hydrofacies, horizontal section at z = {kz * h:.2f} m")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.86, bottom=0.36, wspace=0.08)
    _save(fig, out_base)


def figure_big_sections(a, b, out_base, names):
    """Figure 3: two large volumes side by side: plan views at two depths, then xz and yz sections."""
    h = SPACING_M
    nx, ny, nz = a.shape
    fig = plt.figure(figsize=(7.2, 10.4))
    gs = fig.add_gridspec(6, 2, height_ratios=[1, 1, 0.3, 0.3, 0.3, 0.3], hspace=0.95, wspace=0.2)
    letters = iter("abcdefghijkl")
    for row, kz in enumerate((nz // 4, 3 * nz // 4)):
        for col, (vol, name) in enumerate(zip((a, b), names, strict=True)):
            _slice(fig.add_subplot(gs[row, col]), vol[:, :, kz], [0, nx * h, 0, ny * h],
                   f"({next(letters)}) {name}\nxy, z = {kz * h:.2f} m", "x (m)", "y (m)")
    jy, ix = ny // 2, nx // 2
    sections = [(a[:, jy, :], names[0], f"xz, y = {jy * h:.1f} m", "x (m)"),
                (b[:, jy, :], names[1], f"xz, y = {jy * h:.1f} m", "x (m)"),
                (a[ix, :, :], names[0], f"yz, x = {ix * h:.1f} m", "y (m)"),
                (b[ix, :, :], names[1], f"yz, x = {ix * h:.1f} m", "y (m)")]
    for row, (img, name, where, xlabel) in enumerate(sections, start=2):
        _slice(fig.add_subplot(gs[row, :]), img, [0, img.shape[0] * h, 0, nz * h],
               f"({next(letters)}) {name}, {where}", xlabel, "z (m)")
    handles = _facies_handles()
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.005),
               title="Hydrofacies code (Bayer et al. 2015, Table 2)")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.96, bottom=0.09)
    _save(fig, out_base)


def _save(fig, out_base):
    out_base = Path(out_base)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=DPI)
    fig.savefig(out_base.with_suffix(".pdf"), dpi=DPI)
    plt.close(fig)


def _stack(summaries, key):
    return np.array([np.array(s[key], dtype=float) for s in summaries])


def figure_checks(ti_summ, ds_summ, pub_summ, published_tables, out_base,
                  profile_facies=(1, 2, 4, 5), labels=None, big_summ=None):
    """Proportions, vertical profiles and intrinsic connectivity.

    ``labels`` overrides the legend text of the TI / DS / PUB / BIG series. ``big_summ``
    (optional) adds the tiles of the published large realization as a fourth series.
    """
    labels = {**LABELS, **(labels or {})}
    fig = plt.figure(figsize=(7.2, 6.6))
    outer = fig.add_gridspec(3, 1, height_ratios=[0.8, 0.85, 0.8], hspace=0.7)
    k = np.arange(10)
    groups = [("TI", [ti_summ]), ("DS", ds_summ), ("PUB", pub_summ)]
    if big_summ is not None:
        groups.insert(2, ("BIG", big_summ))
    n_groups = len(groups)

    # (a) proportions
    ax = fig.add_subplot(outer[0])
    width = 0.78 / n_groups
    for j, (name, summ) in enumerate(groups):
        p = _stack(summ, "proportions")
        x = k + (j - (n_groups - 1) / 2) * width
        ax.bar(x, p.mean(0), width * 0.9, color=SERIES[name], label=labels[name].format(n=len(summ)))
        if len(summ) > 1:
            ax.errorbar(x, p.mean(0), yerr=[p.mean(0) - p.min(0), p.max(0) - p.mean(0)], fmt="none",
                        ecolor="#222222", elinewidth=0.7, capsize=1.5)
    ax.set_xticks(k, [f"{i}\n{n}" for i, n in enumerate(FACIES)], fontsize=7)
    ax.set_ylabel("Proportion (–)")
    ax.set_title("(a) Facies proportions (bars: mean; whiskers: min–max over the volumes of each series)",
                 loc="left", pad=16 if n_groups <= 3 else 27)
    ax.legend(frameon=False, ncol=min(n_groups, 3) if n_groups != 4 else 2, loc="lower left",
              bbox_to_anchor=(0.0, 1.0))

    # (b) vertical proportion profiles
    sub = outer[1].subgridspec(1, len(profile_facies), wspace=0.15)
    for i, f in enumerate(profile_facies):
        ax = fig.add_subplot(sub[i])
        for name, summ in groups:
            v = _stack(summ, "vertical_profile")[:, :, f]
            z = SPACING_M * (np.arange(v.shape[1]) + 0.5)
            if len(summ) > 1:
                ax.fill_betweenx(z, v.min(0), v.max(0), color=SERIES[name], alpha=0.18, linewidth=0)
            ax.plot(v.mean(0), z, color=SERIES[name], lw=1.2)
        ax.set_title(("(b) " if i == 0 else "") + f"{f} {FACIES[f]}", loc="left")
        ax.set_xlabel("Proportion in slice (–)")
        if i == 0:
            ax.set_ylabel("z (m)")
        else:
            ax.tick_params(labelleft=False)
    # (c) intrinsic connectivity
    ax = fig.add_subplot(outer[2])
    for j, (name, summ) in enumerate(groups):
        g = _stack(summ, "intrinsic_connectivity")
        x = k + (j - (n_groups - 1) / 2) * width
        ax.scatter(np.repeat(x[None], len(summ), 0).ravel(), g.ravel(), s=6, color=SERIES[name],
                   alpha=0.5, linewidths=0)
        ax.scatter(x, np.nanmean(g, 0), s=26, color=SERIES[name], marker="_", linewidths=1.6)
    if published_tables is not None:
        m, s = published_tables["mean"], published_tables["std"]
        ax.errorbar(k + n_groups / 2 * width, m, yerr=s, fmt="o", ms=2.5, color="#999999", elinewidth=0.8,
                    label="Published 100-realization mean ± std (PANGAEA table)")
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.18))
    ax.set_xticks(k, [f"{i}\n{n}" for i, n in enumerate(FACIES)], fontsize=7)
    ax.set_ylim(-0.02, 1.02)
    ax.set_ylabel("Intrinsic connectivity Γ (–)")
    ax.set_title("(c) Intrinsic connectivity Γ, 6-neighbour (dots: single volumes; bar: mean)",
                 loc="left", pad=16)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.92 if n_groups <= 3 else 0.9, bottom=0.07)
    _save(fig, out_base)
