r"""
Scores of the downscaling methods
---------------------------------

The five test scenes are scored against Sentinel-2 for the Landsat input, the
regression, Direct Sampling (a single realization and the mean of three) and
the RDN: RMSE per band and of the NDVI, and the variability at 10 and 20 m.
The table is written to results/scores.md,
all values to results/scores.json.

    python evaluate.py --data land2sent
"""

import argparse
import json
import os

import data
import method
import numpy as np
import run

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

METHODS = ("landsat", "regression", "ds", "mean3", "rdn")
LABEL = {
    "landsat": "Landsat input",
    "regression": "Regression",
    "ds": "Regression + DS, single",
    "mean3": "Regression + DS, mean of 3",
    "rdn": "RDN",
}
KEYS = (
    "rmse_blue",
    "rmse_green",
    "rmse_red",
    "rmse_nir",
    "ndvi_rmse",
    "var1020",
)
LAGS = np.arange(1, 31)  # pixels of 10 m

###############################################################################
# Metrics of one image e (4, 480, 480) against the truth t.


def ndvi(c):
    """NDVI of an image with the band order blue, green, red, NIR."""
    return (c[3] - c[2]) / (c[3] + c[2])


def ndvi_rmse(e, t):
    """RMSE of the NDVI over the pixels where both NDVIs are finite."""
    a, b = ndvi(t), ndvi(e)
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[ok] - b[ok]) ** 2)))


def vario(x, lags=LAGS):
    """Semivariance of an image at lags (pixels), mean of the x and y directions."""
    return np.array(
        [
            (
                np.mean((x[:, h:] - x[:, :-h]) ** 2)
                + np.mean((x[h:] - x[:-h]) ** 2)
            )
            / 4
            for h in lags
        ]
    )


def log_vario_ratio(e, t):
    """Log of the variogram ratio e / t at the lags, mean over bands: (len(LAGS),)."""
    return np.mean([np.log(vario(e[i]) / vario(t[i])) for i in range(4)], 0)


def score(e, t):
    """Scores of e against t, and the log variogram ratio at all lags."""
    r = {
        f"rmse_{b}": float(np.sqrt(np.mean((e[i] - t[i]) ** 2)))
        for i, b in enumerate(method.ORDER)
    }
    r["ndvi_rmse"] = ndvi_rmse(e, t)
    curve = log_vario_ratio(e, t)
    r["var1020"] = float(np.exp(np.mean(curve[:2])))
    return r, curve


###############################################################################
# Scores of the five scenes. A single realization is the mean over the seeds
# of the scores of each seed.


def score_scene(k, data_dir):
    """Dict method -> scores of scene `k`, and method -> log variogram ratio."""
    tg_s2, tg_ls, ti_s2, ti_ls = data.load(k, data_dir)
    ds = [run.stitch(k, s) for s in run.SEEDS]
    rdn = np.load(os.path.join(run.OUT, f"rdn_img{k}.npy")).astype(float)
    images = {
        "landsat": [method.nn3(tg_ls)],
        "regression": [method.regression(ti_s2, ti_ls, tg_ls)],
        "ds": ds,
        "mean3": [np.mean(ds, 0)],
        "rdn": [rdn],
    }
    scores, curves = {}, {}
    for m, es in images.items():
        res = [score(e, tg_s2) for e in es]
        scores[m] = {q: float(np.mean([r[q] for r, _ in res])) for q in KEYS}
        curves[m] = np.mean([c for _, c in res], 0).tolist()
    return scores, curves


def mean_scores(scores):
    """Mean over the scenes of the scores of each method."""
    return {
        m: {
            q: float(np.mean([s[m][q] for s in scores.values()])) for q in KEYS
        }
        for m in METHODS
    }


def beyond_50m(curves):
    """Min and max over the lags beyond 50 m of the variogram ratio, geometric mean over scenes."""
    out = {}
    for m in METHODS:
        g = np.exp(np.mean([c[m] for c in curves.values()], 0))
        out[m] = (float(g[LAGS > 5].min()), float(g[LAGS > 5].max()))
    return out


###############################################################################
# Scores table: mean over the five scenes.


def table(mean, ranges):
    """Markdown text of the scores and of the variogram ranges beyond 50 m."""
    head = "| Method | RMSE blue | green | red | NIR | NDVI | Variability |"
    lines = [head, "|" + " --- |" * 7]
    for m in METHODS:
        v = mean[m]
        fine = ["-"] if m == "landsat" else [f"{v['var1020']:.4f}"]
        cells = [f"{v[q]:.5f}" for q in KEYS[:4]] + [f"{v['ndvi_rmse']:.5f}"]
        lines.append(f"| {LABEL[m]} | " + " | ".join(cells + fine) + " |")
    lines += ["", "Variogram ratio beyond 50 m (min - max over lags):", ""]
    lines += [
        f"- {LABEL[m]}: {lo:.2f} - {hi:.2f}"
        for m, (lo, hi) in ranges.items()
        if m != "landsat"
    ]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--data", default=data.DATA_DIR)
    args = ap.parse_args()
    scores, curves = {}, {}
    for k in sorted(data.scenes()):
        scores[k], curves[k] = score_scene(k, args.data)
        print(f"scene {k} done", flush=True)
    mean, ranges = mean_scores(scores), beyond_50m(curves)
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "scores.md"), "w") as f:
        f.write(table(mean, ranges))
    with open(os.path.join(RESULTS, "scores.json"), "w") as f:
        json.dump(
            {
                "scenes": scores,
                "mean": mean,
                "log_vario_ratio": curves,
                "beyond_50m": ranges,
            },
            f,
            indent=1,
        )
    print(table(mean, ranges))


if __name__ == "__main__":
    main()
