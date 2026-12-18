r"""
Gap filling and scores of the DWD test set
------------------------------------------

Every gap of the test set (set D, 256 gaps) is filled by
Direct Sampling (10 members) and by the regression baseline. The fills are
stored in out/, and the scores of the paper are written to results/.

    python run.py --workers 6 --zips zips
"""

import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import data
import method
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
RESULTS = os.path.join(HERE, "results")

T, RH, P, PRES, WIND, CLOUD = range(6)
SET = "D"  # the test set: lists/events_D.json
FILL_SEED = 20261121  # plus 1000 per gap index
SHUF_SEED = 20261119  # variables shuffled across members
BOOT_SEED = 20261125  # bootstrap over gaps, fresh stream per statistic
COV_SEED = 20261125  # coverage tie-breaks, fresh stream per variable
N_BOOT = 5000
WET, HEAVY = 0.1, 1.0  # mm/h

###############################################################################
# Filling the gaps. Each worker process loads the station pools once.

_STATE = {}


def _init_worker(zip_dir):
    """Load the raw pools, the pools with dewpoint and the coordinates in a worker."""
    _STATE["raw"] = data.load_pools(zip_dir)
    _STATE["pools"] = method.with_dewpoint(_STATE["raw"])
    _STATE["coords"] = data.coords(zip_dir)


def _fill_one(job):
    """Fill one gap, save it to its npz and return the eid and the seconds it took."""
    event, seed, path = job
    t0 = time.time()
    pools, coords, raw = _STATE["pools"], _STATE["coords"], _STATE["raw"]
    s, L, sid = int(event["start"]), int(event["length"]), int(event["sid"])
    truth = np.stack(
        [
            raw[v][0][s : s + L, np.flatnonzero(raw[v][1] == sid)[0]]
            for v in data.VARS
        ],
        axis=1,
    ).astype(np.float64)
    ds = method.fill(event, pools, coords, seed)
    reg = method.baseline(event, pools, coords)
    np.savez(path + ".part.npz", ds=ds, reg=reg[None], truth=truth)
    os.replace(path + ".part.npz", path)  # no partial file on interruption
    return event["eid"], time.time() - t0


def load_events(set_name):
    """Events of a test set: eid, idx, sid, start and length of each gap."""
    with open(os.path.join(HERE, "lists", f"events_{set_name}.json")) as f:
        return json.load(f)


def fill_set(set_name, zip_dir, workers):
    """Fill the gaps of a set that have no stored npz yet; returns the number of gaps."""
    events = load_events(set_name)
    os.makedirs(os.path.join(OUT, set_name), exist_ok=True)
    jobs = []
    for ev in events:
        path = os.path.join(OUT, set_name, f"{ev['eid']}.npz")
        if not os.path.exists(path):
            jobs.append((ev, FILL_SEED + 1000 * ev["idx"], path))
    if jobs:
        # Builds the pool cache before the workers start.
        data.load_pools(zip_dir)
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            workers,
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(zip_dir,),
        ) as ex:
            futures = [ex.submit(_fill_one, job) for job in jobs]
            for done, fut in enumerate(as_completed(futures), start=1):
                eid, secs = fut.result()
                print(
                    f"set {set_name} gap {eid:4d} {secs:7.1f} s ({done}/{len(jobs)})",
                    flush=True,
                )
    return len(events)


def read_gaps(set_name):
    """(ds, reg, truth) of every stored gap of a set, in event order."""
    gaps = []
    for ev in load_events(set_name):
        with np.load(os.path.join(OUT, set_name, f"{ev['eid']}.npz")) as z:
            gaps.append((z["ds"], z["reg"], z["truth"]))
    return gaps


###############################################################################
# Scores. A gap is (ds (10, L, 6), reg (1, L, 6), truth (L, 6)).


def boot(per_gap, f):
    """f of the mean over gaps, with its 95 % interval from resampled gaps."""
    rng = np.random.default_rng(BOOT_SEED)
    k = rng.integers(len(per_gap), size=(N_BOOT, len(per_gap)))
    r = np.array([f(per_gap[i].mean(0)) for i in k])
    return {
        "value": f(per_gap.mean(0)),
        "lo": np.quantile(r, 0.025, axis=0),
        "hi": np.quantile(r, 0.975, axis=0),
    }


def ratio(a):
    """First over second entry."""
    return a[0] / a[1]


def errors(ds, reg, truth):
    """Per gap, (6,) errors of the regression, of the DS mean and of a single DS member."""
    mean = ds.mean(0)
    return {
        "reg_mae": np.abs(reg - truth).mean(0),
        "reg_sq": ((reg - truth) ** 2).mean(0),
        "mean_mae": np.abs(mean - truth).mean(0),
        "mean_sq": ((mean - truth) ** 2).mean(0),
        "member_mae": np.abs(ds - truth[None]).mean((0, 1)),
    }


def coverage(members, truths):
    """Percent of hours per variable with the truth strictly inside the members' range; ties broken at random."""
    out = []
    for j in range(6):
        rng = np.random.default_rng(COV_SEED)
        hit = total = 0
        for e, y in zip(members, truths):
            e, y = e[..., j], y[:, j]
            rank = (e < y).sum(0) + np.floor(
                rng.random(y.size) * ((e == y).sum(0) + 1)
            ).astype(int)
            use = (
                np.maximum(e.max(0), y) >= WET
                if j == P
                else np.ones(y.size, bool)
            )
            hit += int(((rank > 0) & (rank < len(e)) & use).sum())
            total += int(use.sum())
        out.append(100.0 * hit / total)
    return np.array(out)


def shuffled(members):
    """Members with each variable permuted independently across members (control for consistency)."""
    rng = np.random.default_rng(SHUF_SEED)
    out = []
    for ds in members:
        s = ds.copy()
        for j in range(6):
            s[..., j] = ds[rng.permutation(len(ds)), :, j]
        out.append(s)
    return out


def physical(x):
    """Temperature, humidity, dewpoint, pressure and wind of (..., 6) values, as (..., 5)."""
    td = data.dewpoint(x[..., T], x[..., RH])
    return np.stack(
        [x[..., T], x[..., RH], td, x[..., PRES], x[..., WIND]], axis=-1
    )


def change_sums(members, truth):
    """Per gap (5, 2, 2): sum of squared 1-hour changes and their count, for members (pooled) and truth."""
    rows = []
    for x in (members, truth[None]):
        d = np.diff(physical(x), axis=1).reshape(-1, 5)
        rows.append(
            np.stack([(d**2).sum(0), np.full(5, float(len(d)))], axis=1)
        )
    return np.stack(rows, axis=1)


def change_ratio(a):
    """Rms 1-hour change relative to the truth for temperature, humidity, dewpoint, pressure, wind."""
    return np.sqrt((a[:, 0, 0] / a[:, 0, 1]) / (a[:, 1, 0] / a[:, 1, 1]))


def geo_change(a):
    """Geometric mean over the five variables of change_ratio."""
    return np.exp(np.mean(np.log(change_ratio(a))))


def clear_or_overcast(x):
    """Hours whose cloud cover, rounded to whole oktas, is 0 or 8."""
    return np.isin(np.rint(np.clip(x[..., CLOUD], 0, 8)), (0, 8))


def heavy_rain(x):
    """Hours with at least HEAVY mm/h of rain."""
    return x[..., P] >= HEAVY


def counts(members, truth, flag):
    """Per gap: flagged hours per member (members divided by their number) and flagged hours of the truth."""
    return [flag(members).sum() / len(members), flag(truth).sum()]


def depression(members):
    """[sum of T - dewpoint over wet hours, number of wet hours], members pooled."""
    x = members.reshape(-1, 6)
    w = x[:, P] >= WET
    return np.array(
        [(x[w, T] - data.dewpoint(x[w, T], x[w, RH])).sum(), w.sum()], float
    )


def wet_q99_ratio(members, truths):
    """99th percentile of rain over wet hours, members pooled divided by the truth."""
    ds = np.concatenate([m[..., P].ravel() for m in members])
    tr = np.concatenate([y[:, P] for y in truths])
    ds, tr = ds[ds >= WET], tr[tr >= WET]
    q = np.quantile
    return float(
        q(ds, 0.99, method="inverted_cdf") / q(tr, 0.99, method="inverted_cdf")
    )


def scores(gaps):
    """Table 2, Figure 2 and the consistency scores of a set, as nested dicts."""
    members = [g[0] for g in gaps]
    regs = [g[1] for g in gaps]
    truths = [g[2] for g in gaps]
    shuf = shuffled(members)
    err = [errors(ds, reg[0], y) for ds, reg, y in gaps]
    e = {k: np.array([x[k] for x in err]) for k in err[0]}
    sets = {"DS": members, "regression": regs}
    ch = {"DS": members, "shuffled": shuf, "regression": regs}
    change = {
        k: np.array([change_sums(m, y) for m, y in zip(v, truths)])
        for k, v in ch.items()
    }
    sky = {
        k: np.array(
            [counts(m, y, clear_or_overcast) for m, y in zip(v, truths)]
        )
        for k, v in sets.items()
    }
    rain = {
        k: np.array([counts(m, y, heavy_rain) for m, y in zip(v, truths)])
        for k, v in sets.items()
    }
    dep = {"truth": [y[None] for y in truths], **ch}
    dep = {k: np.array([depression(m) for m in v]) for k, v in dep.items()}
    return {
        "table2": {
            "regression_mae": e["reg_mae"].mean(0).tolist(),
            "regression_rmse": np.sqrt(e["reg_sq"].mean(0)).tolist(),
            "ds_mean_mae": e["mean_mae"].mean(0).tolist(),
            "ds_mean_rmse": np.sqrt(e["mean_sq"].mean(0)).tolist(),
            "ds_single_mae": e["member_mae"].mean(0).tolist(),
            "coverage": coverage(members, truths).tolist(),
        },
        "fig2a": {
            "ensemble_mean": boot(
                np.stack([e["mean_mae"], e["reg_mae"]], 1), ratio
            ),
            "single_member": boot(
                np.stack([e["member_mae"], e["reg_mae"]], 1), ratio
            ),
        },
        "fig2b": {
            "change": {k: boot(change[k], geo_change) for k in sets},
            "clear_overcast": {k: boot(sky[k], ratio) for k in sets},
            "heavy_rain": {k: boot(rain[k], ratio) for k in sets},
        },
        "consistency": {
            "dewpoint_change": {
                k: boot(change[k], lambda a: change_ratio(a)[2]) for k in ch
            },
            "depression_in_rain": {k: boot(v, ratio) for k, v in dep.items()},
            "wet_q99_ratio": wet_q99_ratio(members, truths),
        },
    }


def fmt(d, j=None):
    """'value [lo, hi]' of a bootstrap result, entry j of each when given."""
    v, lo, hi = d["value"], d["lo"], d["hi"]
    if j is not None:
        v, lo, hi = v[j], lo[j], hi[j]
    return f"{v:.2f} [{lo:.2f}, {hi:.2f}]"


def table(title, header, rows):
    """Markdown section: title, header and rows (lists of strings)."""
    line = "| " + " | ".join(header) + " |"
    body = ["| " + " | ".join(r) + " |" for r in rows]
    sep = "|" + "---|" * len(header)
    return "\n".join([f"## {title}", "", line, sep, *body, ""])


def markdown(res):
    """Readable tables of the scores of one set."""
    names = ("temperature", "humidity", "rain", "pressure", "wind", "cloud")
    t2, f2a, f2b = res["table2"], res["fig2a"], res["fig2b"]
    c = res["consistency"]
    keys = ("regression_mae", "regression_rmse", "ds_mean_mae", "ds_mean_rmse")
    t2_rows = [
        [
            n,
            *(f"{t2[k][j]:.3f}" for k in keys),
            f"{t2['ds_single_mae'][j]:.3f}",
            f"{t2['coverage'][j]:.1f}",
        ]
        for j, n in enumerate(names)
    ]
    head = [
        "variable",
        "regression MAE",
        "regression RMSE",
        "DS mean MAE",
        "DS mean RMSE",
        "DS member MAE",
        "coverage %",
    ]
    a_rows = [
        [n, fmt(f2a["ensemble_mean"], j), fmt(f2a["single_member"], j)]
        for j, n in enumerate(names)
    ]
    b_rows = [
        [label, fmt(f2b[k]["DS"]), fmt(f2b[k]["regression"])]
        for label, k in (
            ("hour-to-hour change", "change"),
            ("clear or overcast hours", "clear_overcast"),
            ("heavy-rain hours", "heavy_rain"),
        )
    ]
    dp, dep = c["dewpoint_change"], c["depression_in_rain"]
    c_rows = [
        [
            "dewpoint change / truth",
            "-",
            fmt(dp["DS"]),
            fmt(dp["shuffled"]),
            fmt(dp["regression"]),
        ],
        [
            "T - dewpoint in rain (K)",
            fmt(dep["truth"]),
            fmt(dep["DS"]),
            fmt(dep["shuffled"]),
            fmt(dep["regression"]),
        ],
    ]
    md = [f"# Gap-fill scores, set {res['set']} ({res['n_gaps']} gaps)", ""]
    md.append(
        table(
            "Table 2: errors averaged over gaps, coverage over hours",
            head,
            t2_rows,
        )
    )
    md.append(
        table(
            "Figure 2a: MAE of DS / MAE of regression, 95 % interval",
            ["variable", "ensemble mean", "single member"],
            a_rows,
        )
    )
    md.append(
        table(
            "Figure 2b: filled / truth, 95 % interval",
            ["check", "DS", "regression"],
            b_rows,
        )
    )
    md.append(
        table(
            "Consistency, 95 % interval",
            ["check", "truth", "DS", "DS, variables shuffled", "regression"],
            c_rows,
        )
    )
    md.append(
        f"Heavy-rain 99th percentile, DS members / truth: "
        f"{c['wet_q99_ratio']:.2f}\n"
    )
    return "\n".join(md)


###############################################################################
# Command line.


def main():
    p = argparse.ArgumentParser(
        description="Fill the gaps of the test set and score them."
    )
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--zips",
        default=os.path.join(HERE, "zips"),
        help="folder of the DWD hourly zips",
    )
    args = p.parse_args()
    # One BLAS thread per process; the worker processes inherit this.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    n = fill_set(SET, args.zips, args.workers)
    res = {"set": SET, "n_gaps": n, **scores(read_gaps(SET))}
    os.makedirs(RESULTS, exist_ok=True)
    stem = os.path.join(RESULTS, f"scores_{SET}")
    with open(stem + ".json", "w") as f:
        json.dump(res, f, indent=1, default=lambda o: np.asarray(o).tolist())
    with open(stem + ".md", "w") as f:
        f.write(markdown(res))
    print(f"RUN_OK {n} gaps", flush=True)


if __name__ == "__main__":
    main()
