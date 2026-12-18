r"""
Gap-fill method
---------------

Fill a station outage from its neighbours: a regression interpolation of T,
dewpoint, pressure and wind, the paper baseline built on it, and Direct
Sampling of the regression residuals together with rain and cloud.
"""

import warnings

import data
import numpy as np

import gstools as gs

# Missing hours are NaN in the training image; gs.mps treats them as undefined.
warnings.filterwarnings(
    "ignore", message=".*contains NaN cell", category=UserWarning
)

N_REAL = 10  # Direct Sampling members per gap
K_NB, K_MIN = 8, 4  # nearest stations per variable, fewest accepted
N_OWN, N_NB = (
    6,
    4,
)  # neighbours used by the own and the neighbour-mean channels
CONTEXT = 48  # hours of context on each side of a gap
MAX_RADIUS, SCAN_FRACTION = 24, 0.3
W_PRES = 4.0  # weight of the pressure residual in the pattern distance
PP_FACTOR = 0.5  # post-processing factor
REGRESSED = ("T", "RH", "PRES", "WIND")  # variables with a regression fit
EARTH_RADIUS_KM = 6371.0088

###############################################################################
# Stations, neighbours and dewpoint.


def with_dewpoint(pools):
    """`pools` with the RH pool replaced by the dewpoint (degC) of the stations that have both T and RH."""
    (XT, sT), (XR, sR) = pools["T"], pools["RH"]
    common = np.intersect1d(sT, sR)
    jT = [np.flatnonzero(sT == s)[0] for s in common]
    jR = [np.flatnonzero(sR == s)[0] for s in common]
    T, RH = XT[:, jT].astype(np.float64), XR[:, jR].astype(np.float64)
    td = data.dewpoint(T, RH).astype(np.float32)
    return {**pools, "RH": (td, common)}


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance (km) between a point and points, all in degrees."""
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    a = (
        np.sin((p2 - p1) / 2) ** 2
        + np.cos(p1) * np.cos(p2) * np.sin(np.deg2rad(lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def neighbours(pool, sid, hours, coords, k=K_NB, k_min=K_MIN):
    """Pool columns of the `k` stations nearest to `sid` that are finite at all `hours`; ValueError below `k_min`."""
    X, sids = pool
    ok = np.isfinite(X[hours]).all(axis=0) & (sids != sid)
    cand = np.flatnonzero(ok)
    lat, lon = coords[sid]
    c = np.array([coords[s] for s in sids[cand]]).reshape(-1, 2)
    d = haversine_km(lat, lon, c[:, 0], c[:, 1])
    cand = cand[np.argsort(d, kind="stable")[:k]]
    if len(cand) < k_min:
        raise ValueError(f"station {sid}: {len(cand)} neighbours < {k_min}")
    return cand


def _nb_mean(X, cols):
    """Mean over the finite columns `cols` of X at each hour (NaN where none is finite)."""
    x = X[:, cols].astype(np.float64)
    ok = np.isfinite(x)
    cnt = ok.sum(axis=1)
    return np.where(
        cnt > 0, np.where(ok, x, 0.0).sum(axis=1) / np.maximum(cnt, 1), np.nan
    )


###############################################################################
# Climatology and the regression interpolation.


def _key(H):
    """Month x hour-of-day cell (0 to 287) of each of the first `H` hours of the grid."""
    t = data.START + np.arange(H).astype("timedelta64[h]")
    month = t.astype("datetime64[M]").astype(int) % 12
    hour = (t - t.astype("datetime64[D]")).astype("timedelta64[h]").astype(int)
    return month * 24 + hour


def _clim(x, n_train, key):
    """Mean of `x` per month x hour cell over the training hours, on the whole grid."""
    ok = np.isfinite(x[:n_train])
    k = key[:n_train][ok]
    cnt = np.bincount(k, minlength=288)
    tab = np.bincount(k, weights=x[:n_train][ok], minlength=288) / np.maximum(
        cnt, 1
    )
    return np.where(cnt > 0, tab, np.nan)[key]


def _anomaly(X, n_train, key):
    """Mean over the finite columns of X of each column's anomaly from its own climatology."""
    a = np.stack(
        [
            X[:, j].astype(np.float64)
            - _clim(X[:, j].astype(np.float64), n_train, key)
            for j in range(X.shape[1])
        ],
        axis=1,
    )
    ok = np.isfinite(a)
    return np.where(
        ok.any(axis=1),
        np.where(ok, a, 0.0).sum(axis=1) / np.maximum(ok.sum(axis=1), 1),
        np.nan,
    )


def _fit_parts(x_own, X_nb, n_train):
    """(clim, anom, beta): climatology of `x_own`, neighbour anomaly and the training OLS slope of own on it."""
    key = _key(len(x_own))
    own = np.asarray(x_own, dtype=np.float64)
    clim = _clim(own, n_train, key)
    anom = _anomaly(X_nb, n_train, key)
    ok = (
        np.isfinite(anom[:n_train])
        & np.isfinite(own[:n_train])
        & np.isfinite(clim[:n_train])
    )
    xc = anom[:n_train][ok] - anom[:n_train][ok].mean()
    dev = (own - clim)[:n_train][ok]
    yc = dev - dev.mean()
    if not xc @ xc > 0:
        raise ValueError("degenerate regression slope")
    return clim, anom, float(xc @ yc / (xc @ xc))


def regression(x_own, X_nb, n_train):
    """(fit, clim, beta): `clim + beta * anom` on the whole grid, fitted on the first `n_train` hours."""
    clim, anom, beta = _fit_parts(x_own, X_nb, n_train)
    return clim + beta * anom, clim, beta


###############################################################################
# Event series and the paper baseline.


def _view(event, pools, coords):
    """Own series, neighbour mean and neighbour columns of an event (float64, full grid) and its fill domain."""
    s, L, sid = int(event["start"]), int(event["length"]), int(event["sid"])
    H = pools["T"][0].shape[0]
    hours = np.arange(max(0, s - CONTEXT), min(H, s + L + CONTEXT))
    own, nbm, nbx = {}, {}, {}
    for var in data.VARS:
        X, sids = pools[var]
        own[var] = X[:, int(np.flatnonzero(sids == sid)[0])].astype(np.float64)
        cols = neighbours(pools[var], sid, hours, coords)
        nbx[var], nbm[var] = X[:, cols], _nb_mean(X, cols)
    lo, hi = int(hours[0]), int(hours[-1]) + 1
    return dict(
        own=own,
        nbm=nbm,
        nbx=nbx,
        s=s,
        L=L,
        lo=lo,
        hi=hi,
        g=slice(s - lo, s - lo + L),
    )


def baseline(event, pools, coords, n_train=data.N_TRAIN):
    """Paper baseline (L, 6): regression shifted linearly across the gap; rain and cloud from the neighbours' mean."""
    v = _view(event, pools, coords)
    s, L = v["s"], v["L"]
    hours = np.arange(s, s + L)
    frac = np.arange(1, L + 1) / (L + 1)
    out = np.empty((L, len(data.VARS)))
    for j, var in enumerate(data.VARS):
        if var == "P":
            f = np.clip(v["nbm"][var][hours], 0.0, np.inf)
        elif var == "CLOUD":
            f = np.clip(v["nbm"][var][hours], 0.0, 8.0)
        else:
            own = v["own"][var]
            clim, anom, beta = _fit_parts(own, v["nbx"][var], n_train)
            res = own - clim - beta * anom
            rl, rr = res[s - 1], res[s + L]
            f = clim[hours] + beta * anom[hours] + rl + (rr - rl) * frac
            if var == "WIND":
                f = np.clip(f, 0.0, np.inf)
        if not np.isfinite(f).all():
            raise ValueError(f"{var}: regression fill is not finite")
        out[:, j] = f
    out[:, 1] = data.rh_from_dewpoint(out[:, 0], out[:, 1])
    return out


###############################################################################
# Rank scaling for the Direct Sampling channels.


def rank_table(x_train):
    """(u, mid): sorted distinct finite training values and their mid-ranks in (0, 1)."""
    x = np.asarray(x_train, dtype=np.float64)
    u, cnt = np.unique(x[np.isfinite(x)], return_counts=True)
    return u, (np.cumsum(cnt) - 0.5 * cnt) / cnt.sum()


def to_rank(x, u, mid):
    """Mid-rank of each value of `x` by linear interpolation in the table; NaN is kept."""
    return np.where(np.isnan(x), np.nan, np.interp(x, u, mid))


def from_rank(r, u, mid):
    """Training value of each mid-rank `r`; every `r` must be an entry of the table."""
    i = np.minimum(np.searchsorted(mid, r), len(mid) - 1)
    if not (mid[i] == r).all():
        raise ValueError("rank not in the training rank table")
    return u[i]


###############################################################################
# Direct Sampling fill.


def fill(event, pools, coords, seed, n_train=data.N_TRAIN):
    """Direct Sampling members (N_REAL, L, 6) of an event; `pools` must come from `with_dewpoint`."""
    v = _view(event, pools, coords)
    s, L, lo, hi, g = v["s"], v["L"], v["lo"], v["hi"], v["g"]
    fits, chans = (
        {},
        [],
    )  # chans: (channel, series, n_neighbors, weight, variable)
    for var in data.VARS:
        own = v["own"][var]
        if var in REGRESSED:
            fits[var] = regression(own, v["nbx"][var], n_train)[0]
            key = "r" + var
            chans.append(
                (
                    key,
                    own - fits[var],
                    N_OWN,
                    W_PRES if key == "rPRES" else 1.0,
                    var,
                )
            )
        else:
            chans.append((var, own, N_OWN, 1.0, var))
    chans += [
        ("n" + var, v["nbm"][var], N_NB, 1.0, None) for var in ("P", "CLOUD")
    ]

    tabs = {key: rank_table(x[:n_train]) for key, x, _, _, _ in chans}
    ranked = [
        (key, to_rank(x, *tabs[key]), nn, w, var)
        for key, x, nn, w, var in chans
    ]
    ti = gs.mps.TrainingImage(
        [
            gs.mps.Variable(
                key,
                x[:n_train],
                categorical=False,
                distance="l1",
                weight=w,
                n_neighbors=nn,
                max_radius=MAX_RADIUS,
                normalization="range",
                distance_power=2.0,
                cond_weight=1.0,
            )
            for key, x, nn, w, _ in ranked
        ]
    )
    model = gs.mps.MPSModel(
        ti,
        scan_fraction=SCAN_FRACTION,
        threshold=None,
        scan_path="random",
        boundary="strict",
        post_processing=1,
        post_processing_factor=PP_FACTOR,
    )

    # Known values are the context; the gap of the own channels is unknown.
    pos = (np.arange(hi - lo, dtype=float),)
    cond = {key: x[lo:hi].copy() for key, x, _, _, _ in ranked}
    for key, _, _, _, var in ranked:
        if var is not None:
            cond[key][g] = np.nan

    seeds = np.random.default_rng(seed).integers(1 << 30, size=N_REAL)
    runs = []
    for r in range(N_REAL):
        sim = gs.mps.DirectSampling(model, seed=int(seeds[r]))
        sim.set_condition(pos, cond)
        runs.append(sim(pos, mesh_type="structured", path="random"))

    keys = {var: key for key, _, _, _, var in ranked if var is not None}
    out = np.empty((N_REAL, L, len(data.VARS)))
    for j, var in enumerate(data.VARS):
        x = np.stack([run[keys[var]][g] for run in runs])
        x = from_rank(x, *tabs[keys[var]])
        if var in fits:
            x = fits[var][s : s + L] + x
        if var == "WIND":
            x = np.clip(x, 0.0, np.inf)
        out[..., j] = x
    out[..., 1] = data.rh_from_dewpoint(out[..., 0], out[..., 1])
    if not np.isfinite(out).all():
        raise ValueError("DS fill returned non-finite values")
    return out
