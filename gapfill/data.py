r"""
Hourly station data
-------------------

Parse the DWD hourly zips into one pool per variable on a common UTC grid,
read the station coordinates, and convert relative humidity and dewpoint.
"""

import hashlib
import io
import multiprocessing as mp
import os
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")

VARS = ("T", "RH", "P", "PRES", "WIND", "CLOUD")
# variable -> (DWD product code, column name in the product file)
SOURCE = {
    "T": ("TU", "TT_TU"),
    "RH": ("TU", "RF_TU"),
    "P": ("RR", "R1"),
    "PRES": ("P0", "P"),
    "WIND": ("FF", "F"),
    "CLOUD": ("N", "V_N"),
}
START = np.datetime64("2004-01-01T00", "h")
H = 192864  # hours 2004-01-01T00 to 2025-12-31T23 (UTC)
N_TRAIN = 157800  # hours 2004-01-01T00 to 2021-12-31T23

MAGNUS_A, MAGNUS_B = 17.62, 243.12

###############################################################################
# Parsing the DWD product files.


def _stamps(hours):
    """datetime64[h] of DWD MESS_DATUM values (YYYYMMDDHH, UTC)."""
    h = np.round(hours).astype(np.int64)
    year, month = h // 1000000, h // 10000 % 100
    day, hour = h // 100 % 100, h % 100
    months = (year - 1970) * 12 + month - 1
    days = months.astype("datetime64[M]").astype("datetime64[D]")
    days = days + (day - 1).astype("timedelta64[D]")
    return days.astype("datetime64[h]") + hour.astype("timedelta64[h]")


def _yyyymmddhh(t):
    """Integer YYYYMMDDHH of the datetime64[h] `t`; orders like the time."""
    return int(str(t).replace("-", "").replace("T", ""))


def parse_columns(src, columns, start, n_hours):
    """{column: array} of the given columns of the product file in a DWD zip, on the hourly grid from `start`.

    Absent hours and values <= -999 are NaN; hours outside the grid are dropped.
    """
    with zipfile.ZipFile(src) as z:
        name = next(n for n in z.namelist() if n.startswith("produkt_"))
        raw = z.read(name)
    header = [c.strip() for c in raw.split(b"\n", 1)[0].decode().split(";")]
    usecols = [1] + [header.index(c) for c in columns]
    a = np.loadtxt(
        io.BytesIO(raw),
        delimiter=";",
        skiprows=1,
        usecols=usecols,
        dtype=float,
        comments=None,
        ndmin=2,
    )
    stamp = np.round(a[:, 0]).astype(np.int64)
    lo = _yyyymmddhh(start)
    hi = _yyyymmddhh(start + np.timedelta64(n_hours, "h"))
    a = a[(stamp >= lo) & (stamp < hi)]
    pos = (_stamps(a[:, 0]) - start).astype(np.int64)
    if len(np.unique(pos)) != len(pos):
        raise ValueError(f"duplicate hours in {name}")
    out = {}
    for k, column in enumerate(columns):
        vals = np.full(n_hours, np.nan)
        vals[pos] = np.where(a[:, k + 1] <= -999, np.nan, a[:, k + 1])
        out[column] = vals
    return out


def parse_column(src, column, start, n_hours):
    """One column of the product file in a DWD zip on the hourly grid (see `parse_columns`)."""
    return parse_columns(src, [column], start, n_hours)[column]


def _zips(zip_dir, prod):
    """{station_id: path} of the hist zips of product `prod` in `zip_dir`."""
    out = {}
    for f in sorted(os.listdir(zip_dir)):
        m = re.fullmatch(rf"stundenwerte_{prod}_(\d+)_.*_hist\.zip", f)
        if m:
            sid = int(m.group(1))
            if sid in out:
                raise ValueError(f"two {prod} zips for station {sid}")
            out[sid] = os.path.join(zip_dir, f)
    return out


def _read_station(job):
    """float32 columns of one station zip; module-level so that worker processes can run it."""
    src, columns, start, n_hours = job
    cols = parse_columns(src, columns, start, n_hours)
    return {c: v.astype(np.float32) for c, v in cols.items()}


def read_pools(zip_dir, variables=VARS, start=START, n_hours=H, workers=None):
    """{var: (X, sids)} for `variables`; X float32 (n_hours, n) over the stations with a zip in `zip_dir`.

    Each zip is read once for all variables of its product, in `workers` processes.
    """
    workers = workers or os.cpu_count()
    out = {}
    for prod in dict.fromkeys(SOURCE[v][0] for v in variables):
        vs = [v for v in variables if SOURCE[v][0] == prod]
        cols = [SOURCE[v][1] for v in vs]
        zips = _zips(zip_dir, prod)
        sids = np.array(sorted(zips), dtype=int)
        X = {
            v: np.full((n_hours, sids.size), np.nan, dtype=np.float32)
            for v in vs
        }
        jobs = [(zips[sid], cols, start, n_hours) for sid in sids]
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(workers, mp_context=ctx) as ex:
            for j, res in enumerate(ex.map(_read_station, jobs)):
                for v, c in zip(vs, cols):
                    X[v][:, j] = res[c]
        for v in vs:
            if v == "CLOUD":
                # oktas; -1 means the sky was not visible
                X[v][X[v] < 0] = np.nan
            out[v] = (X[v], sids)
        print(f"{prod}: {sids.size} stations", flush=True)
    return {v: out[v] for v in variables}


def _zip_key(zip_dir):
    """Hash of the names and sizes of the zips in `zip_dir`, to detect a stale cache."""
    names = sorted(f for f in os.listdir(zip_dir) if f.endswith(".zip"))
    text = "|".join(
        f"{f}:{os.path.getsize(os.path.join(zip_dir, f))}" for f in names
    )
    return hashlib.sha256(text.encode()).hexdigest()


def load_pools(zip_dir, cache=os.path.join(OUT, "pools.npz")):
    """{var: (X, sids)} of all six variables on the 2004-2025 hourly grid, cached at `cache`."""
    key = _zip_key(zip_dir)
    if os.path.exists(cache):
        with np.load(cache) as z:
            if str(z["key"]) == key:
                return {v: (z[f"X_{v}"], z[f"sids_{v}"]) for v in VARS}
    pools = read_pools(zip_dir)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    arrays = {f"X_{v}": X for v, (X, _) in pools.items()}
    arrays.update({f"sids_{v}": s for v, (_, s) in pools.items()})
    np.savez(cache, key=key, **arrays)
    return pools


def coords(zip_dir):
    """{station_id: (lat, lon)} from the last row of the Metadaten_Geographie file of each TU zip."""
    out = {}
    for sid, path in _zips(zip_dir, "TU").items():
        with zipfile.ZipFile(path) as z:
            name = next(
                n for n in z.namelist() if n.startswith("Metadaten_Geographie")
            )
            text = z.read(name).decode("latin-1")
        rows = [r for r in text.splitlines()[1:] if r.strip()]
        fields = rows[-1].split(";")
        out[sid] = (float(fields[2]), float(fields[3]))
    return out


###############################################################################
# Magnus dewpoint (degC) from temperature (degC) and relative humidity (%).


def dewpoint(T, RH):
    """Dewpoint (degC) from temperature `T` (degC) and relative humidity `RH` (%); RH is clipped to [1, 100]."""
    T = np.asarray(T, dtype=np.float64)
    g = np.log(np.clip(RH, 1, 100) / 100) + MAGNUS_A * T / (MAGNUS_B + T)
    return MAGNUS_B * g / (MAGNUS_A - g)


def rh_from_dewpoint(T, Td):
    """Relative humidity (%) from temperature and dewpoint (degC); the dewpoint is capped at T."""
    T = np.asarray(T, dtype=np.float64)
    Td = np.minimum(Td, T)
    return 100 * np.exp(
        MAGNUS_A * Td / (MAGNUS_B + Td) - MAGNUS_A * T / (MAGNUS_B + T)
    )
