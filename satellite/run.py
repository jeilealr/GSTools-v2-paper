r"""
Downscaling of the five test scenes
-----------------------------------

Each 480 x 480 target tile is downscaled in 16 windows of 120 x 120 pixels,
three realizations each. The windows are stored in out/img<k>/ and stitched
by `stitch`. Windows whose file exists are skipped.

    python run.py --data land2sent --workers 4
"""

import argparse
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import data
import method
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
SEEDS = (1, 2, 3)  # realizations; the seed of a window is 100 s + j
THREADS = 2  # threads of one simulation

###############################################################################
# One window. Each worker process keeps the scene it works on.

_STATE = {}


def _scene(k, data_dir):
    """Scene `k` of the worker, read once."""
    if _STATE.get("key") != (k, data_dir):
        _STATE["key"] = (k, data_dir)
        _STATE["scene"] = data.load(k, data_dir)
    return _STATE["scene"]


def _simulate(job):
    """Downscale one window and save its four bands; returns the file path."""
    k, s, j, data_dir, path = job
    _, tg_ls, ti_s2, ti_ls = _scene(k, data_dir)
    ls, _ = method.window(j)
    res = method.downscale(
        ti_s2, ti_ls, tg_ls[(slice(None),) + ls], 100 * s + j, THREADS
    )
    np.savez(path + ".part.npz", **dict(zip(method.ORDER, res)))
    os.replace(path + ".part.npz", path)  # no partial file on interruption
    return path


def path_of(k, s, j):
    """File of window `j` of realization `s` of scene `k`."""
    return os.path.join(OUT, f"img{k}", f"s{s}_w{j}.npz")


def stitch(k, s):
    """Stored windows of realization `s` of scene `k` as (4, 480, 480)."""
    g = np.zeros((4, 480, 480))
    for j in range(16):
        _, fine = method.window(j)
        with np.load(path_of(k, s, j)) as z:
            for i, b in enumerate(method.ORDER):
                g[(i,) + fine] = z[b]
    return g


###############################################################################
# All scenes, realizations and windows in a process pool.


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--data", default=data.DATA_DIR)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    jobs = []
    for k in sorted(data.scenes()):
        os.makedirs(os.path.join(OUT, f"img{k}"), exist_ok=True)
        for j in range(16):
            for s in SEEDS:
                path = path_of(k, s, j)
                if not os.path.exists(path):
                    jobs.append((k, s, j, args.data, path))
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(args.workers, mp_context=ctx) as ex:
        futures = [ex.submit(_simulate, job) for job in jobs]
        for done, fut in enumerate(as_completed(futures), start=1):
            print(f"{fut.result()} ({done}/{len(jobs)})", flush=True)


if __name__ == "__main__":
    main()
