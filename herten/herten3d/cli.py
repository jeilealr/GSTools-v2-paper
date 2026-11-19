"""Herten 3D example: python -m herten3d.cli <command> --help (normally called through run.sh)."""

import argparse
import json
import sys

import numpy as np

from . import analysis, figures, paths
from .simulate import load_field, passed_runs, run
from .util import read_json, software_versions

EXPECTED_VERSIONS = {"gstools": "2.0.0", "gstools_core": "1.4.0"}


def cmd_check(args):
    """Report versions and run a tiny 3D simulation with 1 and N threads."""
    import gstools as gs

    found = software_versions()
    print(json.dumps(found, indent=1))
    for k, v in EXPECTED_VERSIONS.items():
        if found[k] != v:
            print(f"WARNING: {k} {found[k]} found; the published results used {v}.", file=sys.stderr)
    rng = np.random.default_rng(0)
    gx, gy, gz = np.meshgrid(*[np.arange(24)] * 3, indexing="ij")
    ti = (np.sin(gx / 3) + np.cos(gy / 4) + np.sin(gz / 2.5) + 0.3 * rng.standard_normal(gx.shape)) > 0
    model = gs.MPSModel(gs.TrainingImage(ti.astype(float), categorical=True, n_neighbors=8),
                        scan_fraction=0.01, threshold=0.0, boundary="partial", post_processing=0)
    grid = [np.arange(16, dtype=float)] * 3
    fields = [gs.DirectSampling(model)(grid, seed=1, num_threads=n, post_process=False, store=False)
              for n in (1, args.threads)]
    same = bool(np.array_equal(*fields))
    print(f"3D smoke test: identical with 1 and {args.threads} threads: {same}")
    data_ok = paths.sim_unc_path(paths.TI_ID).is_file()
    print(f"input data in {paths.DATA}: {'found' if data_ok else 'MISSING (run ./run.sh download)'}")
    return 0 if same and data_ok else 1


def cmd_prepare(args):
    cfg = read_json(paths.CONFIG)
    analysis.prepare()
    if args.big:
        analysis.prepare_big(cfg["validation"]["tile_shape"][:2])
    return 0


def cmd_run(args):
    cfg = read_json(paths.CONFIG)
    case = cfg["cases"][args.case]
    seeds = args.seed or case["seeds"]
    threads = args.threads or case["threads"]
    for seed in seeds:
        if (paths.RUNS / args.case / f"{args.case}-s{seed}" / "field.npy").exists():
            print(f"{args.case}-s{seed}: exists, skipped")
            continue
        m = run(cfg, args.case, seed, threads)
        r = m["resources"]
        print(f"{m['run_id']}: {m['status']}, {r['walltime_s'] / 3600:.2f} h, "
              f"peak RSS {r['peak_rss_gib']:.1f} GiB, {threads} threads", flush=True)
    return 0


def cmd_validate(args):
    cfg = read_json(paths.CONFIG)
    analysis.validate(cfg, args.case)
    if args.case == "big":
        analysis.compare_big(cfg)
    return 0


def cmd_figures(args):
    cfg = read_json(paths.CONFIG)
    out = paths.RESULTS / "figures"
    tile = cfg["validation"]["tile_shape"][:2]
    hold = analysis.holdout_summaries()
    pub = analysis.published_connectivity()
    ti = np.load(paths.TI_FILE)
    ti_summ = read_json(paths.TI_METRICS)
    run_dirs = passed_runs(args.case)
    if not run_dirs:
        raise SystemExit(f"no finished runs for case '{args.case}'")
    # Show the realization with the lowest summed discrepancy to the holdout (from 'validate').
    val_file = paths.RESULTS / f"{args.case}_validation.json"
    best = read_json(val_file)["best_realization"] if val_file.exists() else run_dirs[0].name
    run_dirs = sorted(run_dirs, key=lambda d: d.name != best)
    display = load_field(run_dirs[0])
    print(f"realization shown: {run_dirs[0].name}")
    if args.case != "big":
        figures.figure_ti_vs_ds_blocks(ti, display, out / f"{args.case}_ti_vs_ds")
        figures.figure_ti_vs_sg(ti, display, out / f"{args.case}_ti_vs_ds_slices", "DS realization")
        tiles = [t for d in run_dirs for t in analysis.tile_summaries(load_field(d), d, tile)]
        ds_label = f"GSTools DS ({{n}} tiles from {len(run_dirs)} realizations)"
        figures.figure_checks(ti_summ, tiles, hold, pub, out / f"{args.case}_checks", labels={"DS": ds_label})
    else:
        big = np.load(paths.SIM_BIG_DIR / "sim_big.npy")
        seed = read_json(run_dirs[0] / "manifest.json")["seed"]
        figures.figure_big_sections(big, display, out / "big_sections",
                                    ("Published sim-big", f"GSTools DS, seed {seed}"))
        figures.figure_big_blocks(ti, big, display, out / "big_blocks", "GSTools DS realization")
        seeds = [read_json(d / "manifest.json")["seed"] for d in run_dirs[:3]]
        figures.figure_big_ensemble(big, [load_field(d) for d in run_dirs[:3]],
                                    [f"GSTools DS\nseed {s}" for s in seeds], out / "big_ensemble")
        ds_tiles = [t for d in run_dirs for t in analysis.tile_summaries(load_field(d), d, tile)]
        big_tiles = analysis.tile_summaries(big, paths.SIM_BIG_DIR, tile)
        figures.figure_checks(ti_summ, ds_tiles, hold, pub, out / "big_checks", big_summ=big_tiles,
                              labels={"DS": f"GSTools DS ({{n}} tiles from {len(run_dirs)} realizations)"})
        ds_full = [read_json(d / "full_metrics.json") for d in run_dirs]
        figures.figure_checks(read_json(paths.SIM_BIG_DIR / "full_metrics.json"), ds_full, hold, pub,
                              out / "big_checks_full",
                              labels={"TI": "Published large realization (whole domain)",
                                      "DS": "GSTools DS ({n} realizations, whole domain)"})
    print(f"figures written to {out}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="herten3d", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("check", help="software versions, input data and a 3D smoke test")
    p.add_argument("--threads", type=int, default=4)
    p.set_defaults(func=cmd_check)
    p = sub.add_parser("prepare", help="training image and holdout statistics")
    p.add_argument("--big", action="store_true", help="also the authors' sim-big (for case 'big')")
    p.set_defaults(func=cmd_prepare)
    cases = ["quick", "big"]
    p = sub.add_parser("run", help="simulate the realizations of a case")
    p.add_argument("case", choices=cases)
    p.add_argument("--seed", type=int, nargs="+", help="default: the seeds of the case")
    p.add_argument("--threads", type=int, help="Rust threads (default: from the config)")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("validate", help="compare a case with the holdout (and sim-big for 'big')")
    p.add_argument("case", choices=cases)
    p.set_defaults(func=cmd_validate)
    p = sub.add_parser("figures", help="figures of a case")
    p.add_argument("case", choices=cases)
    p.set_defaults(func=cmd_figures)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
