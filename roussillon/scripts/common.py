"""Shared helpers: load the frozen scientific helper and report the runtime.

Every other script imports from here. Nothing in this module runs a simulation.
"""

import hashlib
import importlib.machinery
import importlib.util
import json
import sys
from pathlib import Path

#: Root of the reproducibility package (the folder containing ``run.sh``).
ROOT = Path(__file__).resolve().parents[1]
#: All generated batches, logs and figures are written below this folder.
OUTPUT_ROOT = (ROOT / "output").resolve()

#: Grid of the published Roussillon simulation grid, (z, y, x).
GRID_SHAPE = (110, 504, 407)
N_LAYERS = GRID_SHAPE[0]
N_FACIES = 6
INACTIVE = 255
N_SEEDS = 50
STRATEGIES = ("with_vertical_sampling", "without_vertical_sampling")

#: MD5 of the published Zenodo archive (doi:10.5281/zenodo.4110278).
ARCHIVE_MD5 = "4d598a59c64bf5eb28362987dceba432"
#: Package versions used for the published results.
EXPECTED_VERSIONS = {"gstools": "2.0.0", "gstools_core": "1.4.0"}


def seed_for(index: int) -> int:
    """Return the DS seed of ensemble member ``index`` (0..49)."""
    return 202010 + 1000000 * index


def sha(path, algorithm="sha256"):
    """Hex digest of a file, read in 1 MiB chunks."""
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def science_config() -> dict:
    """Frozen scientific DS settings."""
    return json.loads((ROOT / "config/science.json").read_text())


def load():
    """Import the frozen helper ``vendor/roussillon_hess_tools.inc``."""
    path = ROOT / "vendor/roussillon_hess_tools.inc"
    loader = importlib.machinery.SourceFileLoader("frozen_roussillon_helper", str(path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    helper = importlib.util.module_from_spec(spec)
    sys.modules[loader.name] = helper
    loader.exec_module(helper)
    return helper


def runtime() -> dict:
    """Versions of the imported GSTools and GSTools-Core.

    ``matches_expected_versions`` is False when they differ from the versions
    used for the published results; the workflow still runs, but warns.
    """
    import gstools
    import gstools_core

    found = {"gstools": gstools.__version__, "gstools_core": gstools_core.__version__}
    return {
        **found,
        "mps_api_version": gstools_core.mps_api_version(),
        "expected_versions": EXPECTED_VERSIONS,
        "matches_expected_versions": found == EXPECTED_VERSIONS,
        "python_executable": sys.executable,
    }


def options(helper, archive, config, threads):
    """Build the helper's argument namespace with the frozen DS settings.

    ``threads`` only affects simulation (``simulate_layer``); data loading,
    validation and analysis do not use it.
    """
    if sha(archive, "md5") != ARCHIVE_MD5:
        raise RuntimeError("Published archive checksum mismatch")
    args = helper.build_parser().parse_args(
        ["full", "--archive", str(Path(archive).resolve()), "--no-download", "--z-origin", "-201"]
    )
    for key in [
        "threshold",
        "scan_fraction",
        "path",
        "facies_neighbors",
        "trend_neighbors",
        "max_radius",
        "cond_weight",
        "boundary",
        "rotation_map",
        "clip_trend",
        "vertical_facies",
        "vertical_sample_rate",
        "max_successive_layers",
        "min_vertical_samples_per_facies",
        "z_origin",
        "active_mask",
    ]:
        setattr(args, key, config[key])
    args.num_threads = threads
    args.record_timing = True
    return args


def default_archive() -> Path | None:
    """The published input ZIP shipped with the package, if present."""
    candidate = ROOT / "input_data/roussillon_mps_2020_dallalba.zip"
    return candidate if candidate.is_file() else None
