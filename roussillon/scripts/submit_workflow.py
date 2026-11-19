"""Check prerequisites and submit the pilot or the 100-model ensemble to SLURM.

Use ``run.sh`` instead of calling this directly. No simulation runs on the
submission host; it only checks the runtime/input and calls ``sbatch``.

pilot     6 single-layer jobs (3 seeds x RAW/INV1) + 1 dependent scoring job.
ensemble  2 jobs (seed 0, both strategies) -> if both succeed within 60 min,
          the other 98 -> 1 dependent analysis + plotting job.
"""

import argparse
import datetime
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from common import OUTPUT_ROOT, ROOT, default_archive, load, options, runtime, science_config, sha

# Peak RSS of one full volume is ~1.2 GiB. Memory is requested per CPU
# (--mem-per-cpu) because some sites, e.g. EVE, reject plain --mem.
SIM_MEM_PER_CPU = "1G"  # simulations: x threads (28 -> 28 GB)
SERIAL_MEM_PER_CPU = "8G"  # 1-core scoring / analysis jobs
JOB_TIME = "01:30:00"


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("stage", choices=["pilot", "ensemble"])
    p.add_argument("--archive", type=Path, default=os.environ.get("ARCHIVE"))
    p.add_argument(
        "--pilot", type=Path, help="GO pilot batch to use; default: newest compatible GO pilot"
    )
    p.add_argument("--threads", type=int, default=28, help="CPU cores = DS threads per model")
    p.add_argument("--concurrency", type=int, default=8, help="Max simultaneous models")
    p.add_argument(
        "--sbatch-args",
        default=os.environ.get("SBATCH_ARGS", ""),
        help="Site account/partition/QoS flags as one quoted string (default: $SBATCH_ARGS)",
    )
    p.add_argument(
        "--check-only", action="store_true", help="Validate prerequisites; submit nothing"
    )
    a = p.parse_args()
    if a.threads < 1 or a.concurrency < 1:
        p.error("threads/concurrency must be positive")
    if not a.archive:
        a.archive = default_archive()
        if a.archive is None:
            p.error("Supply --archive PATH or export ARCHIVE with the original Zenodo ZIP")
    a.archive = a.archive.resolve()
    if not shutil.which("sbatch"):
        p.error("SLURM sbatch is required on the submission host")
    return p, a


def find_pilot(a, software):
    """Return a completed GO pilot made with the same versions, threads and input."""
    candidates = [a.pilot] if a.pilot else sorted(OUTPUT_ROOT.glob("pilot_*"), reverse=True)
    archive_md5 = sha(a.archive, "md5")
    for candidate in candidates:
        f = candidate / "pilot_metrics.json"
        if not f.is_file():
            continue
        r = json.loads(f.read_text())
        if (
            r.get("decision") == "GO"
            and r.get("threads") == a.threads
            and r.get("gstools") == software["gstools"]
            and r.get("gstools_core") == software["gstools_core"]
            and r.get("archive_md5") == archive_md5
        ):
            return candidate.resolve()
    return None


def main():
    p, a = parse_args()
    software = runtime()
    h = load()
    options(h, a.archive, science_config(), a.threads)  # checks archive MD5
    if not software["matches_expected_versions"]:
        print(
            f"WARNING: found gstools {software['gstools']} / gstools_core "
            f"{software['gstools_core']}; the published results used gstools "
            f"{software['expected_versions']['gstools']} / gstools_core "
            f"{software['expected_versions']['gstools_core']}. Results may differ.",
            file=sys.stderr,
        )
    pilot = None
    if a.stage == "ensemble":
        pilot = find_pilot(a, software)
        if pilot is None:
            p.error(
                "No compatible completed GO pilot found. Run './run.sh pilot' and wait "
                "for its scoring job ('./run.sh status') first."
            )
    if a.check_only:
        print(
            json.dumps(
                {
                    "status": "PREFLIGHT_PASS_NO_SUBMISSION",
                    "stage": a.stage,
                    "threads": a.threads,
                    "archive": str(a.archive),
                    "pilot": str(pilot),
                    "python": sys.executable,
                    "gstools": software["gstools"],
                    "gstools_core": software["gstools_core"],
                    "sbatch_args": a.sbatch_args,
                },
                indent=2,
            )
        )
        return

    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    batch = OUTPUT_ROOT / f"{a.stage}_{stamp}"
    (batch / "logs").mkdir(parents=True, exist_ok=False)
    (batch / "runs").mkdir()
    env = os.environ.copy()
    env.update(
        BUNDLE_ROOT=str(ROOT),
        PYTHON_EXEC=sys.executable,
        ARCHIVE=str(a.archive),
        BATCH_ROOT=str(batch),
        THREADS=str(a.threads),
    )
    manifest = {
        "stage": a.stage,
        "threads": a.threads,
        "concurrency": a.concurrency,
        "pilot": str(pilot),
        "runtime": software,
        "archive": str(a.archive),
        "sbatch_args": a.sbatch_args,
        "pythonpath": env.get("PYTHONPATH", ""),
        "jobs": [],
        "status": "SUBMITTING",
    }

    def save():
        (batch / "submission.json").write_text(json.dumps(manifest, indent=2) + "\n")

    def submit(stage, array=None, dependency=None):
        env["STAGE"] = stage
        log = "%x-%A_%a" if array else "%x-%j"
        cmd = [
            "sbatch",
            *shlex.split(a.sbatch_args),
            "--parsable",
            "--nodes=1",
            "--ntasks=1",
            f"--cpus-per-task={a.threads if array else 1}",
            f"--mem-per-cpu={SIM_MEM_PER_CPU if array else SERIAL_MEM_PER_CPU}",
            f"--time={JOB_TIME}",
            "--no-requeue",
            "--export=ALL",
            f"--job-name=hess-{stage}",
            f"--output={batch / 'logs' / log}.out",
            f"--error={batch / 'logs' / log}.err",
        ]
        if array:
            cmd.append(f"--array={array}")
        if dependency:
            cmd.append(f"--dependency=afterok:{dependency}")
        cmd.append(str(ROOT / "slurm/workflow_task.sh"))
        job = subprocess.check_output(cmd, env=env, text=True).strip().split(";")[0]
        manifest["jobs"].append({"stage": stage, "job_id": job, "command": cmd})
        save()
        return job

    save()
    try:
        if a.stage == "pilot":
            sims = submit("pilot", f"0-5%{a.concurrency}")
            submit("score", dependency=sims)
        else:
            first = submit("ensemble", "0-1%2")
            rest = submit("ensemble", f"2-99%{a.concurrency}", first)
            submit("analyze", dependency=f"{first}:{rest}")
        manifest["status"] = "SUBMITTED_NOT_COMPLETE"
        save()
    except Exception:
        manifest["status"] = "SUBMISSION_PARTIAL_OR_FAILED"
        save()
        raise
    print("Submitted; outputs:", batch)
    for job in manifest["jobs"]:
        print(f"  {job['stage']:<9} job {job['job_id']}")
    print("Follow progress with:  ./run.sh status")


if __name__ == "__main__":
    main()
