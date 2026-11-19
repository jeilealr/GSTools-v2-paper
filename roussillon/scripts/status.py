"""Summarise one batch: SLURM job states, finished runs and the pilot decision.

Read-only. Defaults to the newest batch under ``output/``.
"""

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

from common import OUTPUT_ROOT


def newest_batch():
    batches = [p for p in OUTPUT_ROOT.glob("*_*") if (p / "submission.json").is_file()]
    return max(batches, key=lambda p: p.stat().st_mtime) if batches else None


def slurm_states(job_ids):
    """Count task states per job via sacct (empty if sacct is unavailable)."""
    states = {}
    for job in job_ids:
        try:
            out = subprocess.run(
                ["sacct", "-n", "-X", "-P", "-j", job, "--format=JobID,State"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        except (OSError, subprocess.CalledProcessError):
            continue
        states[job] = Counter(line.split("|")[1].split()[0] for line in out.splitlines() if line)
    return states


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch", nargs="?", type=Path, help="Batch folder (default: newest)")
    a = p.parse_args()
    batch = (a.batch or newest_batch() or OUTPUT_ROOT).resolve()
    manifest_path = batch / "submission.json"
    if not manifest_path.is_file():
        raise SystemExit(f"No submitted batch found under {OUTPUT_ROOT}")
    manifest = json.loads(manifest_path.read_text())

    print(f"Batch    {batch}")
    print(f"Stage    {manifest['stage']}  ({manifest['threads']} threads/model)")
    states = slurm_states([j["job_id"] for j in manifest["jobs"]])
    for job in manifest["jobs"]:
        counts = states.get(job["job_id"], {})
        text = ", ".join(f"{n} {s}" for s, n in sorted(counts.items())) or "unknown"
        print(f"  {job['stage']:<9} {job['job_id']:<10} {text}")

    ok, failed, slowest = 0, [], 0.0
    for rec_path in sorted((batch / "runs").glob("*/record.json")):
        rec = json.loads(rec_path.read_text())
        if rec.get("success"):
            ok += 1
            slowest = max(slowest, rec.get("elapsed_seconds_end_to_end", 0.0))
        else:
            failed.append(f"{rec_path.parent.name}: {rec.get('error', 'unknown error')}")
    expected = 6 if manifest["stage"] == "pilot" else 100
    print(f"Runs     {ok}/{expected} succeeded, {len(failed)} failed", end="")
    print(f", slowest {slowest / 60:.1f} min" if ok else "")
    for line in failed:
        print(f"  FAILED {line}")

    metrics = batch / "pilot_metrics.json"
    if metrics.is_file():
        r = json.loads(metrics.read_text())
        print(
            f"Pilot    {r['decision']}  (INV1 mean {r['inv1_mean_orientation']:+.4f}, "
            f"RAW mean {r['raw_mean_orientation']:+.4f}, "
            f"{r['positive_inv1_seeds']}/3 INV1 seeds positive)"
        )
        if r["decision"] == "GO":
            print("Next     ./run.sh ensemble --pilot", batch)
    if (batch / "plots").is_dir():
        print(f"Figures  {batch / 'plots'}")
    errors = sorted(f for f in (batch / "logs").glob("*.err") if f.stat().st_size)
    if errors:
        print(f"Logs     {len(errors)} non-empty .err files in {batch / 'logs'}")


if __name__ == "__main__":
    main()
