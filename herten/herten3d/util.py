"""Small helpers: JSON output, timing and a description of the machine."""

import datetime as dt
import json
import os
import resource
import socket
import time
from pathlib import Path


def utc_now():
    """ISO timestamp in UTC."""
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def write_json(path, data):
    """Write JSON atomically (temporary file, then rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text())


def system_info():
    """Host, CPU, memory and scheduler context of the current process."""
    info = {"hostname": socket.gethostname(), "cpu_model": None, "mem_total_gib": None}
    try:
        with open("/proc/cpuinfo") as fh:
            info["cpu_model"] = next(
                line.split(":", 1)[1].strip() for line in fh if line.startswith("model name")
            )
        with open("/proc/meminfo") as fh:
            kib = next(int(line.split()[1]) for line in fh if line.startswith("MemTotal"))
            info["mem_total_gib"] = round(kib / 2**20, 1)
    except (OSError, StopIteration):
        pass
    info.update(
        logical_cpus=os.cpu_count(),
        cpus_in_affinity_mask=len(os.sched_getaffinity(0)),
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
    )
    return info


def software_versions():
    import gstools
    import gstools_core
    import numpy
    import scipy

    return {
        "gstools": gstools.__version__,
        "gstools_core": gstools_core.__version__,
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
    }


class ResourceTimer:
    """Wall time, CPU time and process-lifetime peak RSS."""

    def __enter__(self):
        self.t0 = time.perf_counter()
        self.r0 = resource.getrusage(resource.RUSAGE_SELF)
        return self

    def __exit__(self, *exc):
        r1 = resource.getrusage(resource.RUSAGE_SELF)
        self.wall_s = time.perf_counter() - self.t0
        self.user_s = r1.ru_utime - self.r0.ru_utime
        self.peak_rss_gib = r1.ru_maxrss / 2**20  # Linux: KiB
        return False

    def as_dict(self):
        return {
            "walltime_s": round(self.wall_s, 1),
            "cpu_user_s": round(self.user_s, 1),
            "peak_rss_gib": round(self.peak_rss_gib, 2),
        }
