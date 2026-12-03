"""Record a preparation or verification command inside its own bounded systemd CPU group."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    directory = Path(sys.argv[1]).resolve()
    argv = sys.argv[2:]
    cpus = sorted(os.sched_getaffinity(0))
    group = Path("/proc/self/cgroup").read_text().split("0::", 1)[1].strip()
    if cpus != [0, 1, 2, 6, 7, 8] or not os.environ.get("INVOCATION_ID") or not argv:
        raise ValueError("Run in a dedicated systemd unit on the approved three physical cores")
    unit = Path(group).name
    if not unit.startswith("kenggo-kyu-aux-"):
        raise ValueError("Unexpected auxiliary unit")
    directory.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    tick = time.monotonic()
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    result = 1
    try:
        with (directory / "stdout.log").open("xb") as out, (directory / "stderr.log").open("xb") as err:
            result = subprocess.run(argv, env=env, stdout=out, stderr=err).returncode
    finally:
        usage = (Path("/sys/fs/cgroup") / group.lstrip("/") / "cpu.stat").read_text()
        counters = dict(line.split() for line in usage.splitlines())
        record = {"cmd": argv, "cwd": os.getcwd(), "unit": unit, "affinity": cpus, "started_utc": started,
                  "ended_utc": datetime.now(timezone.utc).isoformat(), "wall_seconds": time.monotonic() - tick,
                  "cpu_usage_usec": int(counters["usage_usec"]), "gpu_seconds": 0, "returncode": result}
        with (directory / "receipt.json").open("x") as file:
            json.dump(record, file, indent=2)
            file.write("\n")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
