"""Tiny local job queue: run `python -m memcore.train ...` jobs, N at a time, one log per job.

    python -m memcore.jobs <jobs.json> [--workers 2]

jobs.json is a list of {"name": str, "args": [str, ...]}; a job whose result JSON already exists in
its out_dir is skipped (resume-safe; results are append-only and never overwritten).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from memcore.train import LANE_DIR, REPO


def _out_dir(args: list) -> Path:
    return Path(args[args.index("--out_dir") + 1]) if "--out_dir" in args else LANE_DIR / "runs"


def _run(job: dict, log_dir: Path | None) -> tuple:
    name, args = job["name"], [str(a) for a in job["args"]]
    if (_out_dir(args) / f"{name}.json").exists():
        return name, "skipped (result exists)", 0.0
    if log_dir is None:                                 # logs live next to the job's own runs/ directory
        log_dir = (REPO / _out_dir(args)).parent / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log_dir / f"{name}.log", "a", encoding="utf-8") as f:
        p = subprocess.run([sys.executable, "-m", "memcore.train", "--name", name, *args],
                           cwd=str(REPO), stdout=f, stderr=subprocess.STDOUT)
    return name, f"exit {p.returncode}", time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--lane_logs", action="store_true", help="write logs to the exploratory lane dir")
    a = ap.parse_args()
    jobs = json.loads(Path(a.jobs).read_text(encoding="utf-8"))
    log_dir = None
    if a.lane_logs:
        log_dir = LANE_DIR / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(jobs)} jobs, {a.workers} workers", flush=True)
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for name, status, dt in ex.map(lambda j: _run(j, log_dir), jobs):
            print(f"{time.strftime('%H:%M:%S')} {name}: {status} ({dt:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
