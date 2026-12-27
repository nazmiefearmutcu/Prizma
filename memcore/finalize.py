"""Post-run pipeline for PR-2026-11-13-01: wait for the claim cells, then produce every derived artifact.

    python -m memcore.finalize --deadline 06:00 --hard_stop 07:30

Order: verdict (raw first, verdict second) -> registration verify -> report tables + figure -> interleaved
step-time benchmark -> online (gradient-free) evaluation -> text samples -> full 5M-char test re-evaluation
-> tables + figure again. Every step is logged; a step that fails or would run past --hard_stop is skipped,
never retried silently. If cells are still missing at --deadline the verdict is computed on what exists and
the missing cells are listed (no bar is moved, nothing is invented).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
D = REPO / "results" / "memcore_PR-2026-11-13-01"
LOG = D / "finalize.log"


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def at(hhmm: str) -> dt.datetime:
    h, m = (int(v) for v in hhmm.split(":"))
    now = dt.datetime.now()
    t = now.replace(hour=h, minute=m, second=0, microsecond=0)
    if t < now - dt.timedelta(hours=12):                # a time after midnight, called before midnight
        t += dt.timedelta(days=1)
    return t


def run(name: str, args: list, hard_stop: dt.datetime, need_minutes: float = 1.0, out_file: Path | None = None) -> bool:
    if dt.datetime.now() + dt.timedelta(minutes=need_minutes) > hard_stop:
        log(f"SKIP {name}: would run past the hard stop")
        return False
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, "-m", *args], cwd=str(REPO), capture_output=True, text=True,
                           encoding="utf-8", errors="replace",
                           timeout=max(60.0, (hard_stop - dt.datetime.now()).total_seconds()))
    except subprocess.TimeoutExpired:
        log(f"TIMEOUT {name}")
        return False
    if out_file is not None and p.returncode == 0:
        out_file.write_text(p.stdout, encoding="utf-8")
    tail = (p.stdout or "").strip().splitlines()[-3:] + (p.stderr or "").strip().splitlines()[-3:]
    log(f"{'OK  ' if p.returncode == 0 else 'FAIL'} {name} ({time.time() - t0:.0f}s) :: " + " | ".join(tail)[:600])
    return p.returncode == 0


def derived(hard_stop: dt.datetime) -> None:
    rel = "results/memcore_PR-2026-11-13-01"
    bench = sorted((D / "bench").glob("bench_*b8*.json")) if (D / "bench").exists() else []
    extra = ["--bench", str(bench[0])] if bench else []
    run("verdict", ["memcore.verdict", "--runs", f"{rel}/runs", "--out", rel, *extra], hard_stop)
    run("tables", ["memcore.report_tables", "--dir", rel], hard_stop, out_file=D / "tables.md")
    run("figure", ["memcore.figure", "--runs", f"{rel}/runs", "--out", f"{rel}/frontier.png"], hard_stop)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--deadline", default="06:00")
    ap.add_argument("--hard_stop", default="07:30")
    ap.add_argument("--poll", type=float, default=20.0)
    a = ap.parse_args(argv)
    deadline, hard_stop = at(a.deadline), at(a.hard_stop)
    jobs = json.loads((D / "jobs.json").read_text(encoding="utf-8"))
    names = [j["name"] for j in jobs]
    log(f"finalize armed: {len(names)} cells, deadline {deadline:%H:%M}, hard stop {hard_stop:%H:%M}")
    while True:
        missing = [n for n in names if not (D / "runs" / f"{n}.json").exists()]
        if not missing or dt.datetime.now() >= deadline:
            break
        time.sleep(a.poll)
    log("all cells present" if not missing else f"DEADLINE with {len(missing)} cells missing: {missing}")
    rel = "results/memcore_PR-2026-11-13-01"
    derived(hard_stop)                                   # verdict first, on the raw cells only
    run("register-verify", ["memcore.register", "--out", rel, "--verify", "--extra", f"{rel}/jobs.json",
                            "docs/preregistry/INDEX.md"], hard_stop)
    quiet = not missing                                  # timing is only meaningful once the cells stopped
    if quiet:
        run("bench-b8", ["memcore.bench", "--batch", "8", "--rounds", "6", "--steps", "20", "--threads", "8",
                         "--out_dir", f"{rel}/bench"], hard_stop, need_minutes=4)
        run("bench-b32", ["memcore.bench", "--batch", "32", "--rounds", "4", "--steps", "10", "--threads", "8",
                          "--out_dir", f"{rel}/bench"], hard_stop, need_minutes=4)
    ck = D / "ckpt"
    thr = "8" if quiet else "3"
    for name in ("memory_only_s1", "hybrid_128x4_8M_s1", "hybrid_128x4_32M_s1"):
        if (ck / f"{name}.pt").exists():
            run(f"online-{name}", ["memcore.online", "--ckpt", str(ck / f"{name}.pt"), "--split", "test",
                                   "--chars", "1000000", "--threads", thr, "--out_dir", f"{rel}/online"],
                hard_stop, need_minutes=5)
    samples = []
    for name in ("tf_128x4_2M_s1", "hybrid_128x4_2M_s1", "tf_128x4_32M_s1", "hybrid_128x4_32M_s1"):
        if (ck / f"{name}.pt").exists() and dt.datetime.now() + dt.timedelta(minutes=2) < hard_stop:
            for prompt in ("the history of ", "in mathematics a "):
                p = subprocess.run([sys.executable, "-m", "memcore.sample", "--ckpt", str(ck / f"{name}.pt"),
                                    "--prompt", prompt, "--n", "320", "--temperature", "0.7", "--seed", "0"],
                                   cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace")
                samples.append(f"### {name} | prompt: '{prompt}'\n{(p.stdout or p.stderr).strip().splitlines()[-1] if (p.stdout or p.stderr).strip() else '(no output)'}\n")
    if samples:
        (D / "samples.md").write_text("\n".join(samples), encoding="utf-8")
        log(f"OK   samples ({len(samples)})")
    full = [str(ck / f"{n}.pt") for n in ("memory_only_s1", "tf_128x4_8M_s1", "hybrid_128x4_8M_s1",
                                           "tf_128x4_32M_s1", "hybrid_128x4_32M_s1") if (ck / f"{n}.pt").exists()]
    for c in full:
        run(f"fulltest-{Path(c).stem}", ["memcore.evalckpt", "--ckpt", c, "--split", "test", "--chars", "5000000",
                                         "--threads", thr, "--out", f"{rel}/fulltest"], hard_stop, need_minutes=6)
    derived(hard_stop)                                   # refresh tables/figure with bench + online + fulltest
    log("finalize done")


if __name__ == "__main__":
    main()
