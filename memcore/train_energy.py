"""Train one MemCore / Transformer cell under a power cap and log its energy (PR-2026-11-14-02, check E3).

The process is pinned to `--threads` physical cores (memcore.energy_bench.pin); the training itself is
memcore.train.run with every other argument unchanged. Energy: package RAPL counters for the whole run,
with idle windows before and after to estimate the background, so
    incremental J = gross package J - background W x run seconds.
The memory's counting pass is measured separately (it is cached otherwise; pass --build to recount).

    python -m memcore.train_energy --threads 2 --name e3_hybrid -- --arm hybrid --tokens 2000000 ...
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from memcore.energy import EnergyMeter
from memcore.energy_bench import idle, pin

OUT = Path(__file__).resolve().parent.parent / "results" / "memcore_energy_PR-2026-11-14-02" / "live"


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    split = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--idle", type=float, default=60.0)
    a = ap.parse_args(argv[:split])
    train_argv = argv[split + 1:]
    from memcore.train import main as train_main
    cores = pin(a.threads)
    meter = EnergyMeter()
    i0 = idle(meter, a.idle)
    t0 = meter.read()
    res = train_main(train_argv + ["--threads", str(a.threads), "--name", a.name, "--out_dir", str(OUT / "runs")])
    w = EnergyMeter.delta(t0, meter.read())
    i1 = idle(meter, a.idle)
    bg = (i0["pkg_J"] + i1["pkg_J"]) / (i0["seconds"] + i1["seconds"])
    bg_cores = sum((i0["cores_J"][c] + i1["cores_J"][c]) for c in cores) / (i0["seconds"] + i1["seconds"])
    rec = {"name": a.name, "threads": a.threads, "cores": cores, "train_argv": train_argv,
           "seconds": w["seconds"], "gross_pkg_J": w["pkg_J"], "background_pkg_W": bg,
           "incremental_pkg_J": w["pkg_J"] - bg * w["seconds"], "incremental_pkg_W": w["pkg_W"] - bg,
           "incremental_cores_W": sum(w["cores_W"][c] for c in cores) - bg_cores,
           "idle_before_W": i0["pkg_W"], "idle_after_W": i1["pkg_W"],
           "test_bpc": res.get("test_bpc"), "val_bpc": res.get("val_bpc"), "tokens": res.get("tokens"),
           "train_seconds": res.get("train_seconds"), "run_json": res.get("path"),
           "when": time.strftime("%Y-%m-%dT%H:%M:%S")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.name}.energy.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
