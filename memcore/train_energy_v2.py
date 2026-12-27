"""E3 runner with the measurement scope fixed by the 2026-11-14 addendum of PR-2026-11-14-02.

Identical to memcore/train_energy.py (pinning, idle windows, the same training call), except that every
call of memcore.train.evaluate is metered separately, so the TRAINING PHASE energy is
    training J = (gross package J - evaluation J) - background W x (run seconds - evaluation seconds)
and is what E3(a)/(b) compare. The whole-run figures are recorded too.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import memcore.train as train_mod
from memcore.energy import EnergyMeter
from memcore.energy_bench import idle, pin
from memcore.train_energy import OUT


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    split = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--idle", type=float, default=60.0)
    a = ap.parse_args(argv[:split])
    train_argv = argv[split + 1:]
    cores = pin(a.threads)
    meter = EnergyMeter()
    ev = {"J": 0.0, "s": 0.0, "calls": 0}
    orig = train_mod.evaluate

    def metered_evaluate(*args, **kw):
        r0 = meter.read()
        out = orig(*args, **kw)
        d = EnergyMeter.delta(r0, meter.read())
        ev["J"] += d["pkg_J"]
        ev["s"] += d["seconds"]
        ev["calls"] += 1
        return out

    train_mod.evaluate = metered_evaluate
    i0 = idle(meter, a.idle)
    t0 = meter.read()
    res = train_mod.main(train_argv + ["--threads", str(a.threads), "--name", a.name, "--out_dir", str(OUT / "runs")])
    w = EnergyMeter.delta(t0, meter.read())
    i1 = idle(meter, a.idle)
    train_mod.evaluate = orig
    bg = (i0["pkg_J"] + i1["pkg_J"]) / (i0["seconds"] + i1["seconds"])
    train_s = w["seconds"] - ev["s"]
    train_J = (w["pkg_J"] - ev["J"]) - bg * train_s
    rec = {"name": a.name, "threads": a.threads, "cores": cores, "train_argv": train_argv,
           "background_pkg_W": bg, "idle_before_W": i0["pkg_W"], "idle_after_W": i1["pkg_W"],
           "whole_run_seconds": w["seconds"], "whole_run_incremental_J": w["pkg_J"] - bg * w["seconds"],
           "eval_calls": ev["calls"], "eval_seconds": ev["s"], "eval_incremental_J": ev["J"] - bg * ev["s"],
           "train_phase_seconds": train_s, "incremental_pkg_J": train_J,
           "incremental_pkg_W": train_J / train_s if train_s > 0 else float("nan"),
           "test_bpc": res.get("test_bpc"), "val_bpc": res.get("val_bpc"), "tokens": res.get("tokens"),
           "train_seconds_reported_by_run": res.get("train_seconds"), "run_json": res.get("path"),
           "when": time.strftime("%Y-%m-%dT%H:%M:%S")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.name}.energy.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
