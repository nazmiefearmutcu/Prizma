"""PR-2026-11-14-03 calibration: memcore/energy_bench.py run UNCHANGED, except that
  (a) the MemCore arm (names starting with "hybrid") is built with the fused memory port
      (memcore/fastport.py); the Transformer and memory-only arms are built exactly as before,
  (b) every idle/work window's wall-clock start and end (and the thread count) are recorded, and the
      port class of every model built,
  (c) the processor's effective frequency is sampled at 1 Hz (memcore/freqlog.py) — reported only.

Output: results/exploratory/energy_2026-11-14/<name>.json (exactly as energy_bench writes it) and
<name>.windows.json (window times, built models, frequency samples, mean MHz per window). Refuses to
run if <name>.json already exists, so the two files always describe the same calibration.

    python -m memcore.energy_bench_v3 --arms tf_128x4,hybrid_128x4,memory_only --threads 1,2,4,8 --window 30 --rounds 3 --build --name calibration_v3
"""
from __future__ import annotations

import json
import sys
import time

import memcore.energy_bench as eb
import memcore.fastport as fastport
from memcore.freqlog import FreqSampler, mean_mhz

_make, _measure, _idle, _pin = eb.make_arm, eb.measure, eb.idle, eb.pin
LOG = {"threads": None, "windows": [], "built": []}


def make_arm(name, mem):
    if name.startswith("hybrid"):
        fastport.install()
        try:
            r = _make(name, mem)
        finally:
            fastport.uninstall()
    else:
        r = _make(name, mem)
    m = r[0]
    LOG["built"].append({"arm": name, "threads": LOG["threads"],
                         "port": type(m.smooth).__name__ if hasattr(m, "smooth") else None})
    return r


def pin(n):
    LOG["threads"] = n
    return _pin(n)


def measure(meter, fn, window):
    t0 = time.time()
    r = _measure(meter, fn, window)
    LOG["windows"].append({"kind": "work", "threads": LOG["threads"], "t0": t0, "t1": time.time(), "steps": r[1]})
    return r


def idle(meter, window):
    t0 = time.time()
    r = _idle(meter, window)
    LOG["windows"].append({"kind": "idle", "threads": LOG["threads"], "t0": t0, "t1": time.time()})
    return r


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    name = argv[argv.index("--name") + 1] if "--name" in argv else "calibration"
    if (eb.OUT / f"{name}.json").exists():
        raise SystemExit(f"{eb.OUT / (name + '.json')} exists; refusing to write a second calibration under this name")
    fs = FreqSampler()
    try:
        eb.make_arm, eb.measure, eb.idle, eb.pin = make_arm, measure, idle, pin
        fs.start()
        eb.main(argv)
    finally:
        fs.stop()
        eb.make_arm, eb.measure, eb.idle, eb.pin = _make, _measure, _idle, _pin
        fastport.uninstall()
    for w in LOG["windows"]:
        w["mean_mhz"] = mean_mhz(fs.samples, w["t0"], w["t1"])
    out = eb.OUT / f"{name}.windows.json"
    out.write_text(json.dumps({"note": "window order follows energy_bench.main: per thread count, per round "
                                       "(arms in order, reversed on odd rounds): idle, work, idle; then the "
                                       "memory build's two idle windows", "built": LOG["built"],
                               "windows": LOG["windows"], "freq_samples": fs.samples}, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
