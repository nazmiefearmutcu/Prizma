"""E3 runner of PR-2026-11-14-03: memcore/train_energy_v2.py unchanged (training-phase energy = whole
run minus the metered evaluation calls, minus background), except that
  * a MemCore run (--arm hybrid) is built with the fused memory port (memcore/fastport.py),
  * the class of every model the run builds, and of its port, is recorded (<name>.freq.json "built"),
  * the records go to results/memcore_energy_PR-2026-11-14-03/live/,
  * the processor's effective frequency is sampled at 1 Hz (<name>.freq.json "samples", reported only).

    python -m memcore.train_energy_v3 --threads 8 --name e3_hybrid_128x4_2M_s5 -- --arm hybrid ...
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import memcore.fastport as fastport
import memcore.model as model_mod
import memcore.train as train_mod
import memcore.train_energy_v2 as v2
from memcore.freqlog import FreqSampler

OUT = Path(__file__).resolve().parent.parent / "results" / "memcore_energy_PR-2026-11-14-03" / "live"
BUILT: list = []


def _recording(cls):
    def make(*a, **k):
        m = cls(*a, **k)
        BUILT.append({"model": cls.__name__, "port": type(m.smooth).__name__ if hasattr(m, "smooth") else None})
        return m
    return make


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    train_argv = argv[argv.index("--") + 1:]
    arm = train_argv[train_argv.index("--arm") + 1]
    name = argv[argv.index("--name") + 1]
    fs = FreqSampler()
    orig = (v2.OUT, train_mod.MemCoreLM, train_mod.MemoryOnlyLM)
    try:
        v2.OUT = OUT
        train_mod.MemCoreLM = _recording(model_mod.MemCoreLM)
        train_mod.MemoryOnlyLM = _recording(model_mod.MemoryOnlyLM)
        if arm == "hybrid":
            fastport.install()
        fs.start()
        v2.main(argv)
    finally:
        fs.stop()
        fastport.uninstall()
        v2.OUT, train_mod.MemCoreLM, train_mod.MemoryOnlyLM = orig
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.freq.json").write_text(json.dumps({"built": BUILT, "samples": fs.samples}), encoding="utf-8")


if __name__ == "__main__":
    main()
