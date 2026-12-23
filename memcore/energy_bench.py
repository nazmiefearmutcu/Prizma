"""EXPLORATORY: energy cost of training, measured with the CPU's RAPL counters (memcore/energy.py).

The machine runs other software (~60 W package power with no training), so each measurement alternates
a WORK window (training steps) with an IDLE window of the same length and reports the increment:
    incremental W = package W during work - mean package W of the idle windows around it
    J per step    = incremental W x seconds / steps
The training threads are pinned to physical cores 4..7 (one logical CPU per core), so per-core RAPL
energy of those cores is reported as well.

    python -m memcore.energy_bench --arms tf_128x4,hybrid_128x4,tf_64x2,hybrid_64x2 --threads 1,2,4,8
"""
from __future__ import annotations

import argparse
import ctypes
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from memcore.data import N_TRAIN, V_TEXT8, load_text8
from memcore.energy import EnergyMeter
from memcore.memory import CountMemory
from memcore.model import MemCoreLM, MemoryOnlyLM, TFConfig
from memcore.train import LANE_DIR, get_memory

OUT = LANE_DIR.parent / "energy_2026-11-14"
CORES = [4, 5, 6, 7, 0, 1, 2, 3]                      # physical cores used, in order


def pin(n_threads: int) -> list:
    cores = CORES[:n_threads]
    mask = sum(1 << (2 * c) for c in cores)           # logical CPU 2c = first SMT thread of core c
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    k.SetProcessAffinityMask.restype = wintypes.BOOL
    if not k.SetProcessAffinityMask(k.GetCurrentProcess(), mask):
        raise OSError(f"SetProcessAffinityMask failed, error {ctypes.get_last_error()}")
    torch.set_num_threads(n_threads)
    return cores


def make_arm(name: str, mem: CountMemory):
    kind, shape = name.split("_")
    if kind == "memory":
        return MemoryOnlyLM(mem.K, V_TEXT8), mem, 32, 0.03
    d, L = (int(v) for v in shape.split("x"))
    cfg = TFConfig(vocab=V_TEXT8, d_model=d, n_layers=L, n_heads=4, max_len=256, rope=True)
    if kind == "tf":
        return MemCoreLM(cfg, K=0), None, 8, 2e-3
    return MemCoreLM(cfg, K=mem.K), mem, 8, 1e-3


def stepper(model, mem, B, lr, x, seed=0):
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95))
    ar = np.arange(256, dtype=np.int64)

    def step():
        tpos = rng.integers(0, N_TRAIN - 257, size=B)[:, None] + 1 + ar[None, :]
        idx = torch.from_numpy(x[tpos - 1].astype(np.int64))
        y = torch.from_numpy(x[tpos].astype(np.int64))
        if mem is not None:
            logits = model(idx, torch.from_numpy(mem.counts_at(x, tpos, loo=True)))
        else:
            logits = model(idx)
        loss = F.cross_entropy(logits.view(-1, V_TEXT8), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return step


def measure(meter, fn, window: float) -> tuple:
    """Run fn repeatedly for `window` seconds; return (energy delta, number of calls)."""
    a = meter.read()
    n = 0
    t_end = time.perf_counter() + window
    while time.perf_counter() < t_end:
        fn()
        n += 1
    return EnergyMeter.delta(a, meter.read()), n


def idle(meter, window: float) -> dict:
    a = meter.read()
    time.sleep(window)
    return EnergyMeter.delta(a, meter.read())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="tf_128x4,hybrid_128x4,tf_64x2,hybrid_64x2,memory_only")
    ap.add_argument("--threads", default="1,2,4,8")
    ap.add_argument("--window", type=float, default=20.0)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--build", action="store_true", help="also measure the energy of counting the memory")
    ap.add_argument("--name", default="calibration")
    a = ap.parse_args(argv)
    x = load_text8()
    mem = get_memory(x, tuple(range(1, 9)), 22, verbose=False)
    meter = EnergyMeter()
    results = {"window_s": a.window, "rounds": a.rounds, "note": "incremental = work minus adjacent idle windows",
               "configs": [], "when": time.strftime("%Y-%m-%dT%H:%M:%S")}
    arms = a.arms.split(",")
    for th in (int(t) for t in a.threads.split(",")):
        cores = pin(th)
        built = {arm: make_arm(arm, mem) for arm in arms}
        steps = {arm: stepper(m, mm, B, lr, x) for arm, (m, mm, B, lr) in built.items()}
        for arm in arms:                                   # warm-up
            for _ in range(3):
                steps[arm]()
        rec = {arm: [] for arm in arms}
        for r in range(a.rounds):
            order = arms if r % 2 == 0 else arms[::-1]
            for arm in order:
                i0 = idle(meter, a.window / 2)
                w, n = measure(meter, steps[arm], a.window)
                i1 = idle(meter, a.window / 2)
                base_pkg = (i0["pkg_J"] + i1["pkg_J"]) / (i0["seconds"] + i1["seconds"])
                base_cores = [(i0["cores_J"][c] + i1["cores_J"][c]) / (i0["seconds"] + i1["seconds"]) for c in cores]
                inc_pkg = w["pkg_W"] - base_pkg
                inc_cores = sum(w["cores_W"][c] for c in cores) - sum(base_cores)
                rec[arm].append({"steps": n, "seconds": w["seconds"], "work_pkg_W": w["pkg_W"], "idle_pkg_W": base_pkg,
                                 "inc_pkg_W": inc_pkg, "inc_cores_W": inc_cores,
                                 "J_per_step_pkg": inc_pkg * w["seconds"] / max(n, 1),
                                 "J_per_step_cores": inc_cores * w["seconds"] / max(n, 1)})
                print(f"threads {th} {arm:13s} round {r}: {n:4d} steps, work {w['pkg_W']:.1f} W, idle {base_pkg:.1f} W, "
                      f"+{inc_pkg:.1f} W pkg (+{inc_cores:.1f} W our cores), {inc_pkg * w['seconds'] / max(n, 1):.3f} J/step",
                      flush=True)
        for arm in arms:
            rows = rec[arm]
            B = built[arm][2]
            results["configs"].append({
                "arm": arm, "threads": th, "cores": cores, "batch": B, "tokens_per_step": B * 256, "rounds": rows,
                "inc_pkg_W": statistics.median(r["inc_pkg_W"] for r in rows),
                "inc_cores_W": statistics.median(r["inc_cores_W"] for r in rows),
                "steps_per_s": statistics.median(r["steps"] / r["seconds"] for r in rows),
                "J_per_step_pkg": statistics.median(r["J_per_step_pkg"] for r in rows),
                "J_per_Mtoken_pkg": statistics.median(r["J_per_step_pkg"] for r in rows) / (B * 256) * 1e6})
    if a.build:
        pin(1)
        i0 = idle(meter, a.window / 2)
        t0 = meter.read()
        m2 = CountMemory(V_TEXT8, tuple(range(1, 9)), direct_max=4, bits=22, count_dtype="uint16")
        m2.add_stream(x, 0, N_TRAIN)
        w = EnergyMeter.delta(t0, meter.read())
        i1 = idle(meter, a.window / 2)
        base = (i0["pkg_J"] + i1["pkg_J"]) / (i0["seconds"] + i1["seconds"])
        results["memory_build"] = {"threads": 1, "seconds": w["seconds"], "work_pkg_W": w["pkg_W"], "idle_pkg_W": base,
                                   "inc_pkg_W": w["pkg_W"] - base, "inc_J": (w["pkg_W"] - base) * w["seconds"]}
        print("memory build:", json.dumps(results["memory_build"]), flush=True)
        del m2
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{a.name}.json"
    i = 1
    while p.exists():
        p = OUT / f"{a.name}.r{i}.json"
        i += 1
    p.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print("wrote", p)
    for c in results["configs"]:
        print(f"{c['arm']:13s} thr {c['threads']}: +{c['inc_pkg_W']:.1f} W pkg, {c['steps_per_s']:.2f} steps/s, "
              f"{c['J_per_Mtoken_pkg']:.0f} J per million training tokens")


if __name__ == "__main__":
    main()
