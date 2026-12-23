"""EXPLORATORY (post-hoc, after the PR-2026-11-14-02 verdict): does an 8-thread run push the machine's
other software off the CPU, so that "work minus idle" under-counts the training's own energy?

For each window (idle / work / idle, as in memcore/energy_bench.py) this records, besides package
energy, how many logical CPUs were busy in total (GetSystemTimes) and how many of them were this
process (GetProcessTimes). Background busy CPUs = total busy - ours. If the background's CPU use drops
while we train, part of the measured "increment" is missing background work, not efficiency.

    python -m memcore.exp_displacement --arms tf_128x4,hybrid_128x4 --threads 4,8 --rounds 2
"""
from __future__ import annotations

import argparse
import ctypes
import json
import statistics
import time
from ctypes import wintypes

from memcore.data import load_text8
from memcore.energy import EnergyMeter
from memcore.energy_bench import OUT, make_arm, pin, stepper
from memcore.train import get_memory

_k = ctypes.WinDLL("kernel32", use_last_error=True)
_k.GetCurrentProcess.restype = wintypes.HANDLE
_FT = wintypes.FILETIME
_P = ctypes.POINTER(_FT)
_k.GetProcessTimes.argtypes = [wintypes.HANDLE, _P, _P, _P, _P]
_k.GetProcessTimes.restype = wintypes.BOOL
_k.GetSystemTimes.argtypes = [_P, _P, _P]
_k.GetSystemTimes.restype = wintypes.BOOL


def _ft(f) -> float:
    return ((f.dwHighDateTime << 32) | f.dwLowDateTime) * 1e-7


def cpu_now() -> dict:
    idle, kern, user = _FT(), _FT(), _FT()
    _k.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user))
    c, e, pk, pu = _FT(), _FT(), _FT(), _FT()
    _k.GetProcessTimes(_k.GetCurrentProcess(), ctypes.byref(c), ctypes.byref(e), ctypes.byref(pk), ctypes.byref(pu))
    return {"sys_busy": _ft(kern) + _ft(user) - _ft(idle), "ours": _ft(pk) + _ft(pu), "wall": time.perf_counter()}


def window(meter, fn, seconds: float) -> dict:
    c0, e0 = cpu_now(), meter.read()
    n = 0
    t_end = time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        if fn is None:
            time.sleep(min(0.5, max(0.0, t_end - time.perf_counter())))
        else:
            fn()
            n += 1
    c1, e1 = cpu_now(), meter.read()
    d = EnergyMeter.delta(e0, e1)
    wall = c1["wall"] - c0["wall"]
    busy = (c1["sys_busy"] - c0["sys_busy"]) / wall
    ours = (c1["ours"] - c0["ours"]) / wall
    return {"seconds": d["seconds"], "pkg_W": d["pkg_W"], "pkg_J": d["pkg_J"], "steps": n,
            "busy_cpus": busy, "our_cpus": ours, "background_cpus": busy - ours}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="tf_128x4,hybrid_128x4")
    ap.add_argument("--threads", default="4,8")
    ap.add_argument("--window", type=float, default=30.0)
    ap.add_argument("--rounds", type=int, default=2)
    a = ap.parse_args(argv)
    x = load_text8()
    arms = a.arms.split(",")
    mem = get_memory(x, tuple(range(1, 9)), 22, verbose=False) if any(not s.startswith("tf") for s in arms) else None
    meter = EnergyMeter()
    out = {"lane": "EXPLORATORY (post-hoc)", "window_s": a.window, "rounds": a.rounds, "rows": [],
           "when": time.strftime("%Y-%m-%dT%H:%M:%S")}
    for th in (int(t) for t in a.threads.split(",")):
        pin(th)
        built = {arm: make_arm(arm, mem) for arm in arms}
        steps = {arm: stepper(m, mm, B, lr, x) for arm, (m, mm, B, lr) in built.items()}
        for arm in arms:
            for _ in range(3):
                steps[arm]()
        for r in range(a.rounds):
            for arm in (arms if r % 2 == 0 else arms[::-1]):
                i0 = window(meter, None, a.window / 2)
                w = window(meter, steps[arm], a.window)
                i1 = window(meter, None, a.window / 2)
                idle_W = (i0["pkg_J"] + i1["pkg_J"]) / (i0["seconds"] + i1["seconds"])
                idle_bg = (i0["background_cpus"] + i1["background_cpus"]) / 2
                row = {"arm": arm, "threads": th, "round": r, "tokens_per_step": built[arm][2] * 256,
                       "idle_before": i0, "work": w, "idle_after": i1, "inc_pkg_W": w["pkg_W"] - idle_W,
                       "J_per_step_inc": (w["pkg_W"] - idle_W) * w["seconds"] / max(w["steps"], 1),
                       "background_cpus_idle": idle_bg, "background_cpus_work": w["background_cpus"],
                       "background_cpus_drop": idle_bg - w["background_cpus"]}
                out["rows"].append(row)
                print(f"thr {th} {arm:13s} r{r}: +{row['inc_pkg_W']:.1f} W, {w['steps'] / w['seconds']:.2f} steps/s, "
                      f"ours {w['our_cpus']:.2f} CPUs, background {idle_bg:.2f} -> {w['background_cpus']:.2f} CPUs "
                      f"(idle after {i1['background_cpus']:.2f})", flush=True)
    summ = {}
    for arm in arms:
        for th in (int(t) for t in a.threads.split(",")):
            rs = [r for r in out["rows"] if r["arm"] == arm and r["threads"] == th]
            summ[f"{arm}@{th}"] = {k: statistics.median(r[k] for r in rs) for k in
                                   ("inc_pkg_W", "J_per_step_inc", "background_cpus_idle", "background_cpus_work",
                                    "background_cpus_drop")}
    out["summary"] = summ
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "displacement.json"
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))
    print("wrote", p)


if __name__ == "__main__":
    main()
