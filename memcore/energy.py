"""CPU energy measurement through the CPU's own RAPL counters, exposed by Windows' Energy Meter
interface (performance-counter set "Energy Meter"; no driver, no admin rights).

Units (checked against Windows' own cooked "Power" counter by `python -m memcore.energy --check`):
energy counters are cumulative picowatt-hours, the time counter is milliseconds.

Domains on this machine (AMD Ryzen 7 PRO 5750G): RAPL_Package0_PKG (whole package: cores, cache,
memory controller, fabric, integrated GPU) and RAPL_Package0_Core0..7_CORE (one per physical core).
NOT measured: DRAM chips, motherboard, discrete GPU, power-supply losses.

    m = EnergyMeter(); m.start(); ...work...; r = m.stop()   # r["pkg_J"], r["cores_J"], r["seconds"]
"""
from __future__ import annotations

import ctypes
import json
import time
from ctypes import wintypes

PWH_TO_J = 3.6e-9                       # 1 pWh = 3.6e-9 J


class _RAW(ctypes.Structure):
    _fields_ = [("CStatus", wintypes.DWORD), ("TimeStamp", wintypes.FILETIME),
                ("FirstValue", ctypes.c_longlong), ("SecondValue", ctypes.c_longlong),
                ("MultiCount", wintypes.DWORD)]


class EnergyMeter:
    DOMAINS = ["RAPL_Package0_PKG"] + [f"RAPL_Package0_Core{i}_CORE" for i in range(8)]

    def __init__(self):
        self.pdh = ctypes.WinDLL("pdh.dll")
        self.q = wintypes.HANDLE()
        st = self.pdh.PdhOpenQueryW(None, 0, ctypes.byref(self.q))
        if st != 0:
            raise OSError(f"PdhOpenQuery failed: {st:#x}")
        self.h = {}
        for d in self.DOMAINS + ["time"]:
            path = (r"\Energy Meter(RAPL_Package0_PKG)\Time" if d == "time" else rf"\Energy Meter({d})\Energy")
            hc = wintypes.HANDLE()
            st = self.pdh.PdhAddEnglishCounterW(self.q, path, 0, ctypes.byref(hc))
            if st != 0:
                raise OSError(f"PdhAddEnglishCounter({path}) failed: {st:#x}")
            self.h[d] = hc
        self._t0 = None

    def read(self) -> dict:
        """Cumulative counters: {domain: picowatt-hours, 'time': ms, 'wall': perf_counter seconds}."""
        st = self.pdh.PdhCollectQueryData(self.q)
        if st != 0:
            raise OSError(f"PdhCollectQueryData failed: {st:#x}")
        out = {"wall": time.perf_counter()}
        for d, hc in self.h.items():
            raw, ctype = _RAW(), wintypes.DWORD()
            st = self.pdh.PdhGetRawCounterValue(hc, ctypes.byref(ctype), ctypes.byref(raw))
            if st != 0:
                raise OSError(f"PdhGetRawCounterValue({d}) failed: {st:#x}")
            out[d] = raw.FirstValue
        return out

    @staticmethod
    def delta(a: dict, b: dict) -> dict:
        sec = (b["time"] - a["time"]) / 1000.0
        pkg = (b["RAPL_Package0_PKG"] - a["RAPL_Package0_PKG"]) * PWH_TO_J
        cores = [(b[f"RAPL_Package0_Core{i}_CORE"] - a[f"RAPL_Package0_Core{i}_CORE"]) * PWH_TO_J for i in range(8)]
        return {"seconds": sec, "wall_seconds": b["wall"] - a["wall"], "pkg_J": pkg, "cores_J": cores,
                "pkg_W": pkg / sec if sec > 0 else float("nan"),
                "cores_W": [c / sec if sec > 0 else float("nan") for c in cores]}

    def start(self):
        self._t0 = self.read()
        return self._t0

    def stop(self) -> dict:
        return self.delta(self._t0, self.read())


def idle_baseline(meter: EnergyMeter, seconds: float = 20.0) -> dict:
    a = meter.read()
    time.sleep(seconds)
    return EnergyMeter.delta(a, meter.read())


def main():
    import argparse
    import subprocess
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compare units with Windows' cooked Power counter")
    ap.add_argument("--seconds", type=float, default=10.0)
    a = ap.parse_args()
    m = EnergyMeter()
    if a.check:
        r0 = m.read()
        cooked = subprocess.run(["powershell", "-NoProfile", "-Command",
                                 f"(Get-Counter -Counter '\\Energy Meter(RAPL_Package0_PKG)\\Power' -SampleInterval "
                                 f"{int(a.seconds)} -MaxSamples 1).CounterSamples[0].CookedValue"],
                                capture_output=True, text=True).stdout.strip()
        d = EnergyMeter.delta(r0, m.read())
        print(json.dumps({"ours_pkg_W": round(d["pkg_W"], 2), "windows_cooked_power": cooked,
                          "seconds": round(d["seconds"], 2), "cores_W": [round(c, 2) for c in d["cores_W"]]}))
        return
    d = idle_baseline(m, a.seconds)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else [round(x, 3) for x in v]) for k, v in d.items()}))


if __name__ == "__main__":
    main()
