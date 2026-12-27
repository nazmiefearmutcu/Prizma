"""1 Hz processor-frequency sampler (Windows PDH, English counter names, works on any UI language).

Effective frequency = "Processor Frequency" (nominal MHz) x "% Processor Performance" / 100, for the
whole processor (_Total). Runs in a daemon thread with its own PDH query; negligible CPU.

    s = FreqSampler(); s.start(); ...; s.stop(); s.samples -> [{"t": unix s, "mhz": ..., "perf_pct": ...}]
    python -m memcore.freqlog --seconds 5
"""
from __future__ import annotations

import ctypes
import json
import threading
import time
from ctypes import wintypes

PDH_FMT_DOUBLE = 0x00000200


class _FMT(ctypes.Structure):
    _fields_ = [("CStatus", wintypes.DWORD), ("pad", wintypes.DWORD), ("doubleValue", ctypes.c_double)]


class FreqSampler(threading.Thread):
    PATHS = {"perf_pct": r"\Processor Information(_Total)\% Processor Performance",
             "nominal_mhz": r"\Processor Information(_Total)\Processor Frequency"}

    def __init__(self, interval: float = 1.0):
        super().__init__(daemon=True)
        self.interval = interval
        self.samples: list = []
        self._halt = threading.Event()
        self.pdh = ctypes.WinDLL("pdh.dll")
        self.q = wintypes.HANDLE()
        if self.pdh.PdhOpenQueryW(None, 0, ctypes.byref(self.q)) != 0:
            raise OSError("PdhOpenQuery failed")
        self.h = {}
        for k, p in self.PATHS.items():
            hc = wintypes.HANDLE()
            st = self.pdh.PdhAddEnglishCounterW(self.q, p, 0, ctypes.byref(hc))
            if st != 0:
                raise OSError(f"PdhAddEnglishCounter({p}) failed: {st:#x}")
            self.h[k] = hc
        self.pdh.PdhCollectQueryData(self.q)

    def _read(self) -> dict | None:
        if self.pdh.PdhCollectQueryData(self.q) != 0:
            return None
        out = {"t": time.time()}
        for k, hc in self.h.items():
            v = _FMT()
            if self.pdh.PdhGetFormattedCounterValue(hc, PDH_FMT_DOUBLE, None, ctypes.byref(v)) != 0:
                return None
            out[k] = v.doubleValue
        out["mhz"] = out["nominal_mhz"] * out["perf_pct"] / 100.0
        return out

    def run(self):
        while not self._halt.wait(self.interval):
            s = self._read()
            if s is not None:
                self.samples.append(s)

    def stop(self):
        self._halt.set()
        self.join(timeout=5)


def mean_mhz(samples: list, t0: float, t1: float) -> float | None:
    v = [s["mhz"] for s in samples if t0 <= s["t"] <= t1]
    return sum(v) / len(v) if v else None


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=5.0)
    a = ap.parse_args()
    s = FreqSampler()
    s.start()
    time.sleep(a.seconds)
    s.stop()
    print(json.dumps(s.samples[-3:], indent=1))
