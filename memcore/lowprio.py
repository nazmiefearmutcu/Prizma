"""Run the current process at idle priority so exploratory probes only use spare CPU cycles."""
from __future__ import annotations

import os
import sys


def be_nice() -> None:
    try:
        if sys.platform == "win32":
            import ctypes
            k = ctypes.windll.kernel32
            k.SetPriorityClass(k.GetCurrentProcess(), 0x00000040)      # IDLE_PRIORITY_CLASS
        else:
            os.nice(19)
    except Exception:
        pass
