"""Print a compact table of run JSONs (pilots or claim cells).

    python -m memcore.summarize results/exploratory/memcore_2026-11-13/pilots [--curve]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    d = Path(argv[0])
    curve = "--curve" in argv
    rows = []
    for p in sorted(d.glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        c = r["config"]
        rows.append((r["arm"], c["d"], c["layers"], c["batch"], c["lr"], c.get("lr_mem"), r["tokens"], r["seed"],
                     r["val_bpc"], r.get("test_bpc"), r["tok_per_s"], r["train_seconds"], p.stem, r))
    rows.sort(key=lambda t: (t[0], t[1], t[6], t[8]))
    print(f"{'name':28s} {'arm':7s} {'core':7s} {'B':>3s} {'lr':>7s} {'lr_mem':>6s} {'tok(M)':>7s} {'s':>2s} "
          f"{'val':>7s} {'test':>7s} {'tok/s':>7s} {'train_s':>8s}")
    for arm, d_, L, B, lr, lrm, tok, seed, val, test, tps, ts, name, r in rows:
        core = "-" if arm == "memory" else f"{d_}x{L}"
        t = "   -   " if test is None else f"{test:7.4f}"
        m = "  -   " if not lrm else f"{lrm:6g}"
        print(f"{name:28s} {arm:7s} {core:7s} {B:>3d} {lr:>7g} {m} {tok / 1e6:>7.2f} {seed:>2d} "
              f"{val:7.4f} {t} {tps:>7.0f} {ts:>8.0f}")
        if curve:
            print("      " + "  ".join(f"{q['tokens'] / 1e6:.2f}M:{q['val_bpc']:.3f}" for q in r["curve"]))


if __name__ == "__main__":
    main()
