"""Compute -> quality frontier figure for the MemCore claim cells (static PNG, light surface).

    python -m memcore.figure --runs results/memcore_PR-2026-11-13-01/runs --out results/memcore_PR-2026-11-13-01/frontier.png

Left panel: test BPC vs gradient tokens. Right panel: the same cells vs measured train-loop seconds
(the hybrid's one-off memory build is added). One measure per panel (no dual axis). Three series
(first three slots of the validated categorical palette) + one neutral reference line; every series
is direct-labelled and the numbers are also in the report table.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = [("tf", "#2a78d6", "Transformer (baseline)"),
          ("tf+emb", "#eb6834", "Transformer + öğrenilen seyrek bellek"),
          ("hybrid", "#1baf7a", "MemCore (sayım belleği + aynı çekirdek)")]


def cell_label(r: dict, core: tuple, tf_lr: float) -> str:
    """Same labelling as memcore.verdict."""
    c = r["config"]
    if r["arm"] == "memory":
        return "memory"
    label = r["arm"]
    if r["arm"] == "tf" and abs(c["lr"] - tf_lr) > 1e-12:
        label += f"-lr{c['lr']:g}"
    if (c["d"], c["layers"]) != core:
        label += f"-{c['d']}x{c['layers']}"
    if c.get("emb_orders"):
        label += "+emb"
    return label


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--core", default="128x4")
    ap.add_argument("--tf_lr", type=float, default=2e-3)
    ap.add_argument("--bench", default=None, help="bench JSON: use clean step times for the time panel")
    a = ap.parse_args(argv)
    seeds = {int(s) for s in a.seeds.split(",")}
    core = tuple(int(v) for v in a.core.split("x"))
    cells = defaultdict(list)
    mem_only = []
    bench = json.loads(Path(a.bench).read_text(encoding="utf-8")) if a.bench else None
    for p in sorted(Path(a.runs).glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if r.get("test_bpc") is None or r["seed"] not in seeds:
            continue
        lab = cell_label(r, core, a.tf_lr)
        if lab == "memory":
            mem_only.append(r)
            continue
        build = (r.get("memory") or {}).get("build_seconds") or 0.0
        if bench is not None:
            # clean time: steps x median step time from the interleaved benchmark (+ the memory build);
            # only the two benchmarked arms have one
            ms = bench["train_ms_per_step"].get(lab)
            secs = None if ms is None else r["n_steps"] * ms / 1e3 + build
        else:
            secs = r["train_seconds"] + build
        cells[(lab, r["config"]["tokens"])].append((r["test_bpc"], secs))

    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": AXIS,
                         "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
                         "text.color": INK, "axes.titlecolor": INK})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), facecolor=SURFACE, sharey=True)
    tlabel = ("eğitim süresi (s): adım sayısı × ortanca adım süresi + bellek kurulumu"
              if bench is not None else "ölçülen eğitim süresi, saniye (bellek kurulumu dahil; paylaşımlı CPU)")
    panels = ((axes[0], 0, "gradyan tokeni (geri-yayılımla işlenen karakter sayısı)"), (axes[1], 1, tlabel))

    def tr(v, n=3):
        return f"{v:.{n}f}".replace(".", ",")

    for ax, xi, xlabel in panels:
        ax.set_facecolor(SURFACE)
        for key, color, label in SERIES:
            pts = sorted((b, v) for (k, b), v in cells.items() if k == key)
            if xi == 1:
                pts = [(b, v) for b, v in pts if all(t[1] is not None for t in v)]
            if not pts:
                continue
            xs, ys, es = [], [], []
            for b, v in pts:
                bp = np.array([t[0] for t in v])
                xs.append(b if xi == 0 else float(np.mean([t[1] for t in v])))
                ys.append(float(bp.mean()))
                es.append(float(bp.std(ddof=1)) if len(bp) > 1 else 0.0)
            ax.errorbar(xs, ys, yerr=es, color=color, lw=2, marker="o", ms=8, mec=SURFACE, mew=2, capsize=3,
                        label=label if xi == 0 else None, zorder=3)
            ax.annotate(tr(ys[-1]), (xs[-1], ys[-1]), xytext=(9, 0), textcoords="offset points",
                        va="center", color=INK2, fontsize=9)
        if mem_only:
            m = float(np.mean([r["test_bpc"] for r in mem_only]))
            ax.axhline(m, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=2)
            ax.annotate(f"yalnızca sayım belleği (çekirdek yok, 40 skaler): {tr(m)}", (0.02, m),
                        xycoords=("axes fraction", "data"), xytext=(0, 5), textcoords="offset points",
                        color=INK2, fontsize=9)
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())
        if xi == 0:
            ax.set_xticks([5e5, 2e6, 8e6, 3.2e7])
            ax.set_xticklabels(["0,5M", "2M", "8M", "32M"])
        else:
            ticks = [t for t in (30, 100, 300, 1000, 3000, 10000) if ax.get_xlim()[0] <= t <= ax.get_xlim()[1]]
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"{t:,}".replace(",", ".") for t in ticks])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: tr(v, 1)))
        ax.set_xlabel(xlabel)
        ax.grid(True, which="major", color=GRID, lw=0.8, zorder=0)
        ax.tick_params(length=0, which="both")
        ax.margins(x=0.12)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("test BPC (bit/karakter) — düşük daha iyi")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper left", bbox_to_anchor=(0.055, 0.905), ncol=3, labelcolor=INK2,
               handlelength=1.6, columnspacing=1.8)
    fig.suptitle("text8: aynı hesaplamayla ulaşılan kalite", x=0.06, ha="left", fontsize=13, fontweight="bold")
    sub = ("Her nokta ayrı bir tam eğitim koşusu (ortalama ± ss, tohum 1–3; tek tohumlu hücrelerde hata çubuğu yok). "
           "Kaynak: runs/*.json")
    fig.text(0.06, 0.925, sub, color=INK2, fontsize=9, ha="left")
    fig.tight_layout(rect=(0.04, 0.0, 1.0, 0.86))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print("wrote", out)


if __name__ == "__main__":
    main()
