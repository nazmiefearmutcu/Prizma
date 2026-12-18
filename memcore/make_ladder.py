"""Emit the frozen job list of PR-2026-11-13-01 (docs/preregistry/2026-11-13-memcore-equal-compute.md).

    python -m memcore.make_ladder --tf_lr 2e-3 --tf_batch 8 --hy_lr 1e-3 --hy_batch 8 > results/memcore_PR-2026-11-13-01/jobs.json

Order matters only for wall-clock: the two long 32M cells go first so they overlap everything else,
then every gated cell, then the reported-only cells.
"""
from __future__ import annotations

import argparse
import json

OUT = "results/memcore_PR-2026-11-13-01/runs"


def M(n: float) -> str:
    return f"{n:g}M"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf_lr", required=True)
    ap.add_argument("--tf_batch", required=True)
    ap.add_argument("--hy_lr", required=True)
    ap.add_argument("--hy_batch", required=True)
    ap.add_argument("--lr_mem", default="0.03")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--top_seed", default="1")
    ap.add_argument("--threads", default="3")
    ap.add_argument("--top_threads", default="4")
    ap.add_argument("--tf_sens_lr", default="4e-3")
    ap.add_argument("--emb_orders", default="", help="add reported-only +emb cells (seed = top_seed) if set")
    ap.add_argument("--emb_lr", default="1e-2")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    seeds = a.seeds.split(",")
    common = ["--threads", a.threads, "--val_chars", "50000", "--final_val_chars", "200000",
              "--test_chars", "1000000", "--orders", "1-8", "--bits", "22", "--out_dir", OUT]

    def tf(tokens_m, seed, ckpt=False, emb=False):
        return {"name": f"tf{'_emb' if emb else ''}_128x4_{M(tokens_m)}_s{seed}",
                "args": ["--arm", "tf", "--d", "128", "--layers", "4", "--batch", a.tf_batch, "--lr", a.tf_lr,
                         "--tokens", str(int(tokens_m * 1e6)), "--seed", seed, *common]
                + (["--emb_orders", a.emb_orders, "--emb_bits", "16", "--emb_lr", a.emb_lr] if emb else [])
                + (["--save_ckpt"] if ckpt else [])}

    def hy(tokens_m, seed, d="128", layers="4", ckpt=False, emb=False):
        return {"name": f"hybrid{'_emb' if emb else ''}_{d}x{layers}_{M(tokens_m)}_s{seed}",
                "args": ["--arm", "hybrid", "--d", d, "--layers", layers, "--batch", a.hy_batch, "--lr", a.hy_lr,
                         "--lr_mem", a.lr_mem, "--tokens", str(int(tokens_m * 1e6)), "--seed", seed, *common]
                + (["--emb_orders", a.emb_orders, "--emb_bits", "16", "--emb_lr", a.emb_lr] if emb else [])
                + (["--save_ckpt"] if ckpt else [])}

    def mem(seed):
        return {"name": f"memory_only_s{seed}",
                "args": ["--arm", "memory", "--batch", "32", "--lr", "0.03", "--warmup", "20", "--wd", "0",
                         "--tokens", "3000000", "--seed", seed, *common, "--save_ckpt"]}

    top = a.top_seed
    jobs = [tf(32, top, ckpt=True), hy(32, top, ckpt=True)]              # long descriptive cells first
    for j in jobs:                                                        # the critical path gets more threads
        j["args"][j["args"].index("--threads") + 1] = a.top_threads
    jobs += [mem(s) for s in seeds]
    for s in seeds:                                                       # gated cells
        jobs += [tf(2, s, ckpt=(s == top)), hy(2, s, ckpt=(s == top))]
    for s in seeds:
        jobs += [tf(8, s, ckpt=(s == top)), hy(8, s, ckpt=(s == top))]
    sens = tf(8, top)                                                     # baseline lr sensitivity (reported)
    sens["name"] = f"tf_lr{a.tf_sens_lr}_128x4_8M_s{top}"
    sens["args"][sens["args"].index("--lr") + 1] = a.tf_sens_lr
    jobs.append(sens)
    for s in seeds:                                                       # reported-only cells
        jobs += [hy(0.5, s), hy(8, s, d="64", layers="2", ckpt=(s == top))]
    if a.emb_orders:
        jobs += [tf(2, top, emb=True), hy(2, top, emb=True), tf(8, top, emb=True), hy(8, top, emb=True)]
    text = json.dumps(jobs, indent=1)
    if a.out:
        from pathlib import Path
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")
        print(f"wrote {len(jobs)} jobs to {a.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
