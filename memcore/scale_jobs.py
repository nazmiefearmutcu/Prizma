"""PR-2026-11-29-01 (scale test) job list and runner, for one CUDA GPU.

Stages (in this order; each is resumable — a cell whose result JSON exists is skipped; a cell that was
interrupted restarts from its first step):
  prep    build (or load) the count memory and the per-position context rows (CPU, once)
  tune    LARGE core only, both arms, learning-rate grid, 8M tokens, seed 0, VALIDATION only (no
          test evaluation). Frozen rule (choose_lr): lowest final validation BPC on 500k characters;
          grid points within 0.003 BPC of the best count as tied and the LOWEST tied rate is taken;
          if the choice lies on a grid edge, one extra point beyond that edge is run (x0.5 or x2)
          and the rule is applied again over all points. Written once to tune_choice.json.
  ladder  the registered cells (test evaluated): small core (GPU replication of PR-2026-11-13-01),
          memory-only, large core at the tuned learning rates; then four REPORTED-ONLY sensitivity
          cells (prefix X_): large core at batch 32 (both arms, 32M) and at half the tuned learning
          rate (TF 128M, MemCore 32M), seed 1.
  all     prep, tune, ladder

    python -m memcore.scale_jobs --stage all --out /content/drive/MyDrive/prizma_scale --workers 6
    python -m memcore.scale_jobs --stage list            # print the cells, run nothing
Exit code 3 if any cell still failed after one retry (all other cells are run first).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SMALL = {"d": 128, "layers": 4, "heads": 4}
LARGE = {"d": 384, "layers": 6, "heads": 6}
LR_GRID = [2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3]
LR_EDGE = {2.5e-4: 1.25e-4, 4e-3: 8e-3}
TIE_BPC = 0.003
SEEDS = [1, 2, 3]
BUDGETS = {"S": [2_000_000, 8_000_000, 32_000_000], "L": [2_000_000, 8_000_000, 32_000_000, 128_000_000]}
COMMON = ["--batch", "8", "--val_chars", "50000", "--final_val_chars", "200000", "--orders", "1-8", "--bits", "22"]
SMALL_LR = {"tf": ["--lr", "2e-3"], "hybrid": ["--lr", "1e-3", "--lr_mem", "0.03"]}       # PR-2026-11-13-01
MEMORY = ["--arm", "memory", "--tokens", "3000000", "--lr", "0.03", "--wd", "0", "--warmup", "20",
          "--batch", "32", "--val_chars", "50000", "--final_val_chars", "200000", "--orders", "1-8",
          "--bits", "22", "--test_chars", "1000000"]
GB = 2 ** 30
GPU_GB_PER_MEMORY_WORKER = 8.0          # tables 1.9 + rows 3.2 + text 0.1 + context/activations, rounded up
GPU_GB_PER_TF_WORKER = 3.0


def shape_args(s: dict) -> list:
    return ["--d", str(s["d"]), "--layers", str(s["layers"]), "--heads", str(s["heads"])]


def tune_cell(arm: str, lr: float) -> tuple:
    extra = ["--lr_mem", "0.03"] if arm == "hybrid" else []
    return (f"tune_L_{arm}_lr{lr:g}",
            ["--arm", arm, "--tokens", "8000000", "--seed", "0", "--lr", f"{lr:g}", *extra, *shape_args(LARGE),
             "--batch", "8", "--val_chars", "50000", "--final_val_chars", "500000", "--orders", "1-8",
             "--bits", "22", "--test_chars", "0"])


def tune_cells() -> list:
    return [tune_cell(arm, lr) for arm in ("tf", "hybrid") for lr in LR_GRID]


def choose_lr(table: list) -> float:
    """table: [(val_bpc, lr)]. Lowest BPC; points within TIE_BPC of it are tied -> the lowest rate."""
    best = min(b for b, _ in table)
    return min(lr for b, lr in table if b <= best + TIE_BPC)


def large_args(arm: str, tokens: int, seed: int, lr: float, batch: int = 8) -> list:
    lr_a = ["--lr", f"{lr:g}"] + (["--lr_mem", "0.03"] if arm == "hybrid" else [])
    common = list(COMMON)
    common[1] = str(batch)
    return ["--arm", arm, "--tokens", str(tokens), "--seed", str(seed), *lr_a, *shape_args(LARGE), *common,
            "--test_chars", "1000000"]


def ladder_cells(choice: dict | None) -> list:
    """Registered cells, ordered so that partial results are usable: small core and memory-only first,
    then the large core budget by budget, seeds interleaved."""
    out = []
    for tokens in BUDGETS["S"]:
        for seed in SEEDS:
            for arm in ("tf", "hybrid"):
                out.append((f"S_{arm}_{tokens // 1_000_000}M_s{seed}",
                            ["--arm", arm, "--tokens", str(tokens), "--seed", str(seed), *SMALL_LR[arm],
                             *shape_args(SMALL), *COMMON, "--test_chars", "1000000"]))
    for seed in SEEDS:
        out.append((f"memory_only_s{seed}", [*MEMORY, "--seed", str(seed)]))
    if choice is not None:
        for tokens in BUDGETS["L"]:
            for seed in SEEDS:
                for arm in ("tf", "hybrid"):
                    out.append((f"L_{arm}_{tokens // 1_000_000}M_s{seed}", large_args(arm, tokens, seed, choice[arm])))
    return out


def sensitivity_cells(choice: dict) -> list:
    """Reported only, never gated: does the fixed recipe (batch 8; rate tuned at 8M) decide the bars?"""
    return [("X_L_tf_32M_b32_s1", large_args("tf", 32_000_000, 1, choice["tf"], batch=32)),
            ("X_L_hybrid_32M_b32_s1", large_args("hybrid", 32_000_000, 1, choice["hybrid"], batch=32)),
            ("X_L_tf_128M_halflr_s1", large_args("tf", 128_000_000, 1, choice["tf"] / 2)),
            ("X_L_hybrid_32M_halflr_s1", large_args("hybrid", 32_000_000, 1, choice["hybrid"] / 2))]


def expected_names(choice: dict | None = None) -> set:
    return {n for n, _ in ladder_cells(choice or {"tf": 1.0, "hybrid": 1.0})}


def gpu_workers(requested: int, cells: list, device: str) -> int:
    if device != "cuda":
        return requested
    try:
        import torch
        free = torch.cuda.mem_get_info()[0] / GB
    except Exception:
        return requested
    per = GPU_GB_PER_MEMORY_WORKER if any("hybrid" in a or "memory" in a for _, a in cells) else GPU_GB_PER_TF_WORKER
    fit = max(1, int((free - 2.0) // per))
    if fit < requested:
        print(f"GPU has {free:.0f} GB free: running {fit} cells at a time instead of {requested}", flush=True)
    return min(requested, fit)


def _last_line(path: Path) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        return lines[-1][-110:] if lines else ""
    except OSError:
        return ""


def run_cells(cells: list, out: Path, workers: int, device: str, heartbeat_s: int = 300) -> list:
    """Run cells (skipping finished ones) with up to `workers` processes; retry a failed cell once.
    Returns the names of cells that failed twice."""
    runs, logs = out / "runs", out / "logs"
    runs.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    todo = [(n, a, 0) for n, a in cells if not (runs / f"{n}.json").exists()]
    workers = gpu_workers(workers, [(n, a) for n, a, _ in todo], device) if todo else workers
    print(f"{len(cells) - len(todo)} of {len(cells)} cells already done; {len(todo)} to run, {workers} at a time",
          flush=True)
    active, failed, t0, done, last_beat = [], [], time.time(), 0, time.time()
    while todo or active:
        while todo and len(active) < workers:
            name, args, tries = todo.pop(0)
            log = logs / f"{name}.log" if tries == 0 else logs / f"{name}.retry.log"
            f = open(log, "w", encoding="utf-8")
            cmd = [sys.executable, "-u", "-m", "memcore.train_gpu", *args, "--name", name, "--device", device,
                   "--out_dir", str(runs), "--threads", "2"]
            f.write(" ".join(cmd) + "\n")
            f.flush()
            active.append((name, args, tries, subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT), f, log))
        time.sleep(5)
        if time.time() - last_beat > heartbeat_s and active:
            last_beat = time.time()
            print(f"[{time.strftime('%H:%M:%S')}] running: " +
                  " | ".join(f"{it[0]}: {_last_line(it[5])}" for it in active), flush=True)
        still = []
        for item in active:
            name, args, tries, p, f, log = item
            if p.poll() is None:
                still.append(item)
                continue
            f.close()
            ok = p.returncode == 0 and (runs / f"{name}.json").exists()
            if not ok and tries == 0:
                print(f"[{time.strftime('%H:%M:%S')}] {name} FAILED (rc={p.returncode}); retrying once. "
                      f"Last line: {_last_line(log)}", flush=True)
                todo.append((name, args, 1))
                continue
            done += 1
            if ok:
                r = json.loads((runs / f"{name}.json").read_text(encoding="utf-8"))
                tb = r.get("test_bpc")
                line = f"val {r['val_bpc']:.4f}" + (f" test {tb:.4f}" if tb is not None else "") + \
                       f" {r['tok_per_s'] / 1e3:.0f}k tok/s"
            else:
                failed.append(name)
                line = f"FAILED twice (rc={p.returncode}); last line: {_last_line(log)}"
            print(f"[{time.strftime('%H:%M:%S')}] {done} done ({(time.time() - t0) / 60:.0f} min): {name} {line}",
                  flush=True)
            with open(out / "progress.jsonl", "a", encoding="utf-8") as g:
                g.write(json.dumps({"cell": name, "status": "ok" if ok else "failed",
                                    "when": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
        active = still
    return failed


def _write_json_atomic(p: Path, obj) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def tune_table(out: Path, arm: str) -> list:
    rows = []
    for f in sorted((out / "runs").glob(f"tune_L_{arm}_lr*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        rows.append((r["val_bpc"], r["config"]["lr"]))
    return rows


def tune(out: Path, workers: int, device: str, cells: list, extend: bool = True) -> dict:
    """Run the grid, apply the edge rule (one extra point per arm at most), write tune_choice.json."""
    p = out / "tune_choice.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    failed = run_cells(cells, out, workers, device)
    if failed:
        raise SystemExit(f"tuning cells failed: {failed}")
    extra = []
    for arm in ("tf", "hybrid"):
        lr = choose_lr(tune_table(out, arm))
        if extend and lr in LR_EDGE:
            extra.append(tune_cell(arm, LR_EDGE[lr]))
    if extra:
        print("edge rule: running", [n for n, _ in extra], flush=True)
        failed = run_cells(extra, out, workers, device)
        if failed:
            raise SystemExit(f"tuning cells failed: {failed}")
    choice = {arm: choose_lr(tune_table(out, arm)) for arm in ("tf", "hybrid")}
    rec = {**choice, "table": {arm: sorted(tune_table(out, arm)) for arm in ("tf", "hybrid")},
           "rule": f"lowest final validation BPC (500k characters), 8M tokens, seed 0; ties within {TIE_BPC} "
                   "BPC -> lowest rate; one extra point beyond a grid edge", "edge_points": [n for n, _ in extra],
           "when": time.strftime("%Y-%m-%dT%H:%M:%S")}
    _write_json_atomic(p, rec)
    print("tuning choice:", json.dumps(choice), flush=True)
    return rec


def smoke(cells: list, stage: str) -> list:
    """SCALE_SMOKE / --smoke: a fast end-to-end check of the pipeline, never a result. Two training
    steps per cell (one for memory-only), validation on 2,560 characters, NO test evaluation, two
    learning rates, seed 1."""
    out = []
    for name, args in cells:
        if stage == "tune" and not any(f"lr{lr:g}" in name for lr in LR_GRID[:2]):
            continue
        if stage == "ladder" and not name.endswith("_s1"):
            continue
        a = list(args)
        a[a.index("--tokens") + 1] = "8192" if "memory" in a else "4096"
        for flag in ("--val_chars", "--final_val_chars"):
            a[a.index(flag) + 1] = "2560"
        a[a.index("--test_chars") + 1] = "0"
        out.append((name, a))
    return out


def prep() -> None:
    import memcore.train_gpu as tg
    from memcore.data import load_text8
    from memcore.train import get_memory
    t0 = time.time()
    x = load_text8()
    mem = get_memory(x, tuple(range(1, 9)), 22)
    tg.build_rows(mem, x)
    print(f"prep done in {time.time() - t0:.0f}s (memory + rows in {tg.CACHE_DIR})", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["prep", "tune", "ladder", "all", "list"], required=True)
    ap.add_argument("--out", default=os.environ.get("SCALE_OUT", "results/memcore_scale_PR-2026-11-29-01"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true", default=os.environ.get("SCALE_SMOKE") == "1")
    a = ap.parse_args(argv)
    sm = (lambda c, s: smoke(c, s)) if a.smoke else (lambda c, s: c)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.stage == "list":
        ch = {"tf": 1e-3, "hybrid": 1e-3}
        for n, args in tune_cells() + ladder_cells(ch) + sensitivity_cells(ch):
            print(n, " ".join(args))
        return
    if a.stage in ("prep", "all"):
        prep()
    failed = []
    if a.stage in ("tune", "all"):
        tune(out, a.workers, a.device, sm(tune_cells(), "tune"), extend=not a.smoke)
    if a.stage in ("ladder", "all"):
        choice = tune(out, a.workers, a.device, sm(tune_cells(), "tune"), extend=not a.smoke)
        failed += run_cells(sm(ladder_cells(choice), "ladder"), out, a.workers, a.device)
        failed += run_cells(sm(sensitivity_cells(choice), "ladder"), out, a.workers, a.device)
    if failed:
        print(f"FAILED CELLS (after one retry): {failed}", flush=True)
        raise SystemExit(3)


if __name__ == "__main__":
    main()
