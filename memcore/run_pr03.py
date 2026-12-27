"""Runs PR-2026-11-14-03 end to end, in order, each step a subprocess with its own log:
  1. calibration (memcore.energy_bench_v3, fused port for the MemCore arm, frequency logging)
  2. operating points by the frozen rule (memcore.energy_verdict_v3.pick, "min_energy")
  3. the three E3 live runs (memcore.train_energy_v3, seed 5) at those thread counts
  4. the verdict (memcore.energy_verdict_v3)
Start detached so it survives a closed session:
    python -m memcore.run_pr03
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from memcore.energy_verdict_v3 import OUT, pick

REPO = Path(__file__).resolve().parent.parent
CAL_DIR = REPO / "results" / "exploratory" / "energy_2026-11-14"
CAL = CAL_DIR / "calibration_v3.json"
COMMON = ["--val_chars", "50000", "--final_val_chars", "200000", "--test_chars", "1000000", "--orders", "1-8",
          "--bits", "22"]
RECIPES = {
    "hybrid_128x4": ("e3_hybrid_128x4_2M_s5", ["--arm", "hybrid", "--lr", "1e-3", "--lr_mem", "0.03", "--tokens", "2000000",
                                               "--seed", "5", "--d", "128", "--layers", "4", "--batch", "8"]),
    "tf_128x4": ("e3_tf_128x4_2M_s5", ["--arm", "tf", "--lr", "2e-3", "--tokens", "2000000", "--seed", "5",
                                       "--d", "128", "--layers", "4", "--batch", "8"]),
    "memory_only": ("e3_memory_only_3M_s5", ["--arm", "memory", "--tokens", "3000000", "--lr", "0.03", "--wd", "0",
                                             "--warmup", "20", "--seed", "5", "--batch", "32"]),
}


def step(name: str, args: list, log: Path) -> None:
    with open(log, "w", encoding="utf-8") as f:
        f.write(f"# {time.strftime('%Y-%m-%dT%H:%M:%S')} {' '.join(args)}\n")
        f.flush()
        rc = subprocess.call([sys.executable, "-u", *args], cwd=REPO, stdout=f, stderr=subprocess.STDOUT)
    status = {"step": name, "rc": rc, "when": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(OUT / "progress.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(status) + "\n")
    if rc != 0:
        raise SystemExit(f"{name} failed with exit code {rc}; see {log}")


def verify_freeze() -> None:
    """Abort unless REGISTRATION.json exists and every recorded file still has its recorded hash."""
    from memcore.register import main as register
    if not (OUT / "REGISTRATION.json").exists():
        raise SystemExit("REGISTRATION.json missing: freeze first (python -m memcore.register ...)")
    rep = register(["--out", str(OUT.relative_to(REPO)), "--verify"])
    if not rep["unchanged"]:
        raise SystemExit(f"frozen files changed: {rep['changed_files']}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "live").mkdir(exist_ok=True)
    verify_freeze()
    if not CAL.exists():
        step("calibration", ["-m", "memcore.energy_bench_v3", "--arms", "tf_128x4,hybrid_128x4,memory_only",
                             "--threads", "1,2,4,8", "--window", "30", "--rounds", "3", "--build",
                             "--name", "calibration_v3"], CAL_DIR / "calibration_v3.log")
    cal = json.loads(CAL.read_text(encoding="utf-8"))
    for arm, (name, recipe) in RECIPES.items():
        c = pick(cal, arm, "min_energy")
        if c is None:
            raise SystemExit(f"no configuration <= 20 W for {arm}")
        if (OUT / "live" / f"{name}.energy.json").exists():
            continue
        step(f"e3_{arm}", ["-m", "memcore.train_energy_v3", "--threads", str(c["threads"]), "--name", name, "--",
                           *recipe, *COMMON], OUT / "live" / f"{name}.log")
    step("verdict", ["-m", "memcore.energy_verdict_v3", "--calibration", str(CAL)], OUT / "verdict.log")


if __name__ == "__main__":
    main()
