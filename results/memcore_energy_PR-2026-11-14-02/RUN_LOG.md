# RUN_LOG — PR-2026-11-14-02 (training under a 20 W cap)

All times 2026-11-14, local. Machine: Ryzen 7 PRO 5750G (8 cores), shared desktop; package power with no
training ~47–65 W from other software. Energy: RAPL package counters via Windows "Energy Meter" (PDH),
`memcore/energy.py`.

| Time | Event |
|---|---|
| before 13:48 | 4-second smoke test of `memcore/energy_bench.py` (disclosed in §7 of the registration; not used). |
| 13:46:22 | Calibration started (the `when` field of `calibration.json` is stamped at start): 5 arms × threads {1,2,4,8} × 3 rounds of 30 s work / 2×15 s idle, plus the memory counting pass (1 thread) → `results/exploratory/energy_2026-11-14/calibration.json` (+ `.log`); finished ~14:40. |
| 13:48:32 | Registration frozen while the calibration was running, before any of its output was read: `docs/preregistry/2026-11-14-memcore-energy-20w.md`, `memcore/energy_bench.py`, `energy_frontier.py`, `energy_verdict.py`, `train_energy.py` hashed → `REGISTRATION.json`. |
| 14:47 | `python -m memcore.energy_frontier` → `frontier.json`. E1/E2 quantities computed with the frozen rule: both FAIL. |
| 14:48:43 | Addendum (E3 scope = training phase only; evaluation calls metered separately) + `memcore/train_energy_v2.py` hashed → `AMENDMENT_HASHES.json`. Written after E1/E2 were known, before any E3 run. |
| 14:48–14:59 | E3 live runs, seed 4, 2M tokens, registered recipe: MemCore 128×4 at 4 threads, then TF 128×4 at 8 threads (`live/`). |
| 14:59:19 | `python -m memcore.energy_verdict` → `energy_verdict.json`: E1 FAIL (0.655), E2 FAIL (0.143), E3 PASS only under the 14:48 amendment (training-phase scope; under the frozen whole-run scope E3 fails, +64% / +63%); all_pass false. |
| 15:01:40 | EXPLORATORY, post-hoc: `memcore/exp_sparse_core.py` (validation split) → `results/exploratory/energy_2026-11-14/sparse_core_hybrid_128x4_8M_s1.json`. |
| 15:03:29 | EXPLORATORY, post-hoc: `memcore/energy_posthoc.py` → `results/exploratory/energy_2026-11-14/posthoc_sensitivity.json`. |
| 15:03:01–~15:16 | EXPLORATORY, post-hoc (the `when` stamp of `displacement.json` is the run's start; the posthoc arithmetic above ran while it was in its first idle window): `memcore/exp_displacement.py` (does an 8-thread run push other software off the CPU?) → `results/exploratory/energy_2026-11-14/displacement.json` (+ `.log`). A 4-second smoke run of it was made first and its output deleted. |
| 15:12 | Two read-only Haiku audits of the writeup (numbers; claims). Acted on: one wrong BPC (1.639 → 1.638), rounding, RUN_LOG timestamps, DRAM arithmetic; **E3 now reported as passing only under the 14:48 scope amendment** (frozen whole-run scope: +64% / +63%, fail); extrapolated cells marked; hash check (all frozen code unchanged; only the registration document changed, by its addenda); the live MemCore run loaded its memory from cache. |
| 15:12 | Stated BEFORE running a held-out repeat of the sparse-core check (validation characters 500,000–1,000,000, same fixed τ grid): expect at τ = 0.98 a loss ≤ 0.001 BPC versus MemCore with the core used at ≤ 82% of positions, and at τ = 0.80 a loss ≤ 0.006 BPC with the core at ≤ 63%. |
| ~15:16 | Displacement probe finished → `displacement.json`. Result: **hypothesis not supported** (details below). |
| ~15:16 | Held-out sparse-core repeat (`--offset 500000`) → `sparse_core_hybrid_128x4_8M_s1_off500000.json`: τ = 0.98 → core at 76.9%, loss 0.0001 BPC (1.4733 vs 1.4732); τ = 0.80 → core at 57.6%, loss 0.0057. **Both stated expectations held** (the second narrowly). |
| 15:18 | Report, README, INDEX row and the outcome addendum revised: the 8-thread value is no longer called an artifact. |

## Calibration summary (median of 3 rounds; incremental package power)

| Arm | 1 thr | 2 thr | 4 thr | 8 thr | 20 W config (frozen rule) |
|---|---|---|---|---|---|
| TF 128×4 (B=8) | 8.7 W, 2.18 J/step | 15.0 W, 2.01 | 18.0 W, 1.85 | 10.0 W, 0.97 | 8 thr, 473 J per M tokens |
| MemCore 128×4 (B=8) | 9.8 W, 2.78 | 15.0 W, 2.35 | 16.9 W, 2.08 | 12.4 W, 1.77 | 4 thr, 1015 J/Mtok |
| TF 64×2 | 10.2 W, 0.55 | 14.1 W, 0.47 | 17.4 W, 0.47 | 16.0 W, 0.48 | 4 thr, 229 J/Mtok |
| MemCore 64×2 | 7.4 W, 0.58 | 14.3 W, 0.75 | 17.5 W, 0.79 | 17.9 W, 0.93 | 4 thr, 385 J/Mtok |
| Memory only (B=32) | 6.9 W, 0.74 | 10.7 W, 0.71 | 17.6 W, 0.78 | 20.6 W, 0.98 | 4 thr, 96 J/Mtok |

Memory counting pass (90M characters, 1 thread): 26.2 s, +7.7 W, **201 J**.

## Anomaly noticed before E3 (not anticipated by the registration) — hypothesis below SUPERSEDED by the probe result

TF 128×4 at 8 threads: incremental power 10.0 W versus 18.0 W at 4 threads, at almost the same speed
(10.1 vs 9.8 steps/s). Twice the busy cores, no speed-up, half the extra power is not a plausible
efficiency gain. Working hypothesis: with all 8 physical cores taken, the machine's other software is
pushed off the CPU or delayed, which lowers the "work" window's power and raises the following "idle"
window's, so "work minus idle" under-counts. The frozen rule was applied unchanged; the probe in
`memcore/exp_displacement.py` was written afterwards to test the hypothesis.

## Probe result (post-hoc, exploratory) — the hypothesis is NOT supported

Medians of 3 rounds, 30 s work / 2×15 s idle, same pinning as the calibration:

| Arm @ threads | Incremental W | J/step | Steps/s | Other software, logical CPUs: idle → during work | Package W during work (absolute) |
|---|---|---|---|---|---|
| TF 128×4 @4 | +13.3 | 1.50 | 8.7 | 4.17 → 4.93 | 67–68 |
| TF 128×4 @8 | +7.8 | 0.88 | 9.1 | 3.98 → 4.80 | 59–61 |
| MemCore 128×4 @4 | +11.7 | 1.59 | 7.3 | 4.15 → 4.57 | 65–66 |
| MemCore 128×4 @8 | +10.3 | 1.38 | 6.6 | 4.36 → 4.72 | 60–65 |

* The other software's CPU time rises during training at both thread counts; it is not displaced.
* The package's absolute power is lower with TF at 8 threads than at 4, with similar idle baselines
  (~50–55 W), so the low increment is not produced by the idle windows.
* The 8-thread TF value reproduced for the third time (calibration 0.97, live E3 run, probe 0.88 J/step).
* Plausible but unmeasured cause: lower clocks and voltage with all cores busy (frequency not logged);
  on a shared package part of that saving may accrue to the other software and cannot be separated.
* MemCore is slower at 8 threads than at 4 here too; its memory lookup (`memcore/memory.py`) is
  single-threaded NumPy — plausible bottleneck, not profiled.
* The increments drift with machine load: TF @4 was +18.0 W in the calibration and +13.3 W here.
