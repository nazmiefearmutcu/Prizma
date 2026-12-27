# RUN_LOG — PR-2026-11-14-03 (20 W cap, second attempt: fused port, lowest-energy operating point)

All times 2026-11-14, local. Same machine as PR-2026-11-14-02 (Ryzen 7 PRO 5750G, shared desktop).

| Time | Event |
|---|---|
| ~15:25 | Owner: "sıradakine geç" (go on to the next lever). Planned lever: multi-threaded memory lookup. |
| ~15:30 | `memcore/exp_profile_step.py` (timing only) → `results/exploratory/energy_2026-11-14/profile_step.json`: lookup ≈ 5% of a MemCore step; the port (Smoother) is the cost and grows with threads. Planned lever dropped; fused port written instead. |
| ~15:45–16:00 | `memcore/fastport.py` (first an autograd-only vectorised version, then a hand-written backward), `tests/test_memcore_fastport.py` (12 tests pass). Interleaved A/B timing → `profile_step_ab.json`. |
| ~16:00–16:20 | Wrappers written (`energy_bench_v3.py`, `train_energy_v3.py`, `energy_verdict_v3.py`, `freqlog.py`, `run_pr03.py`); smoke runs (outputs unread and deleted); PR-02 data evaluated under the new rules → `pr02_calibration_under_v3_rules.json`. |
| ~16:20 | Two Haiku reviews of the draft registration (design; code vs document); findings incorporated (live bars, precedence, 5% tie margin, PR-02 table, background definition, port records, freeze check in the runner). |
| 16:28:31 | **Frozen**: `REGISTRATION.json` (17 files). INDEX row added (REGISTERED). |
| 16:28:37 | Detached runner started (`python -m memcore.run_pr03`, pid 30472); freeze check `unchanged: true`; calibration started. |
| ~17:00 | While the 8-thread phase was running, the step counts (not the energy columns) of the log were looked at: MemCore made 63 steps in its first 8-thread window (≈2 steps/s vs ≈8 at 4 threads). One energy figure of that line was seen in passing. Nothing was changed. |
| 17:05:53 | Calibration finished → `calibration_v3.json` (+ `.windows.json`, `.log`). Rule: MemCore 4 thr, TF 8 thr, memory-only 2 thr. Counting pass 323.2 J. |
| 17:12:06 | E3 MemCore (fused port, 4 thr, seed 5) finished: 1,150 J training phase (predicted 1,768), test 1.6532. |
| 17:18:00 | E3 TF (8 thr) finished: 1,109 J (predicted 1,314), test 2.3251. |
| 17:21:03 | E3 memory-only (2 thr) finished: 305 J (predicted 257), test 1.6783. Verdict: **Claim 1 FAIL, Claim 2 FAIL** (E1 0.702, E1-live 0.332, E2 0.203, E2-live 0.142). |
| 17:21:30 | `register --verify`: all 17 frozen files unchanged. |

## Notes

* Background package power during idle windows drifted 43.1–55.6 W in the calibration and was ~58 W
  during the live runs (PR-02 calibration: 43.8–52.8 W).
* Round-to-round spread (max/min J/step): TF 2.4× at 4 threads and 3.9× at 8 (TF @4: 1.58 / 2.10 /
  0.89 J/step; TF @8: 0.79 / 3.08 / 1.35 J/step at 8.7 / 4.4 / 6.1 steps/s); every arm 2.1–2.6× at 8
  threads; MemCore and memory-only ≤ 1.3× at 4 threads; every arm ≤ 1.25× at 1–2 threads.
* At 8 threads the package increment was below the cores' own increment (TF 8.15 vs 9.09 W; MemCore
  11.42 vs 12.18 W).
* ~17:45: automated audit (two Haiku reviewers) of the outcome write-up; corrections applied to the
  addendum, report §14, README, INDEX (prediction record, all equal-thread variants, median-based
  values, counting-pass change, live run's power/time, hedged causes, no "token advantage = energy
  advantage" claim).
* Effective processor frequency (1 Hz samples): median 4,378 / 4,390 / 4,290 / 4,294 MHz in work
  windows at 1 / 2 / 4 / 8 threads; ~4,370–4,390 MHz in idle windows.
