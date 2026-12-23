# PR-2026-11-14-03 — Training under a 20-watt cap, second attempt: fused memory port, energy-optimal operating point

**Lane: LANE-CLAIM.** Written and frozen BEFORE the calibration of this registration is started.
Registry row: [`INDEX.md`](INDEX.md). Predecessor: PR-2026-11-14-02 (same question; E1/E2 failed).

## 0. What is different from PR-2026-11-14-02, and why (written knowing its results)

PR-2026-11-14-02 failed E1 (0.655) and E2 (0.143). Its post-hoc analysis found that the Transformer is
genuinely cheaper per step at 8 threads on this machine (reproduced three times) while MemCore was
*slower* at 8 threads than at 4. Profiling after that verdict (`memcore/exp_profile_step.py`; timing
only, no energy; §8) showed that the memory lookup is only ~2.5–5% of a MemCore step and that the
cost sits in the memory **port** (`Smoother`): ~150 small tensor operations per forward plus their
autograd backward, which cost more with more threads. This registration changes exactly two things:

1. **MemCore's port is the fused port** `memcore/fastport.py` (`FastSmoother`): the same parameters,
   the same formula and forward operation order, computed for all orders at once, with a hand-written
   backward. Equivalence is tested (`tests/test_memcore_fastport.py`: outputs to float32 rounding,
   gradients to ~1e-5, float64 gradcheck, full-model logits and gradients, non-integer counts).
   Whether it also *trains* to the same quality is checked live by E3 (one seed; §2). The Transformer
   arm and the memory-only arm are built exactly as in PR-2026-11-14-02 (the fused backward was slower
   for the memory-only arm in timing, so it is not used there).
2. **Operating-point rule:** each arm runs at the calibrated thread count with the **lowest median
   energy per training token** among those whose median incremental package power is ≤ 20 W; any
   configuration within 5% of that lowest value counts as tied, and among tied ones the one with the
   highest throughput is chosen. PR-2026-11-14-02 used "fastest under 20 W", which is not the
   energy question the owner asked.

What the new rule does to PR-2026-11-14-02's own calibration (computed before this freeze,
`results/exploratory/energy_2026-11-14/pr02_calibration_under_v3_rules.json`):

| Rule on PR-02 data | MemCore 128×4 | TF 128×4 | memory-only | E1 | E2 |
|---|---|---|---|---|---|
| fastest (PR-02, reproduced) | 4 thr, 1015 J/Mtok | 8 thr, 473 | 4 thr, 96 | 0.655 | 0.143 |
| **lowest energy, 5% ties (this registration)** | **8 thr, 865** | **8 thr, 473** | **2 thr, 87** | **0.559** | **0.136** |
| all arms at 1 / 2 / 4 threads (reported only) | 1356 / 1147 / 1015 | 1066 / 981 / 904 | 91 / 87 / 96 | 0.383 / 0.345 / 0.390 | 0.060 / 0.063 / 0.085 |
| all arms at 8 threads (reported only) | 865 | 473 | 119 (over 20 W) | 0.559 | 0.161 |

So the rule moves MemCore to 8 threads and memory-only to 2, and **by itself rescues neither bar**.
MemCore's 8-thread rounds in PR-02 were very spread (1.77 / 0.76 / 1.85 J/step); the bars use the
least favourable round. The equal-thread variants, which would pass on PR-02 data, are **not** the
rule: equal threads is not obviously fairer when the Transformer is genuinely efficient at 8 threads;
they are reported (§5). **No operating-point rule will be changed again in this line of work without a
new registration.**

Everything else — counters, increment method, windows, rounds, pinning, least/most favourable rounds,
thresholds, token budgets, quality source — is unchanged.

## 1. Measurement

As PR-2026-11-14-02 §1: CPU package energy from RAPL via Windows Energy Meter (`memcore/energy.py`);
increments over interleaved idle windows (30 s work, 15 s idle on each side, 3 rounds, arms alternating
order per round); threads pinned to physical cores 4–7 then 0–3. Calibration:
`python -m memcore.energy_bench_v3 --arms tf_128x4,hybrid_128x4,memory_only --threads 1,2,4,8 --window 30 --rounds 3 --build --name calibration_v3`
(`energy_bench.py` unchanged; the wrapper builds the MemCore arm with the fused port, records the port
class of every built model, the window times and the 1 Hz processor frequency, `memcore/freqlog.py` —
frequency reported only). Memory counting pass: measured once, 1 thread, as before.

Known calibration/recipe difference (as in PR-2026-11-14-02): the calibration steps use one AdamW
parameter group (`energy_bench.make_arm`), the training recipe uses a separate group for the port's
parameters and weight decay 0.1; the optimizer's compute is a negligible part of a step. E3 measures
the real recipe.

## 2. Bars (thresholds identical to PR-2026-11-14-02)

E(arm, N) = N × (J per token at the arm's operating point) [+ counting pass for memory arms], least
favourable calibration round for the memory arms, most favourable for the Transformer.

* **E1** — E(MemCore 128×4 with fused port, 2M) ≤ 0.5 × E(TF 128×4, 8M). Quality premise: MemCore@2M
  1.6548 < TF@8M 1.9766 (PR-2026-11-13-01 B2).
* **E2** — E(memory-only: counting + 40 scalars on 3M tokens) ≤ 0.1 × E(TF 128×4, 8M).
* **E1-live / E2-live** — the same two ratios recomputed from the E3 runs' *measured* training-phase
  energy per token (MemCore: 2M × J/token + counting pass; memory-only: 3M × J/token + counting pass;
  TF: 8M × J/token of its 2M-token run). Same thresholds (0.5, 0.1). These guard against E3's ±30%
  tolerance being wider than E1's margin.
* **E3** — three live, energy-logged runs at the operating points chosen by the rule, fresh seed 5,
  registered recipes (`memcore/train_energy_v3.py`): MemCore 128×4 (fused port) 2M tokens, TF 128×4
  2M tokens, memory-only 3M tokens. Each must (a) run at the rule's thread count, (b) build the
  registered port (MemCore: `FastSmoother`; memory-only: `Smoother`), (c) average ≤ 20 W incremental
  package power over its training phase, (d) land within ±30% of tokens × median calibrated J/token,
  (e) reach test BPC within its band, fixed here: MemCore 1.6548 ± 0.012 (≈ 3.5 sd of the registered
  seeds, sd 0.0034), TF 2.2903 ± 0.05 (≈ 3 sd, sd 0.0167), memory-only 1.6783 ± 0.005 (sd 0.0004). A
  band failure is reported as such, even if it may be seed noise.

**Training-phase energy (fixed here in advance):** with G = package energy during the whole training
call, G_eval = package energy during the evaluation calls inside it (each metered separately),
S and S_eval their durations, and B = mean package power of the 60-second idle windows immediately
before and after the run: training-phase J = (G − G_eval) − B × (S − S_eval); its power = that ÷
(S − S_eval). This is `memcore/train_energy_v2.py`'s definition (introduced in PR-2026-11-14-02's
14:48 addendum, there written after E1/E2 were known — here it is fixed before any data). The
calibration measures training steps only, so a whole-run prediction cannot be made from it; whole-run
energy is reported, not gated.

Recipes (as registered in PR-2026-11-13-01; all with `--val_chars 50000 --final_val_chars 200000 --test_chars 1000000 --orders 1-8 --bits 22 --seed 5`):
MemCore `--arm hybrid --lr 1e-3 --lr_mem 0.03 --tokens 2000000 --d 128 --layers 4 --batch 8`;
TF `--arm tf --lr 2e-3 --tokens 2000000 --d 128 --layers 4 --batch 8`;
memory-only `--arm memory --tokens 3000000 --lr 0.03 --wd 0 --warmup 20 --batch 32`.

## 3. Verdict (precedence fixed)

Two separate claims:
* **Claim 1 — MemCore trains to better quality for ≤ half the energy:** bars E1 and E1-live; checks
  E3-MemCore and E3-TF.
* **Claim 2 — the memory alone, for ≤ a tenth:** bars E2 and E2-live; checks E3-memory-only and E3-TF.

For each claim: **FAIL** if any of its bars fails (a FAIL is never relabelled); otherwise
**NOT-ESTABLISHED** if any of its E3 checks fails or a run is missing; otherwise **CLAIMED**.
Computed by `python -m memcore.energy_verdict_v3 --calibration results/exploratory/energy_2026-11-14/calibration_v3.json`.
E3 is a reproducibility check of the calibration on the same machine and counters; it cannot detect a
bias that the calibration and the live runs share (§6).

## 4. Predictions (stated in advance; not gated)

E1 = (976 × J_M + 201 J) / (3906 × J_T) ≈ 0.25 × J_M / J_T + 201 / (3906 × J_T), with J_M the
least favourable and J_T the most favourable J/step. In the interleaved timing (§8) a fused-port
MemCore step at 8 threads took 121 ms (median; rounds 115–153) vs TF 106 ms → time ratio ≈ 1.15. If
power at 8 threads were equal, and with PR-02's round spread (MemCore max/median ≈ 1.04, TF
min/median ≈ 0.95), J_M / J_T ≈ 1.15 × 1.10 ≈ 1.26; with J_T ≈ 0.92 J the counting term is ≈ 0.056 →
**E1 ≈ 0.37**. If MemCore's power at 8 threads is ~25% higher than TF's (as with the old port: 12.4 vs
10.0 W), J_M / J_T ≈ 1.58 → **E1 ≈ 0.45**. Prediction: **E1 passes (0.35–0.45), with real
uncertainty** — the 8-thread timing advantage rests on 3 rounds whose ranges overlap, and the rule may
choose another thread count. **E2 is expected to FAIL** (~0.13–0.14; the memory-only arm is unchanged)
unless the Transformer's energy comes out higher than in PR-02. E3 expected to pass.

## 5. Reported, not gated

The same bars under PR-2026-11-14-02's "fastest" rule and with all arms at 1, 2, 4 and 8 threads;
per-round values and spread; port class of every built model; mean processor frequency per window and
per configuration; the quality-versus-energy table for registered cells (fused-port energy for MemCore
128×4 cells); whole-run (evaluation-included) energies of the E3 runs.

## 6. Honest limits — NOT claimed even on a pass

As PR-2026-11-14-02 §4: package increment only (no DRAM chips, board, power supply); not a 20 W
computer; one shared desktop CPU whose background load drifts (increments moved ~25% between sessions
in PR-2026-11-14-02); MemCore's core is still trained by backprop; quality claims are those of
PR-2026-11-13-01 (text8 characters, ~0.8M parameters) plus one live seed per arm. Energy for budgets
other than 2M/3M tokens is linear extrapolation from the calibration (E1-live extrapolates the TF run
from 2M to 8M tokens). E3 and E-live use the same machine, counters and thread choices as the
calibration, so they cannot detect a bias the calibration shares (for example, whatever made the
Transformer cheap at 8 threads in PR-02).

## 7. Artifacts

`results/exploratory/energy_2026-11-14/calibration_v3.json` (+ `.windows.json`, `.log`) →
`results/memcore_energy_PR-2026-11-14-03/`: `energy_verdict.json`, `live/` (E3 records, frequency
samples and built-model records, run JSONs, logs), `progress.jsonl`, `REGISTRATION.json` (SHA-256 of
this document and the code below, written before the calibration starts; the runner refuses to start
unless every hash still matches), `RUN_LOG.md`.

The whole sequence (freeze check → calibration → operating points by the rule → the three E3 runs →
verdict) is run by `python -m memcore.run_pr03`, started as a detached process.

Code frozen with this document: `memcore/run_pr03.py`, `memcore/fastport.py`, `memcore/energy_bench_v3.py`,
`memcore/train_energy_v3.py`, `memcore/energy_verdict_v3.py`, `memcore/freqlog.py`,
`tests/test_memcore_fastport.py`, and the unchanged `memcore/energy.py`, `energy_bench.py`,
`train_energy_v2.py`, `train_energy.py`, `train.py`, `model.py`, `memory.py`, `data.py`, `register.py`.

## 8. Disclosures

* All of PR-2026-11-14-02 (calibration, verdict, post-hoc probe) was known when this was written.
* Timing benchmarks (no energy counters) were run and read before freezing:
  `results/exploratory/energy_2026-11-14/profile_step.json` (old port, single pass) and
  `profile_step_ab.json` (interleaved A/B, 3 rounds, 20 steps each; step totals in ms per round):
  4 threads — old port 126.9 / 132.6 / 129.6, fused 122.5 / 132.4 / 135.1, TF 98.0 / 105.9 / 116.0,
  memory-only 49.3 / 49.6 / 57.8 (fused 50.9 / 64.7 / 60.5); 8 threads — old port 148.0 / 133.7 /
  145.1, fused 121.4 / 115.1 / 152.5, TF 111.0 / 105.8 / 98.9, memory-only 52.2 / 53.8 / 49.7 (fused
  51.1 / 61.6 / 55.0). The 8-thread advantage of the fused port is from n = 3 overlapping rounds and is
  not robust. A first fused-port profile — of an earlier, autograd-only version of the port, not
  interleaved — was deleted after being superseded; its numbers are in the session transcript.
* Smoke runs of the new wrappers (calibration: 2-second windows, 1 thread, MemCore and memory-only;
  live runs: 20k tokens, 2 threads, MemCore and memory-only, twice) were made to check that they run
  and record the right port; their energy numbers were not printed or read; outputs were deleted.
* Two Haiku reviews (design; code vs document) were run on a first draft; this version incorporates
  their findings (live bars, precedence, tie margin, PR-02 table, background definition, port records,
  freeze check, derivation of the prediction, per-round timing).
* The commit step is owner-gated; the freeze is evidenced by SHA-256 hashes only.

## ADDENDUM 2026-11-14 ~17:30: outcome

*Everything above is unchanged (`REGISTRATION_VERIFY.json` 17:21:30: all 17 frozen files unchanged).
Computed by the frozen `memcore/energy_verdict_v3.py` at 17:21:03
(`results/memcore_energy_PR-2026-11-14-03/energy_verdict.json`, `verdict.log`).*

**Status: Claim 1 FAIL, Claim 2 FAIL.**

Operating points chosen by the rule (median J per million training tokens, median incremental W):
MemCore 128×4 (fused port) 4 threads, 884 J/Mtok, +14.9 W; TF 128×4 8 threads, 657 J/Mtok, +8.2 W;
memory-only 2 threads, 86 J/Mtok, +10.9 W. Counting pass 323.2 J (201.3 J in PR-02).

| Bar | Value | Required | Result |
|---|---|---|---|
| E1 (calibration) | 2,173.8 J / 3,096.6 J = **0.702** | ≤ 0.5 | **FAIL** |
| E1-live | 1,473.8 J / 4,438.9 J = **0.332** | ≤ 0.5 | pass |
| E2 (calibration) | 629.7 J / 3,096.6 J = **0.203** | ≤ 0.1 | **FAIL** |
| E2-live | 628.6 J / 4,438.9 J = **0.142** | ≤ 0.1 | **FAIL** |

| E3 run (seed 5) | Threads | Training-phase J (predicted) | W | Test BPC (band) | Result |
|---|---|---|---|---|---|
| MemCore 128×4, fused port, 2M | 4 | 1,150 (1,768; **−35%**) | 7.2 | 1.6532 (1.6428–1.6668) | **fail** (energy outside ±30%) |
| TF 128×4, 2M | 8 | 1,109 (1,314; −16%) | 7.0 | 2.3251 (2.2403–2.3403) | pass |
| memory-only, 3M | 2 | 305 (257; +19%) | 8.1 | 1.6783 (1.6733–1.6833) | pass |

All three runs built the registered port. Whole runs including evaluation: 1,690 / 1,535 / 460 J.

**Predictions (§4) against the outcome.**

| Item | Predicted | Outcome |
|---|---|---|
| E1 | pass, 0.35–0.45 | calibration **0.702 (missed)**; live 0.332 |
| E2 | fail, ~0.13–0.14 | 0.203 / live 0.142 (fail, as predicted; worse than predicted on calibration) |
| E3 | all pass | MemCore **failed** (energy −35%); TF and memory-only passed |
| Fused port at 8 threads | faster than old port | not observable: MemCore at 8 threads measured 1,481 J/Mtok (median; 63 / 121 / 124 steps per window) against 865 J/Mtok with the old port in PR-02, and the rule chose 4 threads |

**What decided it (facts; causes not measured).** The calibration was much noisier than PR-02's:
idle-window package power ranged 43.1–55.6 W (PR-02: 43.8–52.8 W), comparable to the 8–15 W
increments being measured. Round-to-round spread (max/min J/step) was 2.4× and 3.9× for TF at 4 and 8
threads and 2.1–2.6× for every arm at 8 threads, but ≤ 1.3× for MemCore and memory-only at 4 threads
and ≤ 1.25× for every arm at 1–2 threads. TF at 8 threads: 0.79 / 3.08 / 1.35 J/step at 8.7 / 4.4 /
6.1 steps/s. At 8 threads the package increment was *below* the increment of the cores themselves for
TF (8.15 vs 9.09 W) and MemCore (11.42 vs 12.18 W), i.e. the rest of the package drew less during work
windows than during idle windows — another sign that these increments mix in changes of the other
software's load. The bars take the least favourable round for the memory arms and the most favourable
for TF, so with this spread they are set by single rounds: TF's 0.79 J/step round sets E(TF@8M). With
median rounds the same rule gives E1 0.398 and E2 0.110 (not gated). The counting pass measured
323.2 J against 201.3 J in PR-02 (+60%, measured once); it is about half of E2 (without it E2 would
be 0.099, E2-live 0.069). These patterns are consistent with competition from the machine's other
software for the cores, but per-process load was not logged, so that cause is not established.
Effective frequency (package-wide, 1 Hz): work windows at 1–2 threads 4,378–4,390 MHz versus 4,290–
4,294 MHz at 4–8 threads, about 2% lower — which weakens the "lower clocks and voltage" explanation
offered after PR-2026-11-14-02.

**The MemCore live run's −35% miss.** Its training phase took 160 s at +7.2 W, against ~121 s and
+14.9 W implied by the calibration: slower, at half the extra power. The background during the live
runs was ~58 W. Why the increment halved is not known. If MemCore's live energy had equalled its
prediction (1,768 J), E1-live would have been 0.471 — still under 0.5, but close.

**What it does show — and what it does not.** (i) The fused port trains to the registered quality
(1.6532 vs registered mean 1.6548; one seed). (ii) In the live runs MemCore (4 threads) and TF
(8 threads) used about the same energy per token (1,150 vs 1,109 J per 2M tokens; MemCore ~4% more):
**no per-token energy advantage was measured.** E1-live (0.332) rests on the quality comparison of
PR-2026-11-13-01 (MemCore@2M 1.6548 vs TF@8M 1.9766, i.e. better quality with a quarter of the
tokens), on linear extrapolation of one 2M-token TF run to 8M tokens, and on one seed per arm.
(iii) The equal-thread variants of the calibration (not gated) do not agree in sign: E1 0.392 / 0.325 /
0.628 / 1.856 and E2 0.076 / 0.075 / 0.174 / 0.413 at 1 / 2 / 4 / 8 threads. (iv) **On this shared
desktop the measurement is not precise enough to decide a factor-of-two energy claim under the
least/most-favourable-round convention.** None of this changes the verdict: both claims FAIL by the
frozen precedence, and no rule is changed after the fact.

*This paragraph block was revised ~17:45 after an automated audit (two Haiku reviewers): it now scores
the predictions, lists all equal-thread variants, reports the median-based values, the counting-pass
change, the package-below-core anomaly and the live run's power and time, and no longer states the
contention cause or a "token advantage = energy advantage" conclusion as established.*

Reported, not gated (`reported_not_gated` in the verdict file): "fastest" rule (all at 4 threads)
E1 0.628 / E2 0.174; all arms at 1 thread 0.392 / 0.076; 2 threads 0.325 / 0.075; 4 threads 0.628 /
0.174; 8 threads 1.856 / 0.413.
