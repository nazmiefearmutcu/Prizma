# PR-2026-11-14-02 — Training under a 20-watt cap: quality per joule, MemCore vs Transformer

**Lane: LANE-CLAIM.** Written and frozen while the energy calibration was running and BEFORE any of its
results were looked at (one disclosed exception, §7). Registry row: [`INDEX.md`](INDEX.md).

## 0. Question

The owner's goal: "a model that can be trained at 20 watts, as the brain runs on 20 watts". This
registration turns that into a measurement: **how much CPU energy does it take to train each model to a
given quality, when the training is not allowed to draw more than 20 W?**

## 1. Measurement

* Energy = the CPU's RAPL counters read through Windows' Energy Meter interface (`memcore/energy.py`;
  units checked against Windows' own power reading: cumulative picowatt-hours, milliseconds).
* Domain: the whole CPU package (cores, caches, memory controller, fabric, integrated GPU). Not
  measured: DRAM chips, motherboard, other components, power-supply losses. The machine runs other
  software (~55–65 W package with no training), so all figures are **increments**: work windows
  alternate with idle windows of half their length on each side (`memcore/energy_bench.py`; windows
  30 s, 3 rounds, threads pinned to physical cores 4–7 then 0–3, one logical CPU per core).
* "Runs at 20 W" = median incremental package power ≤ 20 W. For each arm the **20 W configuration** is
  the thread count in {1, 2, 4, 8} with the highest throughput that satisfies this.
* Training energy of a model = tokens × (J per token at its 20 W configuration) + the memory's counting
  pass (measured once, 1 thread) for every arm that uses the memory.
* Quality = the registered test BPC of PR-2026-11-13-01 cells (3-seed means). Quality depends on tokens,
  not on how many cores trained them; check E3 verifies the mapping with live, energy-logged runs.

## 2. Bars

Let E(arm, N) be the training energy of arm at N gradient tokens at its 20 W configuration. To be robust
to calibration noise, every bar is evaluated with the **least favourable** calibration round for MemCore
(the round with its highest J/step and the counting pass's measured energy) and the most favourable round
for the Transformer (its lowest J/step).

* **E1 — better quality for at most half the energy.** E(MemCore 128×4, 2M) ≤ 0.5 × E(TF 128×4, 8M).
  (MemCore@2M's test BPC 1.6548 is already established to be below TF@8M's 1.9766: PR-2026-11-13-01 B2.)
* **E2 — the memory alone, for a tenth of the energy.** E(memory-only: counting pass + fitting its 40
  scalars on 3M tokens) ≤ 0.1 × E(TF 128×4, 8M). (Memory-only test BPC 1.6783 < 1.9766, established.)
* **E3 — the conversion holds in a real run.** Two live, energy-logged training runs at the 20 W
  configuration, fresh seed 4, registered recipe, 2M tokens: MemCore 128×4 and TF 128×4
  (`memcore/train_energy.py`). Each must (a) average ≤ 20 W incremental package power, (b) land within
  ±30% of its calibrated energy prediction, and (c) reach test BPC within ±0.012 of its registered
  2M-token mean (MemCore 1.6548, TF 2.2903 → TF band widened to ±0.05 because its seeds spread more: sd 0.0167).

Verdict: CLAIMED iff E1, E2 and E3 pass. E3 failing means the energy mapping is not trustworthy and E1/E2
are recorded as NOT-ESTABLISHED.

## 3. Reported, not gated

The full quality-versus-energy table for every registered cell (including MemCore-S 64×2, the 32M
cells, the +EMB cells where calibrated); hours of training at the 20 W configuration; the equivalent
"seconds of a 20 W brain" for each training energy; per-core energy; the memory's counting energy.

## 4. Honest limits — NOT claimed even on a full pass

* **Not a 20-watt computer.** RAPL covers the CPU package only. The whole PC draws much more (other
  software, DRAM, motherboard, power supply); the brain's 20 W covers everything.
* **Not brain-like learning.** The neural core is still trained by backprop; only the memory learns by
  counting.
* Energy is measured on one shared desktop CPU (Ryzen 7 PRO 5750G); other hardware differs.
* The quality claims are those of PR-2026-11-13-01 (text8, character level, ~0.8M parameters).

## 5. Artifacts

`results/exploratory/energy_2026-11-14/calibration.json` (+ `.log`) → `results/memcore_energy_PR-2026-11-14-02/`:
`frontier.json` (`python -m memcore.energy_frontier`), `live/` (E3 runs and their energy records),
`REGISTRATION.json` (hashes, written before the calibration output is read).

## 6. Analysis code

`memcore/energy_frontier.py` computes the table; the bar arithmetic (least/most favourable rounds) is
done by `memcore/energy_verdict.py`, written before the calibration output is read.

## 7. Disclosures

* A 4-second smoke test of the calibration script (1 thread, tf_64x2 and hybrid_64x2, one round) was
  seen before freezing: +4.3 W / +0.6 W package, 18.8 / 6.7 steps per second. It is not used.
* The commit step is owner-gated; the freeze is evidenced by SHA-256 hashes.

## ADDENDUM 2026-11-14 14:48: E3 measurement scope (written before any E3 run)

*Everything above is the frozen text, unchanged. Disclosure of order: this addendum is written AFTER the
calibration finished and after the E1/E2 quantities were computed with the frozen rule (both FAIL — the
outcome addendum will report them; nothing here changes E1 or E2), and BEFORE either E3 run started.*

The frozen E3 compares the incremental energy of the whole `memcore.train.main` call with a prediction
(tokens × calibrated J/token) that covers training steps only. The registered recipe also evaluates
6 × 50,000 validation characters during training plus 200,000 validation and 999,936 test characters at
the end — on the order of half as much computation again as 2M training tokens — so check (b) would fail
for a reason unrelated to the energy model. Correction: E3(a) and E3(b) use the **training phase only** =
whole-run incremental energy minus the incremental energy measured during the evaluation calls
(`memcore/train_energy_v2.py`, which meters every `memcore.train.evaluate` call with the same counters;
the whole-run figures are recorded as well). E3(c) is unchanged. The thread counts are the frozen rule's
choices: MemCore 128×4 → 4 threads, TF 128×4 → 8 threads.

## ADDENDUM 2026-11-14 ~15:08: outcome (status line and the "what decides the failure" paragraph revised 15:18, after audits and the post-hoc probe — first versions noted below)

*Everything above is unchanged. Computed by the frozen `memcore/energy_verdict.py` at 14:59:19
(`results/memcore_energy_PR-2026-11-14-02/energy_verdict.json`). The first version of the status line
read "E3 PASS" without the scope qualifier; an automated audit pointed out that E3 passes only under
the 14:48 amendment, and the line was corrected.*

**Status: NOT CLAIMED — E1 FAIL, E2 FAIL; E3 PASS only under the 14:48 scope amendment (under the
frozen whole-run scope E3(b) FAILS for both runs, see below).**

20 W configurations chosen by the frozen rule (median incremental package power): MemCore 128×4 →
4 threads (+16.9 W); TF 128×4 → 8 threads (+10.0 W); memory-only → 4 threads (+17.6 W; 8 threads was
+20.6 W, over the cap). Memory counting pass: 201.3 J.

| Bar | Quantity (least favourable rounds for MemCore, most favourable for TF) | Required | Result |
|---|---|---|---|
| E1 | E(MemCore@2M) = 2,350.7 J; E(TF@8M) = 3,586.9 J; ratio **0.655** | ≤ 0.5 | **FAIL** |
| E2 | E(memory-only) = 513.2 J; ratio **0.143** | ≤ 0.1 | **FAIL** |
| E3 MemCore 128×4, 4 thr | training phase 2,055.6 J vs predicted 2,028.7 J (+1.3%); +16.3 W; test BPC 1.6527 (band 1.6428–1.6668) | ±30%, ≤ 20 W, in band | PASS (amended scope only) |
| E3 TF 128×4, 8 thr | 974.7 J vs 945.6 J (+3.1%); +9.4 W; test BPC 2.2742 (band 2.2403–2.3403) | ±30%, ≤ 20 W, in band | PASS (amended scope only) |

**E3 under the frozen scope (whole `memcore.train.main` call, evaluation included):** MemCore 3,328 J
in 198 s (evaluation 1,273 J) vs 2,029 J predicted, **+64%**; TF 1,544 J in 156 s (evaluation 569 J)
vs 946 J, **+63%** — both outside ±30%, so E3(b) fails as originally frozen. The 14:48 amendment that
restricts E3(a)/(b) to the training phase was written after E1/E2 were known (disclosed there) and
before either E3 run; it does not change the overall status (E1 and E2 fail either way), but E3 must
be read as "passes under the amended scope". Even so, E3 shows only that a live run reproduces its
calibration with the same counters and thread choice (one seed per arm) — not that the calibration is
free of a systematic bias.

Other checks recorded at the outcome: all frozen code files (`energy.py`, `energy_bench.py`,
`energy_frontier.py`, `energy_verdict.py`, `train_energy.py`, `train.py`, `model.py`, `memory.py`,
`data.py`) and `train_energy_v2.py` still match their recorded SHA-256 hashes; only this document
changed (its addenda). `energy_verdict.py` reads `incremental_pkg_J`, which `train_energy_v2.py`
defines as the training-phase increment, as the amendment specifies. The live MemCore run loaded the
memory from its cache (no counting pass inside the run), consistent with the E3 prediction excluding
the 201 J counting energy. The registered 1,000,000 test characters are scored as 999,936 targets
(whole 128-character scoring windows). With median instead of extreme calibration rounds the frozen
rule still fails: E1 0.590, E2 0.129.

**Disclosure — what decides the failure.** The TF arm's 8-thread calibration reads +10.0 W and
0.97 J/step, against +18.0 W and 1.85 J/step at 4 threads, at nearly the same speed (10.1 vs 9.8
steps/s). *The first version of this paragraph (15:08) called this "not a plausible efficiency gain"
and a likely artifact of the other software being displaced from the CPU. A post-hoc probe
(`memcore/exp_displacement.py`, TF and MemCore 128×4 at 4 and 8 threads, 3 rounds,
`results/exploratory/energy_2026-11-14/displacement.json`) did not support that:* the other software's
CPU time rose during training rather than fell (TF, medians: 4.17 → 4.93 logical CPUs at 4 threads,
3.98 → 4.80 at 8); the package's absolute power during TF training was lower at 8 threads than at 4
(59–61 W vs 67–68 W, idle baseline ~50–55 W in both); and the low value reproduced (0.88 vs 1.50
J/step, ratio 0.58; calibration 0.52; the live E3 run at 8 threads matched too). A plausible but
unmeasured cause is that the processor lowers clocks and voltage when all cores are busy, which would
be a real efficiency of running wide and slow — on a shared package, part of it may come from the other
software also running at lower voltage, which cannot be separated here. MemCore did not benefit: it
runs slower at 8 threads than at 4 (calibration 7.2 vs 8.3 steps/s; probe 6.6 vs 7.3), plausibly
because its memory lookup is single-threaded NumPy code (not profiled); in the probe its J/step fell
13% at 8 threads against TF's 42%. The increments themselves vary with the machine's load (the probe's
4-thread TF increment was +13.3 W against +18.0 W in the calibration). This was not anticipated in §1;
**no E1/E2 bar, rule or threshold is changed** (E3's measurement scope was amended at 14:48, as stated
above). E1 and E2 stand as FAIL, and no training-energy advantage for MemCore is established on this
machine with this implementation.

Post-hoc, exploratory and NOT part of this verdict (`memcore/energy_posthoc.py` →
`results/exploratory/energy_2026-11-14/posthoc_sensitivity.json`): with every arm measured at the
same thread count, E1 / E2 ratios are 0.383 / 0.060 (1 thread), 0.345 / 0.063 (2), 0.390 / 0.085 (4)
— all passing — and 0.559 / 0.161 (8) — both failing. Since the 8-thread efficiency reproduced, the
equal-thread variants are not a fairer rule, only a sensitivity check; this registration cannot be
re-scored. Whether MemCore can be cheaper per unit of quality needs a new registration, e.g. after
making its memory lookup multi-threaded, with processor frequency logged and a fresh calibration.
