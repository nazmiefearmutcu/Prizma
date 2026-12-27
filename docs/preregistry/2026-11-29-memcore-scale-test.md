# PR-2026-11-29-01 — Does MemCore's token advantage survive a 13× larger core? (scale test, GPU)

**Lane: LANE-CLAIM.** Written and frozen BEFORE any run of this registration (tuning included).
Registry row: [`INDEX.md`](INDEX.md). Runs on the owner's Google Colab G4 GPU.

## 0. Question and why it decides the direction

PR-2026-11-13-01 established, at a ~0.8M-parameter core on text8: MemCore (count memory + the same
core) trained on 2M tokens beats the plain Transformer trained on 8M (1.6548 vs 1.9766 test BPC), and
the Transformer had not caught up at 32M. But the equal-token gap shrank with budget (0.64 → 0.34 BPC
for 4× the tokens), and memory-based gains are reported to shrink as models grow. Whether the
advantage survives a larger core decides whether this line can matter for the owner's goal at all.
Two energy registrations (PR-2026-11-14-02/03) showed that, per token, MemCore and the Transformer
cost about the same; so the useful quantity is the **token multiplier** — how many times more tokens
the Transformer needs to match MemCore — and this test measures it at a 13× larger core.

## 1. Setup (unchanged unless stated)

* Data: text8, 90M/5M/5M split; memory built from the training split only (`memcore/memory.py`,
  orders 1–8, 2^22 buckets). Evaluation exactly as PR-2026-11-13-01's registered cells (windows of
  256, last 128 targets scored; 50,000 validation characters during training, 200,000 at the end;
  test = first 1,000,000 characters of [95M, …)).
* Recipe exactly as PR-2026-11-13-01 (`memcore/train.py`): batch 8 × 256 tokens, AdamW (0.9, 0.95),
  weight decay 0.1, warmup min(100, steps/5), cosine to 10%, clip 1.0, port scalars at lr 0.03 with no
  weight decay. Memory-only arm: 3M tokens, batch 32, lr 0.03, no weight decay, warmup 20.
* Device: one GPU (Colab G4). `memcore/train_gpu.py` is a device twin of `memcore/train.py` (same
  batch draws, schedule, groups, evaluation): fp32 with TF32 disabled; lookups on the GPU from int32
  copies of the tables and context rows precomputed by the registered hashing code; MemCore uses the
  fused port (`memcore/fastport.py`). About 8 GB of GPU memory per MemCore/memory-only process; the
  runner lowers the number of parallel processes to what the free GPU memory allows.
* Equivalence tests, run on the GPU in the notebook before any cell (`tests/test_memcore_gpu.py`):
  device lookups equal `CountMemory.counts_at` exactly (with and without leave-one-out); the fused
  port's hand-written gradients equal autograd of the registered port on the device (1e-4); short
  Transformer runs reproduce `memcore.train.run` on the CPU for **both** shapes (small 24 steps, large
  8 steps; tolerance 1e-5 on CPU, 5e-3 on CUDA); short MemCore runs track it within 5e-3 for both shapes.
* Cores: **small** 128×4, 4 heads (795,136 parameters; 805,160 with the port) and **large** 384×6,
  6 heads (10,632,192; 10,662,184 with the port) — 13.4× the parameters.

## 2. Cells

| Group | Arms | Tokens | Seeds | Learning rate |
|---|---|---|---|---|
| Small (GPU replication of PR-01) | TF, MemCore | 2M, 8M, 32M | 1, 2, 3 | registered: TF 2e-3; MemCore 1e-3 |
| Memory-only | memory | 3M | 1, 2, 3 | registered 0.03 |
| Large | TF, MemCore | 2M, 8M, 32M, 128M | 1, 2, 3 | from the tuning stage (§3) |
| Sensitivity (reported only) | TF, MemCore | 32M batch 32; TF 128M and MemCore 32M at half the tuned rate | 1 | — |

`memcore/scale_jobs.py` holds the exact argument lists (`--stage list`): 45 registered cells,
10 tuning cells (+ at most 2 edge points), 4 sensitivity cells.

## 3. Tuning stage (validation only, before the large ladder)

Large core, each arm, learning rates {2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3}, 8M tokens, seed 0, no test
evaluation. Rule (`choose_lr`, `tune`): per arm, the lowest final validation BPC on the first 500,000
validation characters; grid points within 0.003 BPC of the best count as tied and the **lowest tied
rate** is chosen; if the choice lies on a grid edge, one extra point beyond that edge (1.25e-4 or
8e-3) is run and the rule is applied again over all points. Written once to `tune_choice.json` and
never changed; the large ladder uses it at every budget. Both arms get the same grid and rule.

## 4. Bars and verdict

* **G — GPU replication gate.** Small-core GPU means (3 seeds) within fixed bands of PR-01's
  registered means: TF@2M 2.2903 ± 0.05 (registered seed sd 0.0167), TF@8M 1.9766 ± 0.04 (sd 0.0134),
  MemCore@2M 1.6548 ± 0.012 (sd 0.0034), MemCore@8M 1.6385 ± 0.012 (sd 0.0026), memory-only
  1.6783 ± 0.005 (sd 0.0004). Bands are 3–12 single-run sds, and the gate compares 3-seed means, so a
  pass is expected unless the GPU port changes the result; a fail by any margin is a fail.
* **S1 / S2 / S3 — the 4× token advantage at the large core:** MemCore@2M < TF@8M; MemCore@8M <
  TF@32M; MemCore@32M < TF@128M (test BPC). One-sided Welch t-test of mean(TF) > mean(MemCore) over
  seeds 1–3 (`seq.stats.superiority_test`), Holm-corrected over the three bars at α = 0.05; a bar
  passes iff Holm rejects. No effect-size margin: a significant positive gap already means the
  Transformer needs more than 4× the tokens. Each bar reports the gap with a 95% CI and a reading:
  *pass*, *reversed* (TF better or equal), or *right direction, not significant at n = 3*. With three
  seeds a small gap can be missed (power is low for gaps under ~2–3 seed sds), so a FAIL of the
  third kind means "not detected", not "gone". Holm is applied for family-wise error control; the
  claim needs all three bars, so it is conservative.
* **Verdict** (`python -m memcore.scale_verdict --out <results>`, reading only the registered cell
  names, each with exactly seeds 1–3; other files listed and ignored): SMOKE (a smoke run, never a
  result) > INCOMPLETE (any gate or bar cell missing) > NOT-ESTABLISHED (G failed) > **CLAIMED**
  ("MemCore's 4× token advantage survives a 13× larger core, up to 32M MemCore tokens": S1, S2, S3
  all pass) > FAIL, recorded with the prefix that held ("holds through S1/S2 only").

## 5. Predictions (stated in advance; not gated)

Expected large-core test BPC (rough): TF 2.05 / 1.75 / 1.55 / 1.43 at 2M / 8M / 32M / 128M; MemCore
1.63 / 1.57 / 1.50 / 1.44. Hence: **S1 passes** (gap ~0.12, probability ~0.85); **S2 roughly even**
(gap ~0.02, ~0.45); **S3 more likely fails** (gap ~−0.01, ~0.3). Equal-token gap at the large core
smaller than at the small core at every budget; token multiplier at the large core below 4× by
8M–32M MemCore tokens. A FAIL on S2/S3 would mean the memory's advantage is mainly a small-model
effect at this recipe.

## 6. Reported, not gated

Equal-token gaps (TF − MemCore) per budget for both cores; the token multiplier per budget for both
cores (piecewise-linear in log tokens on the Transformer's mean curve, with the range over seeds; a
bound when outside the measured range); all cell means and standard deviations; the tuning table;
throughput per cell and the GPU type(s); the small-core 32M cells against PR-01's single-seed values
(1.8242 / 1.6079); the four sensitivity cells next to S2/S3.

## 7. Honest limits — NOT claimed even on a full pass

* 10.6M parameters is still tiny next to today's models (billions); this tests a direction, not
  parity with them. One corpus (text8), character level, bits per character only.
* Fixed batch of 8 sequences (the registered recipe) and a learning rate tuned at 8M and reused at
  2M–128M. The likely direction of this bias: many small, noisy steps and a rate tuned for a shorter
  run probably handicap the Transformer more at 128M than MemCore at 32M, i.e. they may *favour*
  MemCore on S3. The sensitivity cells (batch 32; half rate) are reported next to S2/S3 for exactly
  this reason; a pass is conditional on this recipe.
* Three seeds per cell (low power for small gaps, §4); one GPU type; GPU numerics differ slightly from
  the CPU registration (gate G).

## 8. Execution and artifacts

The owner runs `notebooks/memcore_scale_colab.ipynb` (built from the repository files by
`tools/build_scale_notebook.py`) on a G4 runtime with "Run all". The notebook writes the code files
from embedded copies and stops unless each written file's SHA-256 equals the embedded hash. Those
embedded hashes are the repository files' hashes at this freeze, and the notebook file itself is
hashed in `REGISTRATION.json`, so a changed notebook or file is detectable afterwards; the runtime
check itself guards transfer and encoding. It downloads text8 from mattmahoney.net and checks its
SHA-256 (`6e890197040d37d85beb962ae1f041ff1d9a9ca8d20c7d99c85027eebf51dca7`); runs the tests (output
kept in `tests.log`); then `scale_jobs --stage prep / tune / ladder` and `scale_verdict`, and zips
everything (runs, logs, console logs, tests log, tuning choice, verdict, manifest with hashes and GPU,
environment). Resumability: finished cells are skipped on a re-run; an interrupted cell restarts from
its first step; a failed cell is retried once, and a cell that fails twice is reported, not hidden.
The zip goes to `results/memcore_scale_PR-2026-11-29-01/` in this repository for the analysis.

## 9. Disclosures

* Designed after PR-2026-11-13-01, PR-2026-11-14-01/02/03; no large-core run of any kind and no GPU
  run of any kind before this freeze.
* Local tests ran on the CPU only (no GPU here; the machine was fully loaded by other software). A
  CPU smoke run of the notebook's own cells (`SCALE_SMOKE=1`: two training steps per cell, validation
  on 2,560 characters, **no test evaluation**, written to a scratch directory and deleted afterwards)
  checks that the pipeline executes end to end; its numbers are not used. An earlier smoke version,
  which would have evaluated 2,560 test characters per cell, was stopped before it started and never ran.
  The smoke run passed (all stages, 40 fast tests); the four real-data equivalence tests then passed on
  the CPU (small and large shapes). The smoke run skips the tuning edge rule, so a unit test of that
  path was added to `tests/test_memcore_scale.py` afterwards; no other file changed after the smoke run.
* Three Haiku reviews (design; code vs document; notebook) were run on a first draft; their findings
  are incorporated (tie and edge rules, sensitivity cells, large-shape and device-gradient tests,
  verdict completeness order and file filtering, readings and power note, numeric predictions,
  atomic writes, retries, heartbeat, Drive and GPU checks, logs in the package).
* I cannot watch the Colab run; the owner starts it and returns the results zip.
* The commit step is owner-gated; the freeze is evidenced by SHA-256 hashes only.

## ADDENDUM 2026-11-29 ~20:00: outcome

Written after the run. Nothing above this heading was changed after the freeze
(`results/memcore_scale_PR-2026-11-29-01/REGISTRATION_VERIFY.json`, 19:52:47: unchanged).

**Execution.** The owner ran the notebook on Colab on 2026-11-29, 12:15–15:45 UTC (manifest 12:15:00;
tuning choice 12:31:47; last cell 15:45:06). **Hardware deviation:** the runtime was an **NVIDIA
A100-SXM4-80GB**, not the Colab G4 named in §1 and §8 (the notebook expected an RTX PRO 6000, printed
its warning and continued, as written). torch 2.14.1+cu130, CUDA 13.0, Python 3.13. All 45 tests passed on that GPU
before any cell (`tests.log`), including the device-equivalence tests of §1. The 16 embedded files'
hashes in `manifest.json` equal `REGISTRATION.json`. 61 run files: 10 grid and 2 edge tuning cells, 45
registered cells, 4 sensitivity cells; no cell failed or was retried; no unexpected files. The results
zip (SHA-256 `fb708f7725ee77a3bcc875e11e5336443c749138fd211922ef2b55a80dc2db53`, from the owner's Drive)
is extracted in `results/memcore_scale_PR-2026-11-29-01/colab/`; the verdict recomputed locally from
the run files equals the Colab output. The GPU type enters no gated quantity (fp32, TF32 off; gate G
checks the numerics end to end), but all throughput numbers are A100 numbers measured with six
processes sharing the GPU.

**Tuning (§3).** TF: lowest validation BPC at 2.5e-4 (1.8258; 5e-4 1.8334), a grid edge, so 1.25e-4
ran (1.8690, worse) → **TF 2.5e-4**. MemCore: best 5e-4 (1.6094); 2.5e-4 tied within 0.003 (1.6105) →
lowest tied rate 2.5e-4, an edge, so 1.25e-4 ran (1.6142, not tied) → **MemCore 2.5e-4**. MemCore's
validation BPC varied only 1.609–1.622 over the 32× range of rates. Full table (validation BPC, 500,000
characters, seed 0) at 1.25e-4 / 2.5e-4 / 5e-4 / 1e-3 / 2e-3 / 4e-3: TF 1.8690 / 1.8258 / 1.8334 /
1.8530 / 1.9699 / 2.1343; MemCore 1.6142 / 1.6105 / 1.6094 / 1.6128 / 1.6145 / 1.6222. The small-core
cells use PR-01's registered rates (TF 2e-3, MemCore 1e-3), as registered.

**Gate G: PASS.** Small-core GPU means (PR-01's registered means in brackets): TF@2M 2.2922 (2.2903),
TF@8M 1.9782 (1.9766), MemCore@2M 1.6548 (1.6548), MemCore@8M 1.6384 (1.6385), memory-only 1.6783
(1.6783). Reported: small-core 32M TF 1.8154 (PR-01 single seed 1.8242), MemCore 1.6077 (1.6079).

**Bars (large core, test BPC, means of seeds 1–3).**

| Bar | MemCore | Transformer | TF − MemCore | 95% CI | p (Holm) | Reading |
|---|---|---|---|---|---|---|
| S1 | 2M: 1.6581 | 8M: 1.8497 | +0.1916 | [+0.178, +0.205] | 8.1e-5 | pass |
| S2 | 8M: 1.6425 | 32M: 1.6426 | +0.0001 | [−0.051, +0.051] | 0.99 | right direction, not significant at n = 3 |
| S3 | 32M: 1.6114 | 128M: 1.4424 | −0.1691 | [−0.189, −0.150] | 1.00 | reversed |

**Verdict: FAIL (holds through S1 only).** The 4× token advantage survives the 13× larger core at 2M
MemCore tokens; at 8M no difference is detected (mean gap +0.0001 BPC, 95% CI ±0.051; the wide interval
comes mostly from one Transformer seed, 1.6661 against 1.6346 and 1.6271); at 32M it is reversed — the Transformer trained on
4× the tokens is 0.17 BPC better.

**Reported, not gated.**
* Large-core cell means: TF 2.1587 / 1.8497 / 1.6426 / 1.4424 at 2M / 8M / 32M / 128M; MemCore
  1.6581 / 1.6425 / 1.6114 / 1.5470. Seed sds: TF 0.0116 / 0.0064 / 0.0207 / 0.0079, MemCore
  0.0027 / 0.0007 / 0.0005 / 0.0021. Small core (2M / 8M / 32M): TF 2.2922 / 1.9782 / 1.8154 (sd
  0.0176 / 0.0120 / 0.0072), MemCore 1.6548 / 1.6384 / 1.6077 (sd 0.0034 / 0.0027 / 0.0001);
  memory-only 1.6783 (sd 0.0004).
* Equal-token gap TF − MemCore: small core 0.637 / 0.340 / 0.208 (2M / 8M / 32M); large core
  0.501 / 0.207 / 0.031 / **−0.105** (at 128M the Transformer is better at equal tokens; post-hoc
  crossover ≈ 44M tokens, linear in log tokens between 32M and 128M).
* Token multiplier at the large core (Transformer tokens needed to match MemCore): 14.4× at 2M (per
  seed 13.3–16.9), 4.0× at 8M (3.6–4.7), 1.24× at 32M (1.12–1.41), 0.48× at 128M (0.44–0.53; the
  Transformer matches MemCore@128M with ~62M tokens). Small core: lower bounds only (≥16×, ≥4×, ≥1×),
  because its Transformer curve ends at 32M without reaching MemCore.
* Sensitivity cells (seed 1 only; compared with the seed-1 registered cell): batch 32 at 32M made both
  arms worse (TF 1.6861 vs 1.6346, MemCore 1.6197 vs 1.6109); half the tuned rate gave TF@128M 1.4554
  (vs 1.4447) and MemCore@32M 1.6118 (vs 1.6109). With either half-rate cell in place, S3 stays reversed by more than
  0.15 BPC; the bias §7 expected (in MemCore's favour on S3) did not change the outcome.
* Throughput (A100, six processes sharing the GPU, so contention differs between cells; tok/s, mean
  of seeds): large core TF 25.3k / 21.4k / 21.0k / 21.1k and MemCore 21.5k / 19.0k / 18.7k / 19.9k at
  2M / 8M / 32M / 128M; small core TF 75.6k / 76.1k / 75.3k and MemCore 57.6k / 58.3k / 55.2k at
  2M / 8M / 32M; memory-only 420k. Pooled over budgets: MemCore 0.89× the Transformer's speed at the
  large core, 0.75× at the small core. Analytic forward FLOPs per token: MemCore 1.003× (large) and
  1.012× (small) the Transformer's; the eight table reads per token are not counted in FLOPs. The
  128M seed-1 runs trained for 6,101 s (TF) and 6,521 s (MemCore).

**Predictions (§5) against the outcome.** S1 passes — yes (predicted gap ~0.12, observed 0.19). S2
roughly even — yes (+0.0001, no difference detected). S3 more likely fails — yes, and far more decisively than predicted
(−0.17). Equal-token gap smaller at the large core at every budget — yes. Multiplier below 4× by
8M–32M MemCore tokens — yes at 32M (1.24×), borderline at 8M (4.0×). Cell by cell: TF was 0.09–0.11
worse than predicted at 2M–32M and on target at 128M (+0.01); MemCore was 0.03 / 0.07 / 0.11 / 0.11
worse than predicted. The main miss: I expected the larger core to improve MemCore, and it did not
(below). **An error in §5:** the gaps written for S2 (~0.02) and S3 (~−0.01) do not follow from the
BPC predictions written beside them (those imply −0.02 and −0.07); the stated probabilities went with
the written gaps. No bar depends on this.

**What the bars do not show (post-hoc, not registered; `memcore/scale_posthoc.py` →
`colab/scale_posthoc.json`).**
* **The larger core did not help MemCore from 2M to 32M tokens.** Large minus small core: +0.0033 /
  +0.0040 / +0.0037 BPC at 2M / 8M / 32M (slightly *worse*; Welch two-sided p 0.27 / 0.11 / 0.005),
  while the same change improved the Transformer by 0.134 / 0.129 / 0.173. At 32M the small- and
  large-core MemCore validation curves stay within 0.008 BPC of each other at every evaluation.
  *Confound:* the two cores ran at different learning rates (small 1e-3, registered; large 2.5e-4,
  tuned). A check on the same rate: on the first 50,000 validation characters at the end of 8M tokens,
  the small core at 1e-3 scored 1.6106 (seeds 1–3: 1.6080–1.6128) and the large core at 1e-3 1.6168
  (tuning cell, seed 0); the large core's best rate on the grid (5e-4) gave 1.6148. So at 8M the
  large core is not better at the small core's rate, or at any rate tried — one seed, 50,000
  characters, 8M only; the small core's own rate sensitivity was not measured.
* **What the neural core adds over the memory alone** (hybrid − memory-only 1.6783): small core
  −0.024 / −0.040 / −0.071 at 2M / 8M / 32M; large core −0.020 / −0.036 / −0.067 / −0.131 (128M). The
  core's contribution grows with tokens, not with core size (up to 32M).
* So, with this recipe, MemCore behaves as "the memory plus a small learned correction", and up to
  32M tokens a 0.8M-parameter core already gives as much of that correction as the 10.6M core: the
  extra ten million parameters bring no measurable test-BPC gain. Whether they are used at all was not
  measured (no checkpoints were kept). The design does not force this — the core's memory mixing
  weights are learnable (softplus, so they can be driven toward zero) and the memory input can be
  ignored — so it is an outcome of training this design, and its cause is not established. For the
  large core, the flat tuning curve, the half-rate cell and the same-rate check above argue against
  the learning rate as the cause.

**What this means.** The registered claim fails. MemCore's token advantage is a low-data effect: with a
10.6M-parameter core it is about 14× at 2M tokens, 4× at 8M, 1.2× at 32M, and reversed before 128M.
Per token its analytic FLOPs equal the Transformer's (1.003×); measured speed on the shared A100 was
lower (0.89× large, 0.75× small), so per token it is not cheaper. In my judgement, as it stands this
design does not lead toward the owner's goal of beating Transformers with far less hardware: it lets a
small model reach ~1.65 BPC with very little training (about 14× fewer tokens at 2M), but it gains
nothing from a larger core up to 32M tokens, and at equal tokens the Transformer overtakes it at about
44M. *Limits:* one corpus at character level, 10.6M parameters, three seeds per cell,
one GPU type (A100, not the registered G4), single-seed sensitivity cells; the post-hoc items above are
not registered.
