# Prizma

[![CI](https://github.com/nazmiefearmutcu/Prizma/actions/workflows/ci.yml/badge.svg)](https://github.com/nazmiefearmutcu/Prizma/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Last commit](https://img.shields.io/github/last-commit/nazmiefearmutcu/Prizma)](https://github.com/nazmiefearmutcu/Prizma/commits)
[![Stars](https://img.shields.io/github/stars/nazmiefearmutcu/Prizma?style=social)](https://github.com/nazmiefearmutcu/Prizma/stargazers)

Research code for local continual learning and recurrent sequence modeling. Prizma includes model implementations, comparison baselines, experiment runners, pre-registered protocols, and raw result records. It is intended for reproducing and inspecting small-scale experiments.

## Research threads

| Thread | What it investigates | Implementation |
|---|---|---|
| **Prizma** | Learning successive, distinguishable domains without receiving task labels or task boundaries | NumPy predictive-coding experts, surprise-based routing, and local updates in [`src/`](src/) |
| **Prizma-Seq** | Associative recall and language modeling with a fixed-size recurrent state | PyTorch delta-state mixer, quadratic feature maps, and a local attention window in [`seq/`](seq/) |
| **Prizma-LM experiments** | Combining the sequence backbone with routed expert predictors during corpus changes and revisits | Fusion model, ablations, and registered campaigns in [`seq/fusion_probe.py`](seq/fusion_probe.py) and [`seq/prizma_lm_claim.py`](seq/prizma_lm_claim.py) |
| **MemCore** | Whether a count memory built in one pass over the training text (hashed n-gram tables, no gradients) lets a Transformer core reach a given quality with fewer training tokens | Count memory, smoothing port, CPU and GPU trainers in [`memcore/`](memcore/); Turkish report [`docs/MEMCORE.tr.md`](docs/MEMCORE.tr.md) |

The local Prizma learner uses backpropagation-free update rules. Prizma-Seq and the language-model experiments use gradient training; that distinction applies throughout the repository. MemCore's memory is built without gradients; its Transformer core is trained with them.

## Architecture

**Local learner.** Each expert contains an encoder, reconstruction decoder, and classifier. Reconstruction error determines which expert recognizes an input. Unrecognized inputs can recruit another expert; consolidation protects learned domains. The random-feedback variant updates the encoder without reading transposed forward weights. Routing depends on information in the input, so ambiguous inputs with conflicting target labels remain a limiting case.

**Sequence model.** Tokens pass through residual blocks containing an associative state updated by a gated delta rule, a short causal convolution, a local attention window, and a feed-forward layer. Optional fixed quadratic key/query features increase the state's feature dimension without adding trainable feature-map parameters. The recurrent `step()` path carries state whose size stays fixed as context length grows for a fixed model configuration.

**Continual language model.** A shared sequence backbone supplies features to a pool of expert residual predictors. Segments route by prediction surprise. Registered runs examine recruitment, protected experts, learning-rate schedules, retention, adaptation, and returning-domain routing against separate controls.

## Start locally

The CPU test workflow uses Python 3.11 and 3.12. Runtime dependencies are NumPy, PyTorch, and Matplotlib.

```bash
git clone https://github.com/nazmiefearmutcu/Prizma.git
cd Prizma
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS/Linux or `.venv\Scripts\Activate.ps1` in PowerShell, then install the CPU environment:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt pytest
python -m pytest -q
```

Run the local continual-learning experiments and generate their figure:

```bash
python experiments/run_continual.py
python experiments/make_figure.py
```

These commands write `results/results.json` and `results/figure.png`. Use a separate checkout for new experiments when retaining the committed records.

For sequence experiments, see the [Prizma-Seq report](docs/PRIZMA_SEQ_REPORT.md), [protocol registry](docs/preregistry/INDEX.md), and `PRIZMA_run_*.ipynb` notebooks. GPU runners include `gpu_diag.py`, `gpu_charlm2.py`, `gpu_latency.py`, and `gpu_lengen.py`; hardware and dataset requirements depend on the experiment. Runners that support `PRIZMA_RESULTS` can write to a separate results directory.

## Evidence and limits

| Area | Current reading |
|---|---|
| Local continual learning | The repository reports retention and routing results on input-distinguishable synthetic domains. This does not establish general continual-learning performance. See the [local learner report](docs/Prizma.md). |
| Sequence diagnostics | Recall, copy, latency, memory, and language-model experiments cover small models. Long-context inference gains coexist with slower training and short-context losses. See the [sequence report](docs/PRIZMA_SEQ_REPORT.md). |
| Continual language modeling | Registered CPU campaigns report routing and revisit results at toy scale. Later controls attribute boundary-damage protection to the learning-rate schedule; the fresh-seed study did not establish its registered halving margin. See [PR-17](docs/preregistry/2026-09-10-scheduled-tf-attribution.md), [PR-20](docs/preregistry/2026-09-10-damage-gap-replication.md), and [PR-21](docs/preregistry/2026-09-11-recovery-attribution.md). |
| MemCore (count memory + Transformer core) | With a ~0.8M-parameter core on text8, MemCore trained on 2M tokens beat a Transformer trained on 8M (1.655 vs 1.977 test BPC; [PR-2026-11-13-01](docs/preregistry/2026-11-13-memcore-equal-compute.md)), and blind judges preferred its generated text, though word validity and sentence quality could not be separated ([PR-2026-11-14-01](docs/preregistry/2026-11-14-memcore-generation-quality.md)). Two training-energy claims failed; per token both cost about the same ([PR-2026-11-14-02](docs/preregistry/2026-11-14-memcore-energy-20w.md), [PR-2026-11-14-03](docs/preregistry/2026-11-14-memcore-energy-20w-fastport.md)). **Latest: the scale test failed** ([PR-2026-11-29-01](docs/preregistry/2026-11-29-memcore-scale-test.md)). With a 13× larger core (10.6M parameters) the 4× token advantage holds at 2M tokens (1.658 vs 1.850), shows no detectable difference at 8M, and reverses at 32M (Transformer@128M 1.442 vs MemCore@32M 1.611). The token multiplier falls 14× → 4× → 1.2× → 0.5× from 2M to 128M, and the larger core did not improve MemCore up to 32M tokens. As built, the advantage is a low-data effect. |

Read these qualifications before citing results:

- The June 2026 powered recall-gate ledger is **quarantined** because cached smoke records contaminated the campaign. Its metrics and confidence intervals must not be used. See the [contamination notice](results/campaign_2026-06-08/CONTAMINATION.md).
- The original two-corpus language-model bar is **partial**: the retained text8 results do not complete the protocol, and the failed tiny-shakespeare run's raw records were lost. See the [retention policy](docs/RETENTION.md).
- Parameter counts and memory formulas for 50M/100M configurations are analytical comparisons. Those models were not trained; MMLU/GSM8k evaluations and GLA/Mamba-2 comparisons have no committed results.
- Large-scale language-model parity, a general replacement for attention, and deployed neuromorphic performance remain unestablished. GPU confirmation of the continual-LM campaign is pending.
- MemCore comparisons are at equal gradient tokens, not equal RAM or data exposure: the memory reads all 90M training characters once and holds 921 MiB of tables. Results are character-level bits per character on text8 with cores of at most 10.6M parameters; the scale test ran on an A100, not the GPU its registration named (disclosed).

## Repository guide

- [`src/`](src/): local learner, data generators, baselines, and metrics.
- [`seq/`](seq/): sequence models, kernels, comparison arms, and claim runners.
- [`memcore/`](memcore/): count-memory language model, CPU/GPU trainers, energy and scale-test runners, verdict scripts; the scale test's Colab notebook is in [`notebooks/`](notebooks/).
- [`experiments/`](experiments/): local continual-learning experiments and plotting.
- [`tests/`](tests/): kernel equivalence, causality, routing, statistics, and regression checks.
- [`docs/preregistry/`](docs/preregistry/): protocols, amendments, and outcome registry.
- [`results/`](results/): raw records, reports, and quarantine notices.

The [pre-registration policy](docs/preregistry/POLICY.md) and [artifact-retention policy](docs/RETENTION.md) describe how to separate exploratory work from registered claims and retain failed runs.

## License

[Apache License 2.0](LICENSE).

Created By Aylin (Nazmi Efe Armutcu)
