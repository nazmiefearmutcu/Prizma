"""Regression tests for memcore.verdict: a gated bar may pass only on exactly the registered cells.

Written after the 2026-11-13 audit found that the registered version could pass B1 on one budget.
All numbers here are fabricated fixtures in a temp dir; nothing touches results/.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memcore.verdict import main as verdict_main  # noqa: E402


def _run(d, name, arm, core, tokens, seed, test, lr, emb="", batch=8):
    r = {"name": name, "arm": arm, "seed": seed, "tokens": tokens, "n_params": 1, "test_bpc": test,
         "val_bpc": test - 0.03, "train_seconds": 1.0, "cpu_seconds": 1.0, "tok_per_s": 1.0,
         "config": {"d": core[0], "layers": core[1], "tokens": tokens, "batch": batch, "lr": lr, "emb_orders": emb},
         "memory": None if arm == "tf" else {"build_seconds": 50.0, "ram_bytes": 1}, "curve": []}
    (d / f"{name}.json").write_text(json.dumps(r), encoding="utf-8")


def _fixture(tmp_path, jitter=0.004):
    runs = tmp_path / "runs"
    runs.mkdir()
    names = []
    for s in (1, 2, 3):
        j = jitter * (s - 2)
        cells = [(f"memory_only_s{s}", "memory", (128, 4), 3_000_000, 1.680 + j / 4, 0.03, 32),
                 (f"tf_128x4_2M_s{s}", "tf", (128, 4), 2_000_000, 2.30 + j, 2e-3, 8),
                 (f"hybrid_128x4_2M_s{s}", "hybrid", (128, 4), 2_000_000, 1.655 + j / 2, 1e-3, 8),
                 (f"tf_128x4_8M_s{s}", "tf", (128, 4), 8_000_000, 1.95 + j, 2e-3, 8),
                 (f"hybrid_128x4_8M_s{s}", "hybrid", (128, 4), 8_000_000, 1.630 + j / 2, 1e-3, 8),
                 (f"hybrid_128x4_0.5M_s{s}", "hybrid", (128, 4), 500_000, 1.670 + j / 2, 1e-3, 8),
                 (f"hybrid_64x2_8M_s{s}", "hybrid", (64, 2), 8_000_000, 1.645 + j / 2, 1e-3, 8)]
        for n, arm, core, tok, test, lr, b in cells:
            _run(runs, n, arm, core, tok, s, test, lr, batch=b)
            names.append(n)
    extra = [("tf_128x4_32M_s1", "tf", 32_000_000, 1.80, 2e-3, ""), ("hybrid_128x4_32M_s1", "hybrid", 32_000_000, 1.60, 1e-3, ""),
             ("tf_lr4e-3_128x4_8M_s1", "tf", 8_000_000, 1.90, 4e-3, ""),
             ("tf_emb_128x4_8M_s1", "tf", 8_000_000, 1.75, 2e-3, "2-6"),
             ("hybrid_emb_128x4_8M_s1", "hybrid", 8_000_000, 1.62, 1e-3, "2-6")]
    for n, arm, tok, test, lr, emb in extra:
        _run(runs, n, arm, (128, 4), tok, 1, test, lr, emb=emb)
        names.append(n)
    (tmp_path / "jobs.json").write_text(json.dumps([{"name": n, "args": []} for n in names]), encoding="utf-8")
    return runs


def _verdict(tmp_path):
    return verdict_main(["--runs", str(tmp_path / "runs"), "--out", str(tmp_path)])


def test_complete_ladder_passes_and_keeps_reported_cells_out_of_the_gates(tmp_path):
    _fixture(tmp_path)
    v = _verdict(tmp_path)
    assert v["complete"] and v["integrity_clean"] and v["all_gated_bars_pass"]
    assert v["bars"]["B1"]["2000000"]["pass"] and v["bars"]["B1"]["8000000"]["pass"]
    assert v["bars"]["B1"]["32000000"].get("descriptive_only") and "pass" not in v["bars"]["B1"]["32000000"]
    assert v["bars"]["B2"]["8000000"]["gated"] and not v["bars"]["B2"]["32000000"]["gated"]
    arms = {t["arm"] for t in v["table"]}
    assert {"tf", "hybrid", "memory", "tf-lr0.004", "tf+emb", "hybrid+emb", "hybrid-64x2"} <= arms
    tf8 = next(t for t in v["table"] if t["arm"] == "tf" and t["budget_tokens"] == 8_000_000)
    assert tf8["n"] == 3                                   # the lr-4e-3 and +emb cells were not pooled in
    s = v["baseline_lr_sensitivity"]["tf-lr0.004@8000000"]
    assert s["sensitivity_beats_registered_baseline"] is True and abs(s["sensitivity_test_bpc"] - 1.90) < 1e-9


def test_missing_gated_cell_can_never_pass(tmp_path):
    runs = _fixture(tmp_path)
    (runs / "tf_128x4_8M_s3.json").unlink()                # one seed of a required budget is missing
    v = _verdict(tmp_path)
    assert v["bars"]["B1"]["2000000"]["pass"]              # the 2M budget alone would pass ...
    assert v["bars"]["B1_pass"] is False                   # ... but B1 needs BOTH budgets, complete
    assert v["bars"]["B1_incomplete_budgets"] == [8_000_000]
    assert v["bars"]["B2_pass"] is False and v["all_gated_bars_pass"] is False
    assert v["complete"] is False and "tf_128x4_8M_s3" in v["integrity"]["missing_cells"]


def test_whole_budget_missing_can_never_pass(tmp_path):
    runs = _fixture(tmp_path)
    for s in (1, 2, 3):
        (runs / f"hybrid_128x4_8M_s{s}.json").unlink()
    v = _verdict(tmp_path)
    assert v["bars"]["B1_pass"] is False and v["bars"]["B3_pass"] is False and not v["all_gated_bars_pass"]


def test_rerun_files_are_listed_and_never_replace_a_cell(tmp_path):
    runs = _fixture(tmp_path)
    _run(runs, "hybrid_128x4_2M_s1.r1", "hybrid", (128, 4), 2_000_000, 1, 0.5, 1e-3)   # a too-good re-run
    v = _verdict(tmp_path)
    assert "hybrid_128x4_2M_s1.r1.json" in v["integrity"]["unexpected_or_duplicate_files"]
    assert v["integrity_clean"] is False
    hy2 = next(t for t in v["table"] if t["arm"] == "hybrid" and t["budget_tokens"] == 2_000_000)
    assert hy2["n"] == 3 and min(hy2["test_bpc"]) > 1.6


def test_failing_bar_fails(tmp_path):
    runs = _fixture(tmp_path)
    for s in (1, 2, 3):                                     # the hybrid is only 0.1 better at 8M: below the 0.20 margin
        _run(runs, f"hybrid_128x4_8M_s{s}", "hybrid", (128, 4), 8_000_000, s, 1.85 + 0.002 * s, 1e-3)
    v = _verdict(tmp_path)
    assert v["bars"]["B1"]["8000000"]["pass"] is False and v["bars"]["B1_pass"] is False
    assert v["bars"]["B3_pass"] is False and v["all_gated_bars_pass"] is False
