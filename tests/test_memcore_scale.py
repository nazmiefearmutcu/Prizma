"""Job list and verdict logic of the scale test (PR-2026-11-29-01), on synthetic result files."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import memcore.scale_jobs as sj  # noqa: E402
import memcore.scale_verdict as sv  # noqa: E402

M = 1_000_000


def test_cell_lists():
    tune = sj.tune_cells()
    assert len(tune) == 10 and all(a[a.index("--test_chars") + 1] == "0" for _, a in tune)
    assert all(a[a.index("--seed") + 1] == "0" for _, a in tune)        # tuning seed differs from ladder seeds
    pre = sj.ladder_cells(None)
    assert not any(n.startswith("L_") for n, _ in pre)                  # large cells need the tuning choice
    lad = sj.ladder_cells({"tf": 1e-3, "hybrid": 5e-4})
    names = [n for n, _ in lad]
    assert len(names) == len(set(names)) == 18 + 3 + 24
    assert all(a[a.index("--test_chars") + 1] == "1000000" for _, a in lad)
    l_tf = dict(lad)["L_tf_128M_s2"]
    assert l_tf[l_tf.index("--lr") + 1] == "0.001" and l_tf[l_tf.index("--d") + 1] == "384"
    assert l_tf[l_tf.index("--tokens") + 1] == str(128 * M) and l_tf[l_tf.index("--batch") + 1] == "8"
    l_h = dict(lad)["L_hybrid_2M_s1"]
    assert l_h[l_h.index("--lr") + 1] == "0.0005" and l_h[l_h.index("--lr_mem") + 1] == "0.03"
    sens = dict(sj.sensitivity_cells({"tf": 1e-3, "hybrid": 5e-4}))
    assert len(sens) == 4 and all(n.startswith("X_") for n in sens)
    b32 = sens["X_L_tf_32M_b32_s1"]
    assert b32[b32.index("--batch") + 1] == "32" and b32[b32.index("--lr") + 1] == "0.001"
    half = sens["X_L_tf_128M_halflr_s1"]
    assert half[half.index("--lr") + 1] == "0.0005"
    assert sj.expected_names() == set(names)


def test_choose_lr_ties_and_edges():
    assert sj.choose_lr([(1.60, 1e-3), (1.62, 2e-3), (1.65, 4e-3)]) == 1e-3
    assert sj.choose_lr([(1.602, 1e-3), (1.600, 2e-3)]) == 1e-3         # tied within 0.003 -> lower rate
    assert sj.choose_lr([(1.610, 1e-3), (1.600, 2e-3)]) == 2e-3
    assert set(sj.LR_EDGE) == {min(sj.LR_GRID), max(sj.LR_GRID)}


def test_tune_edge_rule_runs_one_extra_point(tmp_path, monkeypatch):
    """tf's best grid point is the lowest edge -> 1.25e-4 is run and wins; hybrid's best is the upper
    edge -> 8e-3 is run and loses; the choice is written once and reused without re-running."""
    val = {("tf", 1.25e-4): 1.69, ("tf", 2.5e-4): 1.70, ("tf", 5e-4): 1.72, ("tf", 1e-3): 1.75,
           ("tf", 2e-3): 1.80, ("tf", 4e-3): 1.90, ("hybrid", 2.5e-4): 1.70, ("hybrid", 5e-4): 1.68,
           ("hybrid", 1e-3): 1.66, ("hybrid", 2e-3): 1.65, ("hybrid", 4e-3): 1.64, ("hybrid", 8e-3): 1.66}
    ran = []

    def fake_run(cells, out, workers, device):
        for name, args in cells:
            arm, lr = args[args.index("--arm") + 1], float(args[args.index("--lr") + 1])
            ran.append(name)
            (out / "runs").mkdir(parents=True, exist_ok=True)
            (out / "runs" / f"{name}.json").write_text(json.dumps({"val_bpc": val[(arm, lr)], "config": {"lr": lr}}))
        return []

    monkeypatch.setattr(sj, "run_cells", fake_run)
    rec = sj.tune(tmp_path, 1, "cpu", sj.tune_cells())
    assert rec["edge_points"] == ["tune_L_tf_lr0.000125", "tune_L_hybrid_lr0.008"]
    assert rec["tf"] == 1.25e-4 and rec["hybrid"] == 4e-3
    assert len(ran) == 12 and (tmp_path / "tune_choice.json").exists()
    assert sj.tune(tmp_path, 1, "cpu", sj.tune_cells())["tf"] == 1.25e-4 and len(ran) == 12


def test_smoke_never_touches_test_split():
    cells = sj.smoke(sj.ladder_cells({"tf": 1e-3, "hybrid": 1e-3}), "ladder")
    assert cells and all(a[a.index("--test_chars") + 1] == "0" for _, a in cells)
    assert all(n.endswith("_s1") for n, _ in cells)


def _write(out, name, arm, tokens, seed, bpc):
    (out / "runs").mkdir(parents=True, exist_ok=True)
    unit = 8192 if arm == "memory" else 2048
    (out / "runs" / f"{name}.json").write_text(json.dumps({"arm": arm, "seed": seed, "tokens": tokens // unit * unit,
                                                           "test_bpc": bpc, "val_bpc": bpc, "tok_per_s": 1e5,
                                                           "gpu": "test", "config": {"lr": 1e-3, "batch": 8}}))


def _fill(out, large):
    for s, j in zip((1, 2, 3), (-0.001, 0.0, 0.001)):
        for (size, arm, tok), (mean, _) in sv.GATE.items():
            name = f"memory_only_s{s}" if arm == "memory" else f"{size}_{arm}_{tok // M}M_s{s}"
            _write(out, name, arm, tok, s, mean + j)
        for (arm, tok), mean in large.items():
            _write(out, f"L_{arm}_{tok // M}M_s{s}", arm, tok, s, mean + j)


LARGE = {("tf", 2 * M): 2.10, ("tf", 8 * M): 1.80, ("tf", 32 * M): 1.58, ("tf", 128 * M): 1.45,
         ("hybrid", 2 * M): 1.64, ("hybrid", 8 * M): 1.57, ("hybrid", 32 * M): 1.50, ("hybrid", 128 * M): 1.44}


def test_verdict_partial_fail(tmp_path):
    _fill(tmp_path, LARGE)
    res = sv.main(["--out", str(tmp_path)])
    assert res["gate_pass"]
    assert [b["pass"] for b in res["bars"]] == [True, True, False]
    assert res["bars"][2]["reading"] == "reversed"
    assert res["claim_status"] == "FAIL (holds through S2 only)"
    m = res["reported"]["token_multiplier"]["L/2M"]
    assert m["bound"] == "estimate" and 4 < m["value"] < 16 and len(m["per_seed"]) == 3


def test_verdict_gate_failure_blocks_claim(tmp_path):
    large = {("tf", t): 2.0 for t in (2 * M, 8 * M, 32 * M, 128 * M)}
    large.update({("hybrid", t): 1.5 for t in (2 * M, 8 * M, 32 * M, 128 * M)})
    _fill(tmp_path, large)
    p = tmp_path / "runs" / "S_hybrid_8M_s1.json"
    r = json.loads(p.read_text())
    r["test_bpc"] = 1.70                                                   # pushes the small-core mean out of band
    p.write_text(json.dumps(r))
    res = sv.main(["--out", str(tmp_path)])
    assert not res["gate_pass"] and res["claim_status"].startswith("NOT-ESTABLISHED")


def test_missing_gate_cell_is_incomplete_not_a_gate_failure(tmp_path):
    _fill(tmp_path, LARGE)
    (tmp_path / "runs" / "S_tf_2M_s2.json").unlink()
    assert sv.main(["--out", str(tmp_path)])["claim_status"] == "INCOMPLETE"


def test_stray_files_are_ignored_and_listed(tmp_path):
    _fill(tmp_path, LARGE)
    _write(tmp_path, "L_tf_8M_s0", "tf", 8 * M, 0, 9.9)                   # not a registered cell
    _write(tmp_path, "L_tf_8M_s1.r1", "tf", 8 * M, 1, 9.9)                # duplicate run
    res = sv.main(["--out", str(tmp_path)])
    assert "L_tf_8M_s0.json" in res["unexpected_files_ignored"]
    assert "L_tf_8M_s1.r1.json" in res["unexpected_files_ignored"]
    assert res["claim_status"] == "FAIL (holds through S2 only)"


def test_smoke_manifest_is_never_scored(tmp_path):
    _fill(tmp_path, LARGE)
    (tmp_path / "manifest.json").write_text(json.dumps({"smoke": True}))
    assert sv.main(["--out", str(tmp_path)])["claim_status"] == "SMOKE (not a result)"


def test_verdict_incomplete(tmp_path):
    _fill(tmp_path, {("tf", 8 * M): 1.8, ("hybrid", 2 * M): 1.6})
    assert sv.main(["--out", str(tmp_path)])["claim_status"] == "INCOMPLETE"
