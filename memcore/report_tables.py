"""Emit the Markdown tables of the MemCore report straight from the result JSONs (no hand-copied numbers).

    python -m memcore.report_tables --dir results/memcore_PR-2026-11-13-01 > tables.md
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

NAMES = {"tf": "Transformer (baseline)", "hybrid": "MemCore (bellek + aynı çekirdek)", "memory": "Yalnızca bellek (çekirdek yok)",
         "hybrid-64x2": "MemCore-S (7x küçük çekirdek)", "tf+emb": "Transformer + öğrenilen seyrek bellek",
         "hybrid+emb": "MemCore + öğrenilen seyrek bellek", "tf-lr0.004": "Transformer, lr 4e-3 (duyarlılık)"}


def f(v, n=4):
    return "—" if v is None else f"{v:.{n}f}".replace(".", ",")


def tok(b):
    return "—" if not b else (f"{b / 1e6:g}M".replace(".", ","))


def main(argv=None):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    a = ap.parse_args(argv)
    d = Path(a.dir)
    v = json.loads((d / "verdict.json").read_text(encoding="utf-8"))
    order = ["tf", "tf-lr0.004", "tf+emb", "memory", "hybrid", "hybrid-64x2", "hybrid+emb"]
    rows = sorted(v["table"], key=lambda t: (order.index(t["arm"]) if t["arm"] in order else 99, t["budget_tokens"]))
    print("| Kol | Gradyan tokeni | n | Test BPC (ort.) | ss | Doğrulama BPC | Eğitim süresi (s) | Parametre |")
    print("|---|---|---|---|---|---|---|---|")
    for t in rows:
        npar = f"{t['n_params']:,}".replace(",", ".")
        bud = tok(t["budget_tokens"]) if t["arm"] != "memory" else "0 (40 skaler: 3M)"
        print(f"| {NAMES.get(t['arm'], t['arm'])} | {bud} | {t['n']} | "
              f"**{f(t['test_bpc_mean'])}** | {f(t['test_bpc_sd'])} | {f(t['val_bpc_mean'])} | "
              f"{t['train_seconds_mean']:.0f} | {npar} |")
    print()
    b = v["bars"]
    print("| Eşik | Karşılaştırma | Fark (BPC) | %95 GA | p | Sonuç |")
    print("|---|---|---|---|---|---|")
    def outcome(e, gated):
        if gated:
            if not e.get("complete", "pass" in e):
                return "EKSİK (kayıtlı hücreler tamamlanmadı)"
            return "GEÇTİ" if e.get("pass") else "KALDI"
        return "betimsel (eşik değil): " + ("lehte" if e.get("pass_descriptive") else "aleyhte")

    for bud, e in b.get("B1", {}).items():
        ci = e.get("ci95")
        cis = "—" if not ci else f"[{f(ci[0])}; {f(ci[1])}]"
        p = e.get("p_holm")
        gated = e.get("required", "pass" in e)
        print(f"| B1 (≥ {f(e['margin'], 2)}) | TF − hibrit, {tok(int(bud))} token | {f(e['delta_tf_minus_hybrid'])} | {cis} | "
              f"{'—' if p is None else f'{p:.2g}'} | {outcome(e, gated)} |")
    for bud, e in b.get("B2", {}).items():
        ci = e.get("ci95")
        cis = "—" if not ci else f"[{f(ci[0])}; {f(ci[1])}]"
        pr = e.get("p_raw")
        gated = e.get("gated", "pass" in e)
        print(f"| B2 ({e['token_multiplier']:g}×) | TF@{tok(e['tf_budget'])} − hibrit@{tok(e['hybrid_budget'])} | "
              f"{f(e['delta_tf_minus_hybrid'])} | {cis} | {'—' if pr is None else f'{pr:.2g}'} | {outcome(e, gated)} |")
    for k, e in b.get("B2_descriptive_extensions", {}).items():
        print(f"| B2 betimsel ({e['token_multiplier']:g}×) | {k} | {f(e['tf_mean'] - e['hybrid_mean'])} | — | — | "
              f"{'lehte' if e['hybrid_better'] else 'aleyhte'} |")
    e = b.get("B3")
    if e:
        ci = e.get("ci95")
        cis = "—" if not ci else f"[{f(ci[0])}; {f(ci[1])}]"
        pr = e.get("p_raw")
        print(f"| B3 (≥ {f(e['margin'], 2)}) | yalnızca-bellek − hibrit@{tok(e['hybrid_budget'])} | "
              f"{f(e['delta_memory_minus_hybrid'])} | {cis} | {'—' if pr is None else f'{pr:.2g}'} | "
              f"{outcome(e, True)} |")
    print()
    print("Tüm eşikler:", "GEÇTİ" if v["all_gated_bars_pass"] else "GEÇMEDİ",
          "| koşu tam:" , "evet" if v.get("complete") else "HAYIR")
    integ = v.get("integrity", {})
    if integ.get("missing_cells"):
        print("Eksik hücreler:", ", ".join(integ["missing_cells"]))
    if integ.get("unexpected_or_duplicate_files") or integ.get("duplicate_cells"):
        print("Kullanılmayan fazladan dosyalar:", integ.get("unexpected_or_duplicate_files"), integ.get("duplicate_cells"))
    for k, s in (v.get("baseline_lr_sensitivity") or {}).items():
        better = "EVET — baseline bu lr ile daha iyi" if s["sensitivity_beats_registered_baseline"] else "hayır"
        gap = s.get("gap_to_hybrid_same_budget")
        print(f"Baseline lr duyarlılığı ({k}): test {f(s['sensitivity_test_bpc'])}, kayıtlı baseline ort. "
              f"{f(s['tf_registered_mean'])}; kayıtlı baseline'ı geçiyor mu: {better}; "
              f"aynı bütçede hibrite fark: {f(gap)}")
    print()
    for sub, title in (("bench", "Araya girmeli adım-süresi ölçümü"), ("online", "Çevrimiçi (gradyansız) öğrenme"),
                       ("fulltest", "Tam test kümesi (5M karakter)")):
        p = d / sub
        if p.exists():
            print(f"### {title}")
            for j in sorted(p.glob("*.json")):
                r = json.loads(j.read_text(encoding="utf-8"))
                keep = {k: r[k] for k in r if not k.startswith("raw") and k not in ("memory", "config", "memory_ranges_after")}
                print(f"- `{j.name}`: " + json.dumps(keep, ensure_ascii=False))
            print()


if __name__ == "__main__":
    main()
