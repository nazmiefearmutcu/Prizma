| Kol | Gradyan tokeni | n | Test BPC (ort.) | ss | Doğrulama BPC | Eğitim süresi (s) | Parametre |
|---|---|---|---|---|---|---|---|
| Transformer (baseline) | 2M | 3 | **2,2903** | 0,0167 | 2,2658 | 840 | 795.136 |
| Transformer (baseline) | 8M | 3 | **1,9766** | 0,0134 | 1,9237 | 1591 | 795.136 |
| Transformer (baseline) | 32M | 1 | **1,8242** | — | 1,7673 | 5023 | 795.136 |
| Transformer, lr 4e-3 (duyarlılık) | 8M | 1 | **1,9900** | — | 1,9314 | 1603 | 795.136 |
| Transformer + öğrenilen seyrek bellek | 2M | 1 | **1,9338** | — | 1,8764 | 480 | 42.738.176 |
| Transformer + öğrenilen seyrek bellek | 8M | 1 | **1,7914** | — | 1,7367 | 1556 | 42.738.176 |
| Yalnızca bellek (çekirdek yok) | 0 (40 skaler: 3M) | 3 | **1,6783** | 0,0004 | 1,6151 | 84 | 40 |
| MemCore (bellek + aynı çekirdek) | 0,5M | 3 | **1,6765** | 0,0008 | 1,6131 | 125 | 805.160 |
| MemCore (bellek + aynı çekirdek) | 2M | 3 | **1,6548** | 0,0034 | 1,5949 | 723 | 805.160 |
| MemCore (bellek + aynı çekirdek) | 8M | 3 | **1,6385** | 0,0026 | 1,5788 | 2006 | 805.160 |
| MemCore (bellek + aynı çekirdek) | 32M | 1 | **1,6079** | — | 1,5529 | 5530 | 805.160 |
| MemCore-S (7x küçük çekirdek) | 8M | 3 | **1,6431** | 0,0017 | 1,5828 | 826 | 104.360 |
| MemCore + öğrenilen seyrek bellek | 2M | 1 | **1,6608** | — | 1,5987 | 647 | 42.748.200 |
| MemCore + öğrenilen seyrek bellek | 8M | 1 | **1,6340** | — | 1,5745 | 1716 | 42.748.200 |

| Eşik | Karşılaştırma | Fark (BPC) | %95 GA | p | Sonuç |
|---|---|---|---|---|---|
| B1 (≥ 0,20) | TF − hibrit, 2M token | 0,6354 | [0,5961; 0,6748] | 0.0003 | GEÇTİ |
| B1 (≥ 0,20) | TF − hibrit, 8M token | 0,3381 | [0,3064; 0,3698] | 0.0012 | GEÇTİ |
| B1 (≥ 0,20) | TF − hibrit, 32M token | 0,2163 | — | — | betimsel (eşik değil): lehte |
| B2 (4×) | TF@8M − hibrit@2M | 0,3217 | [0,2909; 0,3525] | 0.00014 | GEÇTİ |
| B2 (16×) | TF@32M − hibrit@2M | 0,1694 | — | — | betimsel (eşik değil): lehte |
| B2 betimsel (4×) | hybrid@500000 vs tf@2000000 | 0,6138 | — | — | lehte |
| B2 betimsel (16×) | hybrid@500000 vs tf@8000000 | 0,3001 | — | — | lehte |
| B2 betimsel (64×) | hybrid@500000 vs tf@32000000 | 0,1477 | — | — | lehte |
| B3 (≥ 0,02) | yalnızca-bellek − hibrit@8M | 0,0399 | [0,0335; 0,0462] | 0.0025 | GEÇTİ |

Tüm eşikler: GEÇTİ | koşu tam: evet
Baseline lr duyarlılığı (tf-lr0.004@8000000): test 1,9900, kayıtlı baseline ort. 1,9766; kayıtlı baseline'ı geçiyor mu: hayır; aynı bütçede hibrite fark: 0,3516

### Araya girmeli adım-süresi ölçümü
- `bench_d128L4_b32_thr8.json`: {"torch": "2.14.0+cpu", "train_ms_per_step": {"tf": 409.25119999883464, "hybrid": 486.02869999740506}, "train_tok_per_s": {"tf": 20017.045765591713, "hybrid": 16854.971733240727}, "train_step_ratio_hybrid_over_tf": 1.1876048255907106, "hybrid_mem_lookup_ms": 16.41975000529783, "hybrid_mem_lookup_share": 0.03378349880446462, "eval_ms_per_batch": {"tf": 548.4901499949046, "hybrid": 689.4954499948653}, "eval_tok_per_s": {"tf": 59742.18497871732, "hybrid": 47524.60658042634}, "eval_ratio_hybrid_over_tf": 1.25707900132987, "when": "2026-11-14T01:57:46"}
- `bench_d128L4_b8_thr8.json`: {"torch": "2.14.0+cpu", "train_ms_per_step": {"tf": 101.41070000099717, "hybrid": 130.95714999508345}, "train_tok_per_s": {"tf": 20195.107616650534, "hybrid": 15638.703194723528}, "train_step_ratio_hybrid_over_tf": 1.2913543639260527, "hybrid_mem_lookup_ms": 4.639749997295439, "hybrid_mem_lookup_share": 0.035429527883507166, "eval_ms_per_batch": {"tf": 528.7019000097644, "hybrid": 684.589850003249}, "eval_tok_per_s": {"tf": 61978.214943798805, "hybrid": 47865.15604904818}, "eval_ratio_hybrid_over_tf": 1.2948503684034531, "when": "2026-11-14T01:56:46"}

### Çevrimiçi (gradyansız) öğrenme
- `online_hybrid_128x4_32M_s1_test1000000.json`: {"ckpt": "C:\\Users\\Kullanıcı\\Prizma\\results\\memcore_PR-2026-11-13-01\\ckpt\\hybrid_128x4_32M_s1.pt", "arm": "hybrid", "split": "test", "chars": 1000000, "update_every_chars": 2048, "static_bpc": 1.6078618537904863, "online_bpc": 1.5934236221609344, "gain_bpc": 0.014438231629551934, "online_eval_seconds": 41.42555050000374, "counting_seconds": 0.7817704001208767, "gradient_steps_used_for_adaptation": 0, "events_counted_online": 999936, "online_updates": 489, "memory_ranges_first3_and_last": [[0, 90000000], [95000000, 95002048], [95002048, 95004096], [95999424, 95999936]], "when": "2026-11-14T02:00:56"}
- `online_hybrid_128x4_8M_s1_test1000000.json`: {"ckpt": "C:\\Users\\Kullanıcı\\Prizma\\results\\memcore_PR-2026-11-13-01\\ckpt\\hybrid_128x4_8M_s1.pt", "arm": "hybrid", "split": "test", "chars": 1000000, "update_every_chars": 2048, "static_bpc": 1.64149817829155, "online_bpc": 1.6262344639737008, "gain_bpc": 0.015263714317849342, "online_eval_seconds": 37.25385169999208, "counting_seconds": 0.7174152998632053, "gradient_steps_used_for_adaptation": 0, "events_counted_online": 999936, "online_updates": 489, "memory_ranges_first3_and_last": [[0, 90000000], [95000000, 95002048], [95002048, 95004096], [95999424, 95999936]], "when": "2026-11-14T01:59:28"}
- `online_memory_only_s1_test1000000.json`: {"ckpt": "results\\memcore_PR-2026-11-13-01\\ckpt\\memory_only_s1.pt", "arm": "memory", "split": "test", "chars": 1000000, "update_every_chars": 2048, "static_bpc": 1.6782407353640665, "online_bpc": 1.6621055144886063, "gain_bpc": 0.016135220875460154, "online_eval_seconds": 57.18906499999866, "counting_seconds": 1.2012031999620376, "gradient_steps_used_for_adaptation": 0, "when": "2026-11-13T23:04:04"}
- `online_memory_only_s1_test1000000.r1.json`: {"ckpt": "C:\\Users\\Kullanıcı\\Prizma\\results\\memcore_PR-2026-11-13-01\\ckpt\\memory_only_s1.pt", "arm": "memory", "split": "test", "chars": 1000000, "update_every_chars": 2048, "static_bpc": 1.6782407353640665, "online_bpc": 1.6621055144886063, "gain_bpc": 0.016135220875460154, "online_eval_seconds": 8.1250044000044, "counting_seconds": 0.6465032998676179, "gradient_steps_used_for_adaptation": 0, "events_counted_online": 999936, "online_updates": 489, "memory_ranges_first3_and_last": [[0, 90000000], [95000000, 95002048], [95002048, 95004096], [95999424, 95999936]], "when": "2026-11-14T01:58:06"}

### Tam test kümesi (5M karakter)
- `hybrid_128x4_32M_s1_test5000000.json`: {"ckpt": "C:\\Users\\Kullanıcı\\Prizma\\results\\memcore_PR-2026-11-13-01\\ckpt\\hybrid_128x4_32M_s1.pt", "arm": "hybrid", "split": "test", "chars": 5000000, "scored": 4999936, "bpc": 1.5950199145270842, "eval_seconds": 252.66433870000765, "when": "2026-11-14T02:16:17"}
- `hybrid_128x4_8M_s1_test5000000.json`: {"ckpt": "C:\\Users\\Kullanıcı\\Prizma\\results\\memcore_PR-2026-11-13-01\\ckpt\\hybrid_128x4_8M_s1.pt", "arm": "hybrid", "split": "test", "chars": 5000000, "scored": 4999936, "bpc": 1.6287442266981897, "eval_seconds": 219.51238939999894, "when": "2026-11-14T02:09:09"}
- `memory_only_s1_test5000000.json`: {"ckpt": "C:\\Users\\Kullanıcı\\Prizma\\results\\memcore_PR-2026-11-13-01\\ckpt\\memory_only_s1.pt", "arm": "memory", "split": "test", "chars": 5000000, "scored": 4999936, "bpc": 1.6665713166641636, "eval_seconds": 40.914962800001376, "when": "2026-11-14T02:02:24"}
- `tf_128x4_32M_s1_test5000000.json`: {"ckpt": "C:\\Users\\Kullanıcı\\Prizma\\results\\memcore_PR-2026-11-13-01\\ckpt\\tf_128x4_32M_s1.pt", "arm": "tf", "split": "test", "chars": 5000000, "scored": 4999936, "bpc": 1.8087123910410536, "eval_seconds": 169.79612189999898, "when": "2026-11-14T02:12:02"}
- `tf_128x4_8M_s1_test5000000.json`: {"ckpt": "C:\\Users\\Kullanıcı\\Prizma\\results\\memcore_PR-2026-11-13-01\\ckpt\\tf_128x4_8M_s1.pt", "arm": "tf", "split": "test", "chars": 5000000, "scored": 4999936, "bpc": 1.9784741035101288, "eval_seconds": 178.95187760000408, "when": "2026-11-14T02:05:26"}

