# PR-2026-11-14-01 — operational log

Times are the machine's local clock, 2026-11-14. Machine: `../memcore_PR-2026-11-13-01/HARDWARE.json`.

| Time | Event | Evidence |
|---|---|---|
| 12:15 | Train-split word statistics built (vocabulary 239,974; 127,668 seen ≥ 2×; 15,070,806 distinct word 8-grams) | cache `D:\prizma-cache\memcore\gen_train_stats` |
| 12:16:34 | Protocol frozen: SHA-256 of the document, code, judge script and the seven checkpoints | `REGISTRATION.json` |
| 12:16:4x | 160 test-split prompts fixed (first at 95,000,003, last at 99,999,299) | `prompts.npz` |
| 12:16:50 | Generation started as three detached processes (3 threads each) | `logs/gen_P*.log` |
| 12:18–12:5x | Generation runs finished one by one (seconds per run in each `generations/*.json`) | `generations/` |
| 12:41:43 | Blinded judge batches built (800 items, 10 × 80); judge script hash re-checked = registered | `judge/batch_*.json`, `private/judge_key.json` |
| 12:42 | Blind judging launched: 10 Haiku judges, each reading one batch file | workflow run `wf_d8d69dc2-90e` |
| 12:43 | Judging finished: 800/800 judgments, no retry | `judge/judgments.json` |
| 12:48 | Last generation run finished (11/11) | `generations/` |
| 12:48 | Objective metrics and the single verdict computation: V, G1, G2, G3, G4 all PASS | `metrics_per_sample.json`, `gen_verdict.json`, `gen_verdict_first_computation.json` |
| 12:49 | Exploratory: validity-matched win shares (post hoc) | `exploratory/robustness_primary.json` |
| 12:49–12:50 | Exploratory: second blind panel, spelling ignored, same items | workflow `wf_dadd2907-9fc`, `exploratory/judgments_coherence.json`, `exploratory/robustness_coherence.json` |
| 12:51 | Outcome addendum in the protocol; INDEX row → ANALYZED | protocol document, `INDEX.md` |
| 12:52 | First post-run hash check wrongly listed the checkpoints as changed: `memcore/register.py --verify` re-hashed the PR-2026-11-13-01 default file list instead of this registration's recorded files (a bug in the verification tool, not a file change). Fixed to re-hash exactly the recorded files | `memcore/register.py` |
| 12:53 | Hash check re-run: only the protocol document changed (the outcome addendum); code, judge script and all seven checkpoints unchanged | `REGISTRATION_VERIFY.json` |
| 12:54 | Automated audit of code, numbers and wording launched | workflow `wf_c75374bb-27c` |
| 12:58 | Audit result: code and every number confirmed; wording corrections applied (vocabulary confound also for G1; "mostly vocabulary" softened; status, judge order consistency, limits added); correction addendum appended | `audits/audit_generation_12-58.json`, protocol document |
