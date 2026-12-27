# PR-2026-11-13-01 — operational log (written by the session that ran it)

Times are the machine's local clock, 2026-11-13 / 14. Machine: see `../HARDWARE.json`.

| Time | Event | Evidence |
|---|---|---|
| 22:18–22:53 | Exploratory pilots (seed 0, selection on validation only) | `results/exploratory/memcore_2026-11-13/pilots/`, `logs/` |
| 22:19–22:22 | Automated code audit before freezing (4 lenses + verification) | `audit1_code_pre-freeze_22-22.json` |
| 22:49 | Integrity check: text8 SHA-256 equals the repo's `.sha256`; cached memory equals a fresh build bit-for-bit (fresh build took 64.6 s while pilot jobs were running — console only, not in a JSON) | session console |
| 22:55:13 | Protocol frozen: SHA-256 of the document and of the executed code | `../REGISTRATION.json` |
| 22:55:30 | Ladder launched, 28 cells, 5 workers | `../jobs.json`, `../logs/` |
| 23:04 | Unregistered post-hoc analysis on the registered test slice: online (prequential) evaluation of MEMORY-ONLY s1 | `../online/` |
| 23:07 | Automated audit of the exploratory code: no findings | `audit2_exploratory_code_23-07.json` |
| 23:11 | OS process priority of the two 32M cells raised to AboveNormal, exploratory probes lowered to Idle (PowerShell `PriorityClass`), because the 32M hybrid cell was projected to finish too late. Affects wall-clock seconds of other cells only | this log (no other record) |
| 23:28 | Automated protocol-vs-code / claims audit: found that `memcore/verdict.py` could pass B1 on one budget | `audit3_protocol_claims_23-28.json` |
| 23:27–23:35 | `verdict.py` corrected to conform to the frozen §4 (registered copy kept); regression tests added; pre-registration ADDENDUM 23:35 | `verdict_as_registered_22-55.py`, `tests/test_memcore_verdict.py` |
| ~23:38 | The agent session restarted; every in-flight process was killed. 7 cells had results; 4 cells (HYBRID 2M s2, s3; TF 32M s1; HYBRID 32M s1) died without a result file | cell JSON `finished` / `started` stamps, `../logs/` |
| 23:40:45 | Remaining 21 cells restarted from step 0 as a detached process, same args, gated cells first | `../jobs_resume.json`; ADDENDUM 23:42 |
| 00:47:27 | Last gated cell (HYBRID 8M s3) finished | `../runs/hybrid_128x4_8M_s3.json` |
| 00:47:44 | **First and only gated verdict computation**: all three bars pass (9 reported-only cells still running) | `verdict_first_computation_2026-11-14_00-47-44.json` |
| 00:50– | Exploratory word-embedding probes started at Idle priority | `results/exploratory/memcore_2026-11-13/wordemb/` |
| 01:05 | Automated audit of the write-up (numbers vs `verdict.json`, overclaim, addenda facts): all result numbers match; wording fixes applied | `audit4_verdict_writeup_01-05.json` |
| 01:10 | Pre-registration ADDENDUM 01:10 (verdict record, clarifications) | protocol document |
| 01:42–01:55 | Exploratory probe (Idle priority): word-aware memory + the same core, validation only | `results/exploratory/memcore_2026-11-13/v2core/` |
| 01:55:46 | Last cell (HYBRID 32M s1) present: 28 / 28. Verdict regenerated on the complete set — same bars, all pass, `complete: true`, integrity clean | `../verdict.json`, `../finalize.log` |
| 01:55:48 | Post-run hash verification: changed = protocol document (addenda), `memcore/verdict.py` (conformance fix), `INDEX.md`; every file the cells execute unchanged | `../REGISTRATION_VERIFY.json` |
| 01:55–01:58 | Interleaved step-time benchmark on an idle CPU (B=8 and B=32, 8 threads) | `../bench/` |
| 01:58–02:01 | Online (prequential) evaluation of MEMORY-ONLY s1, HYBRID 8M s1, HYBRID 32M s1 — outside the registration | `../online/` |
| 02:01 | Text samples from the seed-1 checkpoints | `../samples.md` |
| 02:01–02:16 | Whole-test (4,999,936 characters) re-evaluation of five seed-1 checkpoints — outside the registration | `../fulltest/` |
| 02:16:21 | Pipeline finished; tables and figure regenerated (figure time panel from the benchmark) | `../tables.md`, `../frontier.png` |
