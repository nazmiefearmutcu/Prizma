"""Freeze evidence for a pre-registration: SHA-256 of the protocol document and of every code file the
claim cells execute, written BEFORE the first cell starts; `--verify` re-hashes them afterwards.

    python -m memcore.register --out results/memcore_PR-2026-11-13-01            # at registration
    python -m memcore.register --out results/memcore_PR-2026-11-13-01 --verify   # after the run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FILES = ["docs/preregistry/2026-11-13-memcore-equal-compute.md", "memcore/data.py", "memcore/memory.py",
         "memcore/model.py", "memcore/train.py", "memcore/jobs.py", "memcore/make_ladder.py",
         "memcore/verdict.py", "seq/transformer.py", "seq/stats.py", "tests/test_memcore.py"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--id", default="PR-2026-11-13-01")
    ap.add_argument("--files", nargs="*", default=None, help="replace the default file list (other registrations)")
    a = ap.parse_args(argv)
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    reg = out / "REGISTRATION.json"
    files = a.files if a.files is not None else FILES
    if a.verify:
        old = json.loads(reg.read_text(encoding="utf-8"))
        # re-hash exactly the files this registration recorded (not the default list)
        now = {f: (sha(REPO / f) if (REPO / f).exists() else None) for f in old["sha256"]}
        changed = [f for f, h in old["sha256"].items() if now.get(f) != h]
        rep = {"verified_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "registered_at": old["registered_at"],
               "unchanged": not changed, "changed_files": changed}
        (out / "REGISTRATION_VERIFY.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
        print(json.dumps(rep, indent=1))
        return rep
    assert not reg.exists(), "already registered; registrations are immutable"
    now = {f: sha(REPO / f) for f in files + a.extra}
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--short"], cwd=REPO, capture_output=True, text=True).stdout
    rec = {"id": a.id, "registered_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "git_head": head, "working_tree_uncommitted": dirty.splitlines(),
           "note": "Commits are owner-gated in this session, so the freeze is evidenced by these hashes "
                   "(protocol + executed code) taken before the first claim cell started.",
           "sha256": now}
    reg.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps(rec, indent=1))
    return rec


if __name__ == "__main__":
    main()
