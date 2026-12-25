#!/usr/bin/env python3
"""compare_runs.py - offline reproducibility check between two runs of the SAME prompts.

    python -I compare_runs.py --a main --b locate-cap160 --subset locate_verse

Reads results/<run>.jsonl for both runs (read-only: no network, nothing is written) and, for
every id present in both, compares the stored raw responses:

  identical   same text. Expected when run A stopped on its own (done_reason "stop"):
              temperature 0 and seed 0 should give the same answer under a larger cap.
  extends     A was cut by its token cap (done_reason "length") and B's text starts with
              A's text. Expected for greedy decoding: B just kept going.
  DIVERGED    anything else. Either the model is not deterministic on this machine, or the
              setup differs. The first differing character index is printed for each.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
RUN_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")  # same rule as run_eval.py


def load_run(run_id: str, subset: str) -> dict:
    """id -> record, for one subset; error rows are skipped. Unparseable lines are skipped."""
    if not RUN_ID_RE.match(run_id) or run_id.startswith("."):
        sys.exit(f"ERROR: invalid run id {run_id!r}")
    path = (RESULTS_DIR / f"{run_id}.jsonl").resolve()
    if path.parent != RESULTS_DIR.resolve() or not path.is_file():
        sys.exit(f"ERROR: no results file for run {run_id!r}")
    recs: dict = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if (isinstance(rec, dict) and rec.get("subset") == subset
                    and "error" not in rec and isinstance(rec.get("response"), str)):
                recs[rec["id"]] = rec
    return recs


def first_diff(x: str, y: str) -> int:
    for i, (cx, cy) in enumerate(zip(x, y)):
        if cx != cy:
            return i
    return min(len(x), len(y))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--a", required=True, help="run id of the first run (e.g. main)")
    ap.add_argument("--b", required=True, help="run id of the second run (e.g. locate-cap160)")
    ap.add_argument("--subset", default="locate_verse")
    args = ap.parse_args()

    a, b = load_run(args.a, args.subset), load_run(args.b, args.subset)
    common = sorted(set(a) & set(b))
    print(f"{args.subset}: {len(a)} rows in {args.a}, {len(b)} in {args.b}, {len(common)} in both")

    stats = {"stop": {"identical": 0, "diverged": 0}, "length": {"extends": 0, "diverged": 0}}
    diverged = []
    for rid in common:
        ra, rb = a[rid]["response"], b[rid]["response"]
        reason = "length" if a[rid].get("done_reason") == "length" else "stop"
        if reason == "stop":
            ok = ra == rb
            stats["stop"]["identical" if ok else "diverged"] += 1
        else:
            ok = rb.startswith(ra) or rb.startswith(ra.rstrip())
            stats["length"]["extends" if ok else "diverged"] += 1
        if not ok:
            diverged.append((rid, reason, first_diff(ra, rb)))

    n_stop = sum(stats["stop"].values())
    n_len = sum(stats["length"].values())
    print(f"A stopped on its own : {stats['stop']['identical']}/{n_stop} identical in B, "
          f"{stats['stop']['diverged']} diverged")
    print(f"A cut by its cap     : {stats['length']['extends']}/{n_len} are a prefix of B's text, "
          f"{stats['length']['diverged']} diverged")
    for rid, reason, idx in diverged:
        print(f"  DIVERGED {rid} (A reason={reason}) first difference at character {idx}")
    if not diverged:
        print("no divergence: greedy decoding was reproducible on these rows")


if __name__ == "__main__":
    main()
