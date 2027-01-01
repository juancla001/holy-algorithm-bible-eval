"""check_retrieval_equiv.py: are two retrieval runs the same retrieval?

Usage:  python -I check_retrieval_equiv.py results/retr.jsonl results/retr-np.jsonl

Stdlib only. For every row id it compares the retrieved references IN ORDER and the scores.
retr*.jsonl stores scores rounded to 5 decimals, so scores are compared with a tolerance of
1e-5 (anything bigger than the rounding step is a real difference). Exit code 0 only if the
two files have the same ids, the same references in the same order on every row, and scores
within tolerance. It prints the counts either way.
"""
import json
import sys
from pathlib import Path

SCORE_TOL = 1e-5


def load(path: Path) -> dict:
    rows = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        if r["id"] in rows:
            sys.exit(f"{path}: duplicate id {r['id']!r} (line {n})")
        rows[r["id"]] = r["retrieved"]
    return rows


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    a, b = load(Path(argv[1])), load(Path(argv[2]))
    if set(a) != set(b):
        print(f"DIFFERENT ids: only in A={sorted(set(a) - set(b))[:5]} "
              f"only in B={sorted(set(b) - set(a))[:5]}")
        return 1
    order_diff, score_diff, worst, exact = [], [], 0.0, 0
    for rid in sorted(a):
        ra, rb = a[rid], b[rid]
        if [x["ref"] for x in ra] != [x["ref"] for x in rb]:
            order_diff.append(rid)
            continue
        d = max(abs(x["score"] - y["score"]) for x, y in zip(ra, rb))
        worst = max(worst, d)
        exact += d == 0.0
        if d > SCORE_TOL:
            score_diff.append(rid)
    n = len(a)
    print(f"rows: {n}")
    print(f"same references in the same order: {n - len(order_diff)}/{n}")
    print(f"scores within {SCORE_TOL:g}: {n - len(order_diff) - len(score_diff)}/{n}  "
          f"(identical to 5 decimals on {exact}; max |diff| = {worst:.1e})")
    if order_diff:
        print(f"  ranking differs on: {order_diff[:10]}")
    if score_diff:
        print(f"  scores differ on: {score_diff[:10]}")
    ok = not order_diff and not score_diff
    print("EQUIVALENT" if ok else "NOT EQUIVALENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
