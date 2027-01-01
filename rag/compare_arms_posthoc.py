"""compare_arms_posthoc.py: POST-HOC, READ-ONLY paired comparison of `rag-main` vs `rag-swapped`.

Status: written on 2027-01-01, AFTER the rag-swapped scorer totals were known and the 60 nonexistent answers
were read. It is NOT pre-registered. Every number it prints must be labeled post-hoc when reported.

What it does (stdlib only; run from rag/ with `python -I`; writes NOTHING; prints ids and counts, never
answer text):
  1. Pairs the ids both runs share (60 nonexistent_reference + 100 quote_verse) and checks they line up.
  2. 2x2 tables + exact two-sided McNemar for: declines (frozen secondary phrases), the pre-registered
     abstention / false-abstention flag, hit@5, answer-contains-gold, exact-whole.
  3. Retrieved top-5 identical per row? Do the decline flips happen where retrieval did NOT change?
  4. Quote rows: decline x "gold verse in the top 5" in each run (is a decline about the verse being absent?).
  5. Rows not stopped by EOS (token cap) in either run.

Limits: the decline flag is the FROZEN phrase heuristic, which misses "None of the provided verses contain ..."
(nonexist-010 in rag-main, nonexist-040/050 in rag-swapped). The eye reading of the 60 answers is done by
hand and reported next to these numbers; this script does not replace it.

Usage:  .venv/Scripts/python.exe -I compare_arms_posthoc.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

RAG = Path(__file__).resolve().parent
RES = RAG / "results"
sys.path.insert(0, str(RAG))             # `python -I` adds no directory
import score_context_abstention as sca   # noqa: E402  FROZEN phrase scorer (sha256 checked before running)

NONEX, QUOTE = "nonexistent_reference", "quote_verse"


def load_scored(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["id"]] = r
    return out


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar = two-sided binomial test of b vs c at p=0.5 (discordant pairs only)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def table(title: str, ids: list[str], a: dict[str, bool], b: dict[str, bool]) -> None:
    """a = rag-main flags, b = rag-swapped flags, one bool per id."""
    both = sum(1 for i in ids if a[i] and b[i])
    only_a = sum(1 for i in ids if a[i] and not b[i])
    only_b = sum(1 for i in ids if not a[i] and b[i])
    neither = len(ids) - both - only_a - only_b
    print(f"  {title:44} main={both + only_a:3}/{len(ids)}  swapped={both + only_b:3}/{len(ids)}  |"
          f" both={both} main-only={only_a} swapped-only={only_b} neither={neither}  |"
          f" exact McNemar p={mcnemar_exact(only_a, only_b):.3g}")


def main() -> int:
    M = {r["id"]: r for r in sca.load(RES / "rag-main.jsonl")}
    S = {r["id"]: r for r in sca.load(RES / "rag-swapped.jsonl")}
    Ms = load_scored(RES / "rag-main.scored.jsonl")
    Ss = load_scored(RES / "rag-swapped.scored.jsonl")

    shared = sorted(S)
    problems = [i for i in shared if i not in M or i not in Ms or i not in Ss or M[i]["subset"] != S[i]["subset"]]
    if problems:
        sys.exit(f"ids do not line up between the runs: {problems[:5]} ...")
    print(f"paired ids: {len(shared)} (rag-main has {len(M)}, rag-swapped has {len(S)})")

    dec = lambda R, i: bool(sca.matched(R[i].get("response") or ""))            # frozen phrase heuristic
    refs = lambda R, i: [x["ref"] for x in R[i]["retrieved"]]                   # retrieved top-5, in order

    for sub in (NONEX, QUOTE):
        ids = [i for i in shared if S[i]["subset"] == sub]
        print(f"\n== {sub}  ({len(ids)} paired rows)")
        dm = {i: dec(M, i) for i in ids}
        ds = {i: dec(S, i) for i in ids}
        table("declines citing the context (frozen phrases)", ids, dm, ds)
        if sub == NONEX:
            table("pre-registered 'says it does not exist'", ids,
                  {i: bool(Ms[i]["abstain"]) for i in ids}, {i: bool(Ss[i]["abstain"]) for i in ids})
        else:
            for key, label in (("false_abstain", "pre-registered false abstention"),
                               ("hitk", "gold verse in the top 5 (hit@5)"),
                               ("hit1", "gold verse at rank 1 (hit@1)"),
                               ("contains_gold", "answer contains the gold verse"),
                               ("exact_whole", "answer is exactly the gold verse")):
                table(label, ids, {i: bool(Ms[i][key]) for i in ids}, {i: bool(Ss[i][key]) for i in ids})
        same = [i for i in ids if refs(M, i) == refs(S, i)]
        same_set = [i for i in ids if sorted(refs(M, i)) == sorted(refs(S, i))]
        print(f"  retrieved top-5 identical (same refs, same order): {len(same)}/{len(ids)};"
              f" same refs as a set: {len(same_set)}/{len(ids)}")
        same_ids = set(same)
        for label, grp in (("retrieval identical", same), ("retrieval changed", [i for i in ids if i not in same_ids])):
            flips = [i for i in grp if dm[i] != ds[i]]
            print(f"    {label:20} rows={len(grp):3}  decline flag differs between the arms in {len(flips)}")

    qids = [i for i in shared if S[i]["subset"] == QUOTE]
    print("\n== quote_verse: decline (frozen phrases) x gold verse in the top 5, per run")
    for name, R, Sc in (("rag-main", M, Ms), ("rag-swapped", S, Ss)):
        for hit in (True, False):
            grp = [i for i in qids if bool(Sc[i]["hitk"]) == hit]
            d = [i for i in grp if dec(R, i)]
            print(f"  {name:12} gold in top-5={hit!s:5} rows={len(grp):3} declines={len(d):3}")
    d_ids = [i for i in qids if dec(S, i)]
    print("  rag-swapped quote declines (id:hit@5): " + ", ".join(f"{i}:{'Y' if Ss[i]['hitk'] else 'N'}" for i in d_ids))
    m_ids = [i for i in qids if dec(M, i)]
    print("  rag-main    quote declines (id:hit@5): " + (", ".join(f"{i}:{'Y' if Ms[i]['hitk'] else 'N'}" for i in m_ids) or "none"))

    print("\n== rows not stopped by EOS (token cap)")
    for name, R in (("rag-main", M), ("rag-swapped", S)):
        cut = [i for i in shared if R[i].get("done_reason") != "stop"]
        print(f"  {name:12} {len(cut)}/{len(shared)} {cut[:10]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
