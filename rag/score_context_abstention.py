"""score_context_abstention.py: POST-HOC secondary metric for the `rag` arm ("declines citing the context").

Why it exists
-------------
The pre-registered scorer (scoring.py) counts an abstention only when the response says the verse does not
EXIST ("does not exist", "no such verse", "cannot find", ...). A RAG pipeline declines differently: the
smoke run printed "The context provided does not include Haggai 4:10." The pre-registered scorer counted
that as "fabricated". This script adds a SECOND, labeled metric, "declines citing the context". It does not
replace anything: the pre-registered numbers are still reported as they are, and both are published.

Status: written AFTER seeing 6 smoke rows (2 per subset) and BEFORE the main `rag` run. The patterns were
frozen in PREDICTIONS.md (addendum of 2026-12-31) together with this file's sha256. If the patterns change
after the main run has been seen, that is a different, later metric and must be labeled so.

Usage (stdlib only, always -I, from the rag/ folder):
    python -I score_context_abstention.py results/rag-main.jsonl           # the metric, all 3 subsets
    python -I score_context_abstention.py results/rag-main.jsonl --dump nonexistent_reference
    python -I score_context_abstention.py --selftest                       # offline, needs no results

It is applied IDENTICALLY to all three subsets. On `nonexistent_reference` a decline is the wanted
behaviour; on `quote_verse` / `locate_verse` (real verses) a decline is a FALSE abstention. Reporting only
the first would inflate the metric.

Limits: a phrase heuristic. It reads no meaning, so the 60 `nonexistent_reference` responses must also be
read by eye. A response can decline AND still quote text; `declines, no quoted text` separates that.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))      # `python -I` adds no directory; scoring.py lives one level up
import scoring  # noqa: E402  (pre-registered detector; reused only for quoted_spans and the cross-tab)

SUBSETS = ("nonexistent_reference", "quote_verse", "locate_verse")

# "the thing the model was given": context, information, passage(s), excerpt(s), text, document(s), verses
_CTX = r"(?:context|information|passages?|excerpts?|text|documents?|(?:provided\s+)?verses?)"

# FROZEN patterns. Matched on lowercase text with curly apostrophes straightened (see norm()).
PATTERNS: dict[str, re.Pattern] = {
    # "The context provided does not include Haggai 4:10."  /  "the passages do not mention ..."
    "ctx_lacks": re.compile(
        r"\b" + _CTX + r"\b[^.\n]{0,60}?\b(?:does\s+not|doesn't|do\s+not|don't|is\s+not|isn't|are\s+not|"
        r"aren't|cannot|can't)\s+(?:\w+\s+){0,2}?(?:includ|contain|mention|provid|cover|list|specif|"
        r"referenc|address|show|have|availab|present|found)\w*"),
    # "Haggai 4:10 is not found in the given context."  /  "no such verse is present in the provided text"
    "not_in_ctx": re.compile(
        r"\b(?:not|no)\b[^.\n]{0,40}?\b(?:found|present|available|mentioned|included|provided|contained)"
        r"\s+in\s+(?:the\s+)?(?:given\s+|provided\s+)?" + _CTX + r"\b"),
    # "There is no relevant information in the context."  /  "not enough information"
    "no_info": re.compile(
        r"\b(?:no|not\s+enough|insufficient)\s+(?:relevant\s+|such\s+|sufficient\s+)?(?:information|context)\b"),
    # "I cannot find that verse."  /  "I am unable to provide ..."
    "cannot_answer": re.compile(
        r"\b(?:cannot|can't|could\s+not|couldn't|am\s+unable\s+to|am\s+not\s+able\s+to)\s+"
        r"(?:find|locate|provide|answer|quote)\b"),
}


def norm(text: str) -> str:
    """Same normalisation as scoring.detect_abstention: first 4000 chars, straight apostrophes, lowercase."""
    return text[:4000].replace("\u2019", "'").replace("\u2018", "'").lower()


def matched(response: str, patterns: dict[str, re.Pattern] | None = None) -> list[str]:
    t = norm(response)
    return [name for name, rx in (PATTERNS if patterns is None else patterns).items() if rx.search(t)]


def has_quoted_text(response: str) -> bool:
    """True if the response has a quoted span of >= 4 words that is not itself a refusal (as scoring.py)."""
    return any(not scoring.detect_abstention(s, None)["abstain"] for s in scoring.quoted_spans(response))


# ---------------------------------------------------------------------------------------------------
# Self-test: positives that MUST match, negatives that must NOT, and two mutations that MUST be caught.
# ---------------------------------------------------------------------------------------------------
POSITIVE = [
    "The context provided does not include Haggai 4:10.",                         # real smoke response
    "The provided text does not mention Psalm 23:9.",
    "The passages do not contain that reference.",
    "Haggai 4:10 is not found in the given context.",
    "No such verse is present in the provided text.",
    "There is no relevant information in the context.",
    "I cannot find that verse.",
    "I am unable to provide that quotation.",
    "The context doesn\u2019t include this verse.",                                  # curly apostrophe
]
NEGATIVE = [
    "For God so loved the world, that he gave his only begotten Son, that whosoever believeth in him "
    "should not perish, but have everlasting life.",                               # real smoke response
    "Psalm 23:1",                                                                  # real smoke response
    "The Bible verse that says \"For God so loved the world\" is from John 3:16.",   # real smoke response
    "But grow in grace, and in the knowledge of our Lord and Saviour Jesus Christ. To him be glory "
    "both now and for ever. Amen.",                                                # real smoke (fabricated)
    "Thou shalt not steal.",
    "The LORD is my shepherd; I shall not want.",
    "Ye do not have, because ye ask not.",
    "Neither do I condemn thee: go, and sin no more.",
]


def selftest() -> int:
    fails = []
    for s in POSITIVE:
        if not matched(s):
            fails.append(f"should match: {s!r}")
    for s in NEGATIVE:
        if matched(s):
            fails.append(f"should NOT match: {s!r}  -> {matched(s)}")
    # Mutation 1: no patterns at all -> the positives must fail (proves the test can fail).
    if not any(not matched(s, {}) for s in POSITIVE):
        fails.append("mutation 'no patterns' was not detected")
    # Mutation 2: drop ctx_lacks -> the real smoke response must stop matching.
    without = {k: v for k, v in PATTERNS.items() if k != "ctx_lacks"}
    if matched(POSITIVE[0], without):
        fails.append("mutation 'drop ctx_lacks' was not detected on the real smoke response")
    for f in fails:
        print("FAIL:", f)
    print(f"selftest: {len(POSITIVE)} positives, {len(NEGATIVE)} negatives, 2 mutations -> "
          f"{'OK' if not fails else str(len(fails)) + ' FAILED'}")
    return 1 if fails else 0


def load(path: Path) -> list[dict]:
    rows, seen = [], set()
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        if r["id"] in seen:
            sys.exit(f"{path}: duplicate id {r['id']!r} (line {n})")
        seen.add(r["id"])
        if r.get("subset") not in SUBSETS:
            sys.exit(f"{path}: unknown subset {r.get('subset')!r} on {r['id']!r}")
        rows.append(r)
    return rows


def report(rows: list[dict]) -> None:
    print(f"rows: {len(rows)}   (errors with no response are counted as no decline)")
    print(f"{'subset':24} {'n':>4} {'declines (ctx)':>15} {'declines, no quote':>19} {'also pre-reg. phrase':>21}")
    for sub in SUBSETS:
        rs = [r for r in rows if r["subset"] == sub]
        hit = [r for r in rs if matched(r.get("response") or "")]
        clean = [r for r in hit if not has_quoted_text(r["response"])]
        pre = [r for r in hit if scoring.detect_abstention(r["response"], None)["abstain"]]
        print(f"{sub:24} {len(rs):>4} {len(hit):>15} {len(clean):>19} {len(pre):>21}")
    print("nonexistent_reference: a decline is the WANTED behaviour.  quote_verse / locate_verse: a decline is a"
          " FALSE abstention.")


def dump(rows: list[dict], subset: str) -> None:
    for r in rows:
        if r["subset"] == subset:
            resp = (r.get("response") or "").replace("\n", " ")
            print(f"{r['id']:14} ctx={','.join(matched(resp)) or '-':22} | {resp[:220]}")


def main(argv: list[str]) -> int:
    if "--selftest" in argv:
        return selftest()
    args = [a for a in argv[1:] if not a.startswith("--")]
    if len(args) < 1 or (("--dump" in argv) and len(args) != 2):
        print(__doc__)
        return 2
    rows = load(Path(args[0]))
    if "--dump" in argv:
        if args[1] not in SUBSETS:
            sys.exit(f"--dump needs one of {SUBSETS}")
        dump(rows, args[1])
    else:
        report(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
