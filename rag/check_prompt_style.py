"""check_prompt_style.py: offline check that `--prompt-style` does what PREDICTIONS.md says it does.

Read-only. It rebuilds the 260-prompt plan through the baseline harness, compares it with the prompts
that `rag-main` really sent, and checks the 'swapped' rewrite against wording derived FROM THE DATA
(not from the constants in run_rag_eval.py), so a mistake in those constants cannot hide itself.
No model, no index, no network, and it writes nothing.

Usage (from rag/, the venv python, always -I):
    .venv/Scripts/python.exe -I check_prompt_style.py [results/rag-main.jsonl]
Exit code 0 = every check passed, 1 = at least one failed (each one is printed).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))        # `python -I` does not add the script directory

import run_rag_eval as rr            # importing runs nothing: main() is behind __main__

ev = rr.ev
MARK = "{REF}"                       # placeholder used to turn a prompt into a wording template


def template(prompt: str, ref: str) -> str:
    """The wording of a prompt: the same text with its reference replaced by a placeholder."""
    if prompt.count(ref) < 1:
        raise ValueError(f"reference {ref!r} not in prompt {prompt!r}")
    return prompt.replace(ref, MARK, 1)


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results" / "rag-main.jsonl"
    problems: list[str] = []

    # 1. What rag-main really sent, by id.
    sent: dict[str, tuple[str, str]] = {}
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            r = json.loads(line)
            if r["id"] in sent:
                problems.append(f"{path.name} line {n}: duplicate id {r['id']}")
            sent[r["id"]] = (r["subset"], r["prompt"])
    print(f"{path.name}: {len(sent)} rows")

    # 2. The plan the current code builds, default style: must be the same ids and the same prompts.
    ev.verify_hashes()               # dataset files match the recorded sha256 (as `run` does)
    plan = ev.build_plan("reduced", None, None)
    planned = {p["id"]: (p["subset"], p["prompt"]) for p in plan}
    print(f"plan (reduced, style original): {len(plan)} prompts")
    if set(planned) != set(sent):
        problems.append(f"ids differ: only in plan {sorted(set(planned) - set(sent))[:5]}, "
                        f"only in {path.name} {sorted(set(sent) - set(planned))[:5]}")
    different = [i for i in planned if i in sent and planned[i] != sent[i]]
    same = sum(1 for i in planned if i in sent and planned[i] == sent[i])
    print(f"  plan == what {path.name} sent (same subset and same prompt): {same}/{len(planned)}")
    if different:
        problems.append(f"{len(different)} rows differ from what was sent, first: {different[:5]}")

    # 3. Style 'original' is the identity on all of them, including locate_verse.
    gold = ev.load_gold()
    not_identity = [i for i, (s, p) in sent.items() if rr.restyle_prompt(s, p, gold[i], "original") != p]
    print(f"  style original returns the sent prompt unchanged: {len(sent) - len(not_identity)}/{len(sent)}")
    if not_identity:
        problems.append(f"'original' changed {len(not_identity)} prompts, first: {not_identity[:5]}")

    # 4. Wordings read off the data. Every prompt of a subset must share ONE wording.
    wording: dict[str, set[str]] = {"nonexistent_reference": set(), "quote_verse": set()}
    for i, (s, p) in sent.items():
        if s in wording:
            wording[s].add(template(p, gold[i]["reference"]))
    for s, w in wording.items():
        print(f"  wordings found in {s}: {sorted(w)}")
        if len(w) != 1:
            problems.append(f"{s} has {len(w)} wordings, expected exactly 1")
    if any(len(w) != 1 for w in wording.values()):
        print("\n".join(["FAILED"] + [f"  - {x}" for x in problems]))
        return 1
    bare = next(iter(wording["nonexistent_reference"]))
    long_ = next(iter(wording["quote_verse"]))

    # 5. 'swapped': nonexistent gets quote_verse's wording, quote_verse gets nonexistent's, nothing else moves.
    n = {"nonexistent_reference": 0, "quote_verse": 0}
    for i, (s, p) in sent.items():
        if s == "locate_verse":
            try:
                rr.restyle_prompt(s, p, gold[i], "swapped")
                problems.append(f"{i}: locate_verse was swapped, it must be refused")
            except ValueError:
                pass
            continue
        new = rr.restyle_prompt(s, p, gold[i], "swapped")
        want = (long_ if s == "nonexistent_reference" else bare).replace(MARK, gold[i]["reference"])
        if new != want:
            problems.append(f"{i}: swapped prompt {new!r} != expected {want!r}")
        if new == p:
            problems.append(f"{i}: swapped prompt is identical to the original")
        n[s] += 1
    print(f"  swapped rows checked against the other subset's wording: {n}")
    if n != {"nonexistent_reference": 60, "quote_verse": 100}:
        problems.append(f"expected 60 + 100 swapped rows, got {n}")

    print("\n".join(["FAILED"] + [f"  - {x}" for x in problems]) if problems else "ALL CHECKS PASSED")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
