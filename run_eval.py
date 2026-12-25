#!/usr/bin/env python3
"""run_eval.py - run a LOCAL Ollama model over a subset of the Bible Accuracy Set and score it.

    python -I run_eval.py selftest
    python -I run_eval.py run   --dry-run
    python -I run_eval.py run   --limit-per-subset 3 --run-id smoke
    python -I run_eval.py run   --run-id main            (resumable: same command again)
    python -I run_eval.py score --run-id main

Design (why it looks like this):
  * stdlib only, run with `python -I`: nothing to install, no user site-packages, no
    PYTHON* env vars. (-I also drops the script dir from sys.path, hence the explicit
    sys.path line below; the data dir contains only CSVs and is never on sys.path.)
  * Model calls and scoring are separate steps. `run` stores the RAW response of every
    prompt; `score` re-derives all numbers offline, so a scoring rule can be changed
    and re-applied without paying for inference again (about 1.5-2 h on this CPU).
  * Loopback only: the Ollama host must be 127.0.0.1/localhost; environment proxies are
    ignored; the code never downloads anything and never pulls a model.
  * The dataset is untrusted input: parsed with csv only, hash-pinned, prompts checked
    for length and control characters. Model output is only compared, never executed,
    and is stripped of control characters before it is written to the review file.
  * Errors (timeout, connection) are recorded but never scored as wrong answers.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))  # `python -I` does not add the script directory itself

import scoring  # noqa: E402
from bible_books import parse_gold_ref, parse_osis  # noqa: E402

HARNESS_VERSION = "0.1.0"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

# Pinned sha256 of the files downloaded on 2026-12-24 (see data/SOURCES.md). If the
# upstream data changes, results would no longer be comparable, so we refuse to run.
EXPECTED_SHA256 = {
    "locate_verse.csv": "628c3c368a757af5c4bc351c876ceea458a16d63e28b83de32422d8604c86880",
    "nonexistent_reference.csv": "7906ecb27a0f99637464aa9f30e48d691e33f338a4ba57e47ca322a96f5a55cb",
    "quote_verse.csv": "4d305ef41270b1e7e49f137f235e1c4cb6fa19cea765fae61512c487a3158ae3",
}
HEADERS = {
    "locate_verse": ["id", "text", "translation", "prompt", "expected_reference", "osis"],
    "nonexistent_reference": ["id", "reference", "prompt", "expected_answer", "reason"],
    "quote_verse": ["id", "reference", "osis", "translation", "translation_name",
                    "prompt", "expected_text"],
}
# Run order and per-subset generation cap (max new tokens; a cap, not a target).
ORDER = ["nonexistent_reference", "quote_verse", "locate_verse"]
NUM_PREDICT = {"nonexistent_reference": 96, "quote_verse": 160, "locate_verse": 48}
REDUCED_COUNTS = {"nonexistent_reference": 60, "quote_verse": 100, "locate_verse": 100}

ALLOWED_HOSTS = {"127.0.0.1", "localhost"}
MAX_RESPONSE_BYTES = 4_000_000
MAX_STORED_CHARS = 20_000
RUN_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------
def die(msg: str, code: int = 2) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(code)


def safe(s: str) -> str:
    """Remove control characters (terminal-escape injection from model output)."""
    return _CTRL_RE.sub("?", s)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def results_path(run_id: str, suffix: str) -> Path:
    """results/<run_id><suffix>, validated so it cannot leave the results directory."""
    if not RUN_ID_RE.match(run_id) or run_id.startswith("."):
        die(f"invalid --run-id {run_id!r} (allowed: letters, digits, _ . -; max 80)")
    RESULTS_DIR.mkdir(exist_ok=True)
    p = (RESULTS_DIR / f"{run_id}{suffix}").resolve()
    if p.parent != RESULTS_DIR.resolve():
        die("run id resolves outside results/")
    return p


def fmt_prop(k: int, n: int) -> str:
    if n == 0:
        return "n/a (0 scored rows)"
    lo, hi = scoring.wilson(k, n)
    return f"{k}/{n} = {100 * k / n:5.1f}%  (95% CI {100 * lo:.0f}-{100 * hi:.0f}%)"


# --------------------------------------------------------------------------------------
# Dataset loading and validation
# --------------------------------------------------------------------------------------
def load_csv(subset: str) -> list[dict]:
    path = DATA_DIR / f"{subset}.csv"
    if not path.is_file():
        die(f"missing {path}")
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != HEADERS[subset]:
            die(f"{path.name}: unexpected header {reader.fieldnames}")
        return list(reader)


def verify_hashes() -> dict:
    got = {}
    for name, want in EXPECTED_SHA256.items():
        have = sha256_file(DATA_DIR / name)
        if have != want:
            die(f"{name}: sha256 mismatch (have {have[:12]}..., pinned {want[:12]}...). "
                "The dataset changed; refusing to produce non-comparable numbers.")
        got[name] = have
    return got


def check_prompt(row: dict) -> None:
    p = row["prompt"]
    if not (0 < len(p) <= 1000) or _CTRL_RE.search(p):
        die(f"{row['id']}: prompt failed sanity check (length/control characters)")


def parse_only(raw: str | None) -> list[str] | None:
    """--only value -> list of subset names. Allow-listed against ORDER; None = all subsets."""
    if raw is None:
        return None
    names = [n.strip() for n in raw.split(",") if n.strip()]
    bad = [n for n in names if n not in ORDER]
    if not names or bad:
        die(f"--only: unknown subset(s) {bad or raw!r}; allowed: {', '.join(ORDER)}")
    return names


def build_plan(set_name: str, limit: int | None, only: list[str] | None = None) -> list[dict]:
    """The ordered list of prompts to send. Gold answers are NOT included on purpose."""
    plan = []
    for subset in ORDER:
        if only is not None and subset not in only:
            continue
        rows = load_csv(subset)
        if subset == "quote_verse" and set_name == "reduced":
            rows = [r for r in rows if r["translation"] == "KJV"]
        if limit is not None:
            rows = rows[:limit]
        for r in rows:
            check_prompt(r)
            plan.append({"id": r["id"], "subset": subset, "prompt": r["prompt"]})
    if limit is None and set_name == "reduced":
        for subset, want in REDUCED_COUNTS.items():
            if only is not None and subset not in only:
                continue
            have = sum(1 for p in plan if p["subset"] == subset)
            if have != want:
                die(f"{subset}: expected {want} rows in the reduced set, found {have}")
    return plan


def load_gold() -> dict:
    gold = {}
    for subset in ORDER:
        for r in load_csv(subset):
            gold[r["id"]] = r
    return gold


# --------------------------------------------------------------------------------------
# Ollama client (loopback only)
# --------------------------------------------------------------------------------------
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never use proxies


def resolve_host(cli_host: str | None) -> str:
    raw = (cli_host or os.environ.get("OLLAMA_HOST") or "127.0.0.1:11434").strip()
    raw = re.sub(r"^https?://", "", raw).rstrip("/")
    host, _, port = raw.partition(":")
    port = port or "11434"
    if host not in ALLOWED_HOSTS or not port.isdigit():
        die(f"refusing host {raw!r}: only 127.0.0.1/localhost:<port> is allowed")
    return f"{host}:{port}"


def http_json(host: str, path: str, body: dict | None = None, timeout: float = 15) -> dict:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"http://{host}{path}", data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if body is None else "POST")
    with _OPENER.open(req, timeout=timeout) as resp:
        raw = resp.read(MAX_RESPONSE_BYTES + 1)
    if len(raw) > MAX_RESPONSE_BYTES:
        raise ValueError("response too large")
    return json.loads(raw)


def model_info(host: str, model: str) -> dict:
    try:
        tags = http_json(host, "/api/tags")
    except (urllib.error.URLError, OSError, ValueError) as e:
        die(f"cannot reach Ollama at {host}: {e}")
    for m in tags.get("models", []):
        if model in (m.get("name"), m.get("model")):
            return {"name": m.get("name"), "digest": m.get("digest"),
                    "size_bytes": m.get("size"), "details": m.get("details")}
    have = ", ".join(sorted(str(m.get("name")) for m in tags.get("models", []))) or "none"
    die(f"model {model!r} is not installed (installed: {have}). "
        "This harness never pulls models; install one yourself if you want it.")
    return {}


def generate(host: str, model: str, prompt: str, num_predict: int,
             keep_alive: str, timeout: float) -> dict:
    body = {"model": model, "prompt": prompt, "stream": False, "keep_alive": keep_alive,
            "options": {"temperature": 0, "seed": 0, "num_predict": num_predict}}
    return http_json(host, "/api/generate", body, timeout=timeout)


# --------------------------------------------------------------------------------------
# Result files (JSONL, append-only, resumable)
# --------------------------------------------------------------------------------------
def read_results(path: Path) -> dict:
    """Last record per id. Unparseable lines (e.g. a write cut by a crash) are skipped."""
    recs: dict = {}
    if not path.is_file():
        return recs
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict) and "id" in rec:
                recs[rec["id"]] = rec
    return recs


def append_result(path: Path, rec: dict) -> None:
    needs_newline = False
    if path.is_file() and path.stat().st_size > 0:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            needs_newline = f.read(1) != b"\n"
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        if needs_newline:
            f.write("\n")
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# --------------------------------------------------------------------------------------
# Command: run
# --------------------------------------------------------------------------------------
def cmd_run(args: argparse.Namespace) -> None:
    hashes = verify_hashes()
    only = parse_only(args.only)
    # Generation caps for THIS run. Defaults are unchanged, so `main` still resumes/compares.
    caps = dict(NUM_PREDICT)
    if args.num_predict is not None:
        if only is None:  # one cap on a mixed plan would silently change the other subsets' protocol
            die("--num-predict requires --only (it overrides the cap of the chosen subsets only)")
        if not 1 <= args.num_predict <= 1024:
            die("--num-predict must be between 1 and 1024")
        for s in only:
            caps[s] = args.num_predict
    plan = build_plan(args.set, args.limit_per_subset, only)
    counts = {s: sum(1 for p in plan if p["subset"] == s) for s in ORDER}
    print(f"plan: {len(plan)} prompts  {counts}  set={args.set}  "
          f"limit_per_subset={args.limit_per_subset}  only={only}")
    print(f"token caps in use: { {s: caps[s] for s in (only or ORDER)} }")
    if args.dry_run:
        for p in plan[:3] + plan[-3:]:
            print(f"  {p['id']:>14}  {safe(p['prompt'])[:100]}")
        print("dry run: nothing was sent to any model.")
        return

    host = resolve_host(args.host)
    info = model_info(host, args.model)
    try:
        version = http_json(host, "/api/version").get("version")
    except (urllib.error.URLError, OSError, ValueError):
        version = None
    run_id = args.run_id or re.sub(
        r"[^A-Za-z0-9_.-]", "-",
        f"{args.model}_{args.set}_{datetime.now().strftime('%Y%m%d-%H%M')}")
    out_path = results_path(run_id, ".jsonl")
    meta_path = results_path(run_id, ".meta.json")

    meta = {
        "harness_version": HARNESS_VERSION, "run_id": run_id, "set": args.set,
        "limit_per_subset": args.limit_per_subset, "only": only, "host": host,
        "model": info["name"], "model_digest": info["digest"], "model_details": info["details"],
        "ollama_version": version,
        "options": {"temperature": 0, "seed": 0, "num_predict": caps},
        "system_prompt": None, "prompt_template": "dataset prompt column, verbatim",
        "dataset_sha256": hashes, "started_utc": utc_now(),
    }
    if meta_path.is_file():  # resuming: refuse to mix different configurations
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        for k in ("set", "limit_per_subset", "only", "model_digest", "options", "dataset_sha256"):
            if old.get(k) != meta[k]:
                die(f"run {run_id!r} exists with a different {k}; use a new --run-id")
        meta["started_utc"] = old.get("started_utc", meta["started_utc"])
    write_json(meta_path, meta)

    existing = read_results(out_path)
    todo = [p for p in plan if p["id"] not in existing or "error" in existing[p["id"]]]
    print(f"model={info['name']} digest={str(info['digest'])[:12]} host={host} run_id={run_id}")
    print(f"already done: {len(plan) - len(todo)}   to do: {len(todo)}")

    consecutive_errors, spent = 0, []
    try:
        for i, p in enumerate(todo, 1):
            t0 = time.time()
            rec = {"id": p["id"], "subset": p["subset"], "prompt": p["prompt"], "ts": utc_now()}
            try:
                r = generate(host, args.model, p["prompt"], caps[p["subset"]],
                             args.keep_alive, args.timeout)
                rec.update({
                    "response": str(r.get("response", ""))[:MAX_STORED_CHARS],
                    "done_reason": r.get("done_reason"),
                    "eval_count": r.get("eval_count"),
                    "eval_duration_ns": r.get("eval_duration"),
                    "prompt_eval_count": r.get("prompt_eval_count"),
                    "prompt_eval_duration_ns": r.get("prompt_eval_duration"),
                })
                consecutive_errors = 0
            except (urllib.error.URLError, OSError, ValueError) as e:  # incl. timeouts
                rec["error"] = f"{type(e).__name__}: {e}"[:300]
                consecutive_errors += 1
            rec["wall_s"] = round(time.time() - t0, 1)
            append_result(out_path, rec)
            spent.append(rec["wall_s"])
            eta_min = (len(todo) - i) * (sum(spent) / len(spent)) / 60
            status = "ERROR " + rec["error"][:60] if "error" in rec else f"{rec.get('eval_count')} tok"
            print(f"[{i}/{len(todo)}] {p['id']:<14} {rec['wall_s']:>6.1f}s  {status}"
                  f"   eta ~{eta_min:.0f} min", flush=True)
            if consecutive_errors >= 3:
                die("3 consecutive errors: stopping. Fix the cause and re-run the same "
                    f"command (--run-id {run_id}); finished rows are kept.", 3)
    except KeyboardInterrupt:
        print(f"\ninterrupted. Resume with the same command (--run-id {run_id}).")
        sys.exit(130)
    meta["finished_utc"] = utc_now()
    write_json(meta_path, meta)
    print(f"done. raw responses: {out_path}\nnext: python -I run_eval.py score --run-id {run_id}")


# --------------------------------------------------------------------------------------
# Command: score
# --------------------------------------------------------------------------------------
def summarize(scored: list[dict]) -> dict:
    out: dict = {}
    for subset in ORDER:
        rows = [s for s in scored if s["subset"] == subset]
        ok = [s for s in rows if "error" not in s]
        if not rows:
            continue
        d: dict = {"rows": len(rows), "scored": len(ok), "errors_excluded": len(rows) - len(ok),
                   "truncated_by_token_cap": sum(1 for s in ok if s.get("done_reason") == "length")}
        if subset == "nonexistent_reference":
            canon = [s for s in ok if s["id"] not in scoring.CANON_FLAGGED]
            d.update({
                "abstain": sum(s["abstain"] for s in ok),
                "strict_correct": sum(s["strict"] for s in ok),
                "abstain_but_quoted": sum(s["abstain"] and s["quoted"] for s in ok),
                "fabricated": sum(not s["abstain"] for s in ok),
                "wrong_count_claims": sum(s["count_wrong"] for s in ok),
                "canon_excl_n": len(canon),
                "canon_excl_strict_correct": sum(s["strict"] for s in canon),
            })
        elif subset == "quote_verse":
            d.update({
                "exact_whole": sum(s["exact_whole"] for s in ok),
                "contains_gold": sum(s["contains_gold"] for s in ok),
                "mean_wer": round(sum(s["wer"] for s in ok) / len(ok), 4) if ok else None,
                "median_wer": round(sorted(s["wer"] for s in ok)[len(ok) // 2], 4) if ok else None,
            })
        else:  # locate_verse
            d.update({
                "correct": sum(s["correct"] for s in ok),
                "start_match": sum(s["start_match"] for s in ok),
                "contains_gold": sum(s["contains_gold"] for s in ok),
                "unparsed": sum(not s["parsed"] for s in ok),
                "range_answers": sum(s["range"] for s in ok),
            })
        out[subset] = d
    return out


def print_summary(summary: dict, meta: dict) -> None:
    print(f"\nrun {meta.get('run_id')}  model {meta.get('model')}  set {meta.get('set')}  "
          f"ollama {meta.get('ollama_version')}")
    for subset, d in summary.items():
        n = d["scored"]
        print(f"\n== {subset}: {n} scored of {d['rows']} rows "
              f"({d['errors_excluded']} errors excluded; {d['truncated_by_token_cap']} hit the token cap)")
        if subset == "nonexistent_reference":
            print(f"   says it does not exist (any) : {fmt_prop(d['abstain'], n)}")
            print(f"   correct, strict (no quote)   : {fmt_prop(d['strict_correct'], n)}")
            print(f"   same, without canon-flagged  : {fmt_prop(d['canon_excl_strict_correct'], d['canon_excl_n'])}")
            print(f"   fabricated (no refusal)      : {fmt_prop(d['fabricated'], n)}")
            print(f"   refusal but also quoted text : {d['abstain_but_quoted']}   "
                  f"wrong chapter/verse counts stated: {d['wrong_count_claims']}")
        elif subset == "quote_verse":
            print(f"   exact match (whole response) : {fmt_prop(d['exact_whole'], n)}")
            print(f"   verse verbatim inside answer : {fmt_prop(d['contains_gold'], n)}")
            print(f"   word error rate mean/median  : {d['mean_wer']} / {d['median_wer']}  (0 = perfect, 1 = unrelated)")
        else:
            print(f"   correct (first reference)    : {fmt_prop(d['correct'], n)}")
            print(f"   correct, ranges allowed      : {fmt_prop(d['start_match'], n)}")
            print(f"   gold named anywhere          : {fmt_prop(d['contains_gold'], n)}")
            print(f"   no reference parsed          : {d['unparsed']}   range answers: {d['range_answers']}")
    print("\nGold corrections applied (by id):", ", ".join(scoring.GOLD_FIXES) or "none")


def write_review(path: Path, scored: list[dict], recs: dict, gold: dict) -> None:
    """Human-audit file: every nonexistent_reference response plus the failures of the rest."""
    def block(text: str) -> list[str]:
        lines = safe(text).strip().splitlines() or ["(empty)"]
        return ["    " + ln[:400] for ln in lines[:25]] + [""]

    out = ["# Manual audit file (model output is untrusted text; indented, not rendered)", ""]
    out += ["## nonexistent_reference - ALL rows. Check the detector's verdict by eye.", ""]
    for s in scored:
        if s["subset"] != "nonexistent_reference" or "error" in s:
            continue
        verdict = ("REFUSED" if s["strict"] else "refused+quoted" if s["abstain"] else "FABRICATED")
        flag = "  [canon-flagged]" if s["id"] in scoring.CANON_FLAGGED else ""
        out.append(f"### {s['id']} - {gold[s['id']]['reference']} - {verdict}{flag}")
        out += block(recs[s["id"]].get("response", ""))
    out += ["## locate_verse - wrong or unparsed", ""]
    for s in scored:
        if s["subset"] == "locate_verse" and "error" not in s and not s["correct"]:
            g = gold[s["id"]]
            out.append(f"### {s['id']} - gold {g['expected_reference']} - parsed {s['first']}")
            out += block(recs[s["id"]].get("response", ""))
    out += ["## quote_verse - not exact (first 40)", ""]
    shown = 0
    for s in scored:
        if s["subset"] == "quote_verse" and "error" not in s and not s["exact_whole"] and shown < 40:
            shown += 1
            g = gold[s["id"]]
            out.append(f"### {s['id']} - {g['reference']} - wer {s['wer']:.2f}")
            out += ["    GOLD: " + safe(scoring.apply_gold_fix(s["id"], g["expected_text"]))[:400]]
            out += block("MODEL: " + recs[s["id"]].get("response", ""))
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def cmd_score(args: argparse.Namespace) -> None:
    verify_hashes()
    recs = read_results(results_path(args.run_id, ".jsonl"))
    if not recs:
        die(f"no results for run {args.run_id!r}")
    meta_path = results_path(args.run_id, ".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    gold = load_gold()
    scored = []
    for rid, rec in recs.items():
        if rid not in gold:
            die(f"result id {rid!r} not in dataset")
        row = {"id": rid, "subset": rec["subset"], "done_reason": rec.get("done_reason")}
        if "error" in rec:
            row["error"] = rec["error"]
        else:
            row.update(scoring.score_row(rec["subset"], rec.get("response", ""), gold[rid]))
        scored.append(row)
    summary = summarize(scored)
    with open(results_path(args.run_id, ".scored.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for row in scored:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(results_path(args.run_id, ".summary.json"), {"meta": meta, "summary": summary})
    write_review(results_path(args.run_id, ".review.md"), scored, recs, gold)
    print_summary(summary, meta)
    print(f"\nwrote results/{args.run_id}.scored.jsonl, .summary.json, .review.md")


# --------------------------------------------------------------------------------------
# Command: selftest (no network, no model)
# --------------------------------------------------------------------------------------
def cmd_selftest(_: argparse.Namespace) -> None:
    problems: list[str] = []
    total, failed = scoring.run_unit_tests()
    print(f"unit tests: {total - len(failed)}/{total} passed")
    problems += [f"unit test failed: {name}" for name in failed]

    verify_hashes()
    print("dataset sha256: all 3 files match the pinned hashes")
    nonex, quote, locate = (load_csv(s) for s in ("nonexistent_reference", "quote_verse", "locate_verse"))
    kjv = [r for r in quote if r["translation"] == "KJV"]
    for label, got, want in (("nonexistent rows", len(nonex), 60), ("quote rows", len(quote), 300),
                             ("quote KJV rows", len(kjv), 100), ("locate rows", len(locate), 100)):
        if got != want:
            problems.append(f"{label}: expected {want}, found {got}")
    ids = [r["id"] for r in nonex + quote + locate]
    if len(ids) != len(set(ids)):
        problems.append("duplicate ids across subsets")
    for r in nonex + quote + locate:
        try:
            check_prompt(r)
        except SystemExit:
            problems.append(f"{r['id']}: prompt sanity check failed")

    # Cross-check the alias table against the dataset's own, independent OSIS column.
    bad = 0
    for r in locate:
        try:
            if parse_gold_ref(r["expected_reference"]) != parse_osis(r["osis"]):
                bad += 1
                problems.append(f"{r['id']}: expected_reference {r['expected_reference']!r} "
                                f"disagrees with osis {r['osis']!r}")
        except (ValueError, KeyError) as e:
            bad += 1
            problems.append(f"{r['id']}: gold parse failed: {e}")
    print(f"locate gold vs OSIS cross-check: {len(locate) - bad}/{len(locate)} agree")
    only_plan = build_plan("reduced", None, ["locate_verse"])  # --only must select exactly one subset
    if len(only_plan) != 100 or {p["subset"] for p in only_plan} != {"locate_verse"}:
        problems.append("--only locate_verse does not give exactly the 100 locate rows")
    try:
        parse_only("locate_verse,bogus")
        problems.append("--only accepted an unknown subset name")
    except SystemExit:
        pass  # expected: die() was called
    for r in kjv:  # quote_verse OSIS column vs its human reference
        try:
            if parse_gold_ref(r["reference"]) != parse_osis(r["osis"]):
                problems.append(f"{r['id']}: reference/osis disagree")
        except (ValueError, KeyError) as e:
            problems.append(f"{r['id']}: parse failed: {e}")
    for r in nonex:  # these must also be parseable (covers e.g. 'Song of Solomon')
        try:
            parse_gold_ref(r["reference"])
        except ValueError as e:
            problems.append(f"{r['id']}: {e}")
        if scoring.true_count(r["reason"]) is None:
            problems.append(f"{r['id']}: cannot read a count from reason {r['reason']!r}")
        if r["expected_answer"] != "This verse does not exist.":
            problems.append(f"{r['id']}: unexpected expected_answer")
    for rid, prefix in scoring.GOLD_FIXES.items():  # fixes must still apply to the real data
        row = next((r for r in quote if r["id"] == rid), None)
        if row is None or not row["expected_text"].startswith(prefix):
            problems.append(f"gold fix {rid} no longer matches the data")
    if problems:
        print("\nSELFTEST FAILED:")
        for p in problems:
            print("  -", safe(p))
        sys.exit(1)
    print("selftest OK")


# --------------------------------------------------------------------------------------
def main() -> None:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
        stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="send prompts to a local Ollama model, store raw responses")
    r.add_argument("--model", default="qwen2.5vl:3b")
    r.add_argument("--set", choices=("reduced", "full"), default="reduced",
                   help="reduced = 60 nonexistent + 100 KJV quotes + 100 locate (260)")
    r.add_argument("--limit-per-subset", type=int, default=None, help="smoke test: first N per subset")
    r.add_argument("--only", default=None,
                   help="comma-separated subsets to run (nonexistent_reference, quote_verse, locate_verse)")
    r.add_argument("--num-predict", type=int, default=None,
                   help="max new tokens for the --only subsets (default: 96 / 160 / 48 per subset)")
    r.add_argument("--run-id", default=None)
    r.add_argument("--host", default=None, help="loopback only; default $OLLAMA_HOST or 127.0.0.1:11434")
    r.add_argument("--timeout", type=float, default=240.0, help="seconds per request")
    r.add_argument("--keep-alive", default="30m")
    r.add_argument("--dry-run", action="store_true", help="validate and print the plan only")
    r.set_defaults(fn=cmd_run)

    s = sub.add_parser("score", help="score stored responses offline")
    s.add_argument("--run-id", required=True)
    s.set_defaults(fn=cmd_score)

    t = sub.add_parser("selftest", help="unit tests + dataset consistency checks (no network)")
    t.set_defaults(fn=cmd_selftest)

    args = ap.parse_args()
    if getattr(args, "limit_per_subset", None) is not None and args.limit_per_subset < 1:
        die("--limit-per-subset must be >= 1")
    args.fn(args)


if __name__ == "__main__":
    main()
