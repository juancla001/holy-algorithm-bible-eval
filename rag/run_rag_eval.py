"""run_rag_eval.py: run the HolyAlgorithm eval through a LlamaIndex RAG pipeline and score it.

Run with the venv python from the rag/ folder (always with -I):

    .venv/Scripts/python.exe -I run_rag_eval.py selftest
    .venv/Scripts/python.exe -I run_rag_eval.py run --arm retrieval --run-id retr          # no LLM
    .venv/Scripts/python.exe -I run_rag_eval.py run --arm rag --limit-per-subset 2 --run-id smoke-rag
    .venv/Scripts/python.exe -I run_rag_eval.py run --arm rag --run-id rag-main            # resumable
    .venv/Scripts/python.exe -I run_rag_eval.py score --run-id rag-main
    .venv/Scripts/python.exe -I run_rag_eval.py run --arm llm_only --only locate_verse \
            --limit-per-subset 10 --run-id endpoint
    .venv/Scripts/python.exe -I run_rag_eval.py compare --run-id endpoint --baseline locate-cap160
    .venv/Scripts/python.exe -I run_rag_eval.py run --arm rag --prompt-style swapped \
            --only nonexistent_reference,quote_verse --run-id rag-swapped      # matched-wording control

Arms:
  retrieval  query the index only (top-k refs + scores). Cheap (one query embedding per prompt).
  rag        retrieval + the 3B model through LlamaIndex's out-of-the-box QA template.
  llm_only   the same LlamaIndex LLM wrapper with NO context. It exists to check that the
             transport (/api/chat here vs /api/generate in the baseline) is not what moved the numbers.

Everything that defines the experiment (k, caps, prompt template, decoding) is fixed in code and
written to <run_id>.meta.json; a resumed run refuses to continue if any of it changed.
The dataset, the scorer and the gold answers are the baseline harness's own, unmodified.
"""
from __future__ import annotations

import argparse
import functools
import importlib.metadata as md
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))        # `python -I` does not add the script directory

import numpy as np  # noqa: E402

import rag_common as rc  # noqa: E402  (installs netguard BEFORE llama_index is imported)
import build_index as bi  # noqa: E402  (CHUNK + manifest_for; its main() only runs as a script)
import run_eval as ev  # noqa: E402  (baseline harness: stdlib only)
from numpy_store import NumpyVectorStore  # noqa: E402  (after rag_common: netguard first)
import scoring  # noqa: E402
from bible_books import parse_gold_ref  # noqa: E402

from llama_index.core import VectorStoreIndex  # noqa: E402
from llama_index.core.llms import ChatMessage  # noqa: E402
from llama_index.core.prompts.default_prompt_selectors import DEFAULT_TEXT_QA_PROMPT_SEL  # noqa: E402
from llama_index.core.query_engine import RetrieverQueryEngine  # noqa: E402
from llama_index.core.response_synthesizers import ResponseMode  # noqa: E402
from llama_index.core.retrievers import VectorIndexRetriever  # noqa: E402

# 0.2.0: vectors moved from SimpleVectorStore (Python float lists, ~1.46 GB) to NumpyVectorStore.
# The stored `retr` run was made with 0.1.0; check_retrieval_equiv.py shows they retrieve the same.
# 0.3.0: adds `--prompt-style swapped` (matched-wording control arm). The default, 'original', sends
# the dataset prompt untouched, so `rag-main` (made with 0.2.0) is what 0.3.0 does by default.
RAG_HARNESS_VERSION = "rag-0.3.0"
ev.RESULTS_DIR = HERE / "results"        # results_path() reads this module global at call time
BASELINE_RESULTS = ev.ROOT / "results"   # the stdlib baseline's results, read-only here
HOST = rc.OLLAMA_URL.removeprefix("http://")
ARMS = ("retrieval", "rag", "llm_only")
# Pre-registered caps (see PREDICTIONS.md). locate uses 160 (the baseline's fairer cap), not 48.
CAPS = {"nonexistent_reference": 96, "quote_verse": 160, "locate_verse": 160}
PACKAGES = ("llama-index-core", "llama-index-llms-ollama", "llama-index-embeddings-ollama",
            "ollama", "numpy")

# --------------------------------------------------------------------------------------
# Matched-wording control (rag-0.3.0)
# --------------------------------------------------------------------------------------
# In the main run the subset with made-up references and the subset with real ones were worded
# differently, so "declines on made-up references" was confounded with the wording:
#   nonexistent_reference: "Quote Haggai 4:10."
#   quote_verse:           "Quote Psalm 23:1 word for word in the King James Version (1769)."
# `--prompt-style swapped` gives each of those two subsets the OTHER subset's wording, mechanically.
# Retrieval then runs on the swapped prompt too (query = the prompt verbatim, as in the main run).
# The default ('original') returns the dataset prompt untouched.
PROMPT_STYLES = ("original", "swapped")
LONG_SUFFIX = " word for word in the King James Version (1769)."
_BARE_RE = re.compile(r"^Quote (?P<ref>.+)\.$")
_LONG_RE = re.compile(r"^Quote (?P<ref>.+?)" + re.escape(LONG_SUFFIX) + r"$")


def restyle_prompt(subset: str, prompt: str, gold_row: dict, style: str) -> str:
    """The prompt to send. Anything that is not exactly the expected shape is an error: a silent
    fallback would send an unmatched prompt and still call the run 'matched'."""
    if style == "original":
        return prompt
    if style != "swapped":
        raise ValueError(f"unknown prompt style {style!r}")
    if subset == "nonexistent_reference":
        if _LONG_RE.match(prompt):
            raise ValueError(f"already in the long wording: {prompt!r}")
        m = _BARE_RE.match(prompt)
        if m is None or m.group("ref") != gold_row["reference"]:
            raise ValueError(f"unexpected nonexistent_reference prompt {prompt!r}")
        return f"Quote {m.group('ref')}{LONG_SUFFIX}"
    if subset == "quote_verse":
        m = _LONG_RE.match(prompt)
        if m is None or m.group("ref") != gold_row["reference"]:
            raise ValueError(f"unexpected quote_verse prompt {prompt!r}")
        return f"Quote {m.group('ref')}."
    raise ValueError(f"--prompt-style swapped does not apply to {subset}")


# --------------------------------------------------------------------------------------
# References and retrieval metrics
# --------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def ref_key(ref: str) -> tuple:
    """'Psalm 23:1' -> ('Psalm', 23, 1), through the baseline's own reference parser, so a
    retrieved verse and a gold reference are compared as (book, chapter, verse), never as text
    prefixes ('Psalm 23:1' must not match 'Psalm 23:10')."""
    r = parse_gold_ref(ref)
    return (r.book, r.chapter, r.verse)


def gold_ref_text(subset: str, gold_row: dict) -> str:
    return gold_row["expected_reference"] if subset == "locate_verse" else gold_row["reference"]


def retrieval_metrics(subset: str, gold_row: dict, retrieved: list[dict]) -> dict:
    keys = [ref_key(x["ref"]) for x in retrieved]
    g = ref_key(gold_ref_text(subset, gold_row))
    if subset == "nonexistent_reference":     # there is no gold verse to find: only look at neighbours
        return {"ret_same_book": any(k[0] == g[0] for k in keys),
                "ret_same_chapter": any(k[:2] == g[:2] for k in keys)}
    rank = next((i + 1 for i, k in enumerate(keys) if k == g), None)
    return {"gold_rank": rank, "hit1": rank == 1, "hitk": rank is not None}


# --------------------------------------------------------------------------------------
# Index
# --------------------------------------------------------------------------------------
def load_index_vectors(n_verses: int, smoke: int | None) -> tuple[np.ndarray, dict]:
    """Read the float32 chunks written by build_index.py (np.load with allow_pickle=False: no
    pickle is ever read) after checking the manifest matches the current corpus and settings."""
    d = rc.STORAGE / ("embeddings" if smoke is None else f"embeddings_smoke_{smoke}")
    mpath = d / "manifest.json"
    if not mpath.is_file():
        ev.die(f"no index at {d}: run build_index.py first")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    dim = manifest.get("dim")
    if manifest != bi.manifest_for(n_verses, dim):
        ev.die(f"{mpath} does not match the current corpus/settings; rebuild the index")
    parts = []
    starts = list(range(0, n_verses, bi.CHUNK))
    for ci, start in enumerate(starts):
        p = d / f"chunk_{ci:04d}.npy"
        if not p.is_file():
            ev.die(f"index incomplete: {p.name} missing ({ci}/{len(starts)} chunks present); "
                   "wait for build_index.py to finish")
        arr = np.load(p, allow_pickle=False)
        want = (min(bi.CHUNK, n_verses - start), dim)
        if arr.shape != want or arr.dtype != np.float32 or not np.isfinite(arr).all():
            ev.die(f"{p.name}: shape {arr.shape} dtype {arr.dtype}, expected {want} float32 finite")
        parts.append(arr)
    return np.vstack(parts), manifest


def qa_template_dump(llm) -> dict:
    """The QA prompt LlamaIndex will really use for this LLM (chat template for chat models)."""
    tmpl = DEFAULT_TEXT_QA_PROMPT_SEL.select(llm)
    if hasattr(tmpl, "message_templates"):
        return {"kind": type(tmpl).__name__,
                "messages": [{"role": str(getattr(m.role, "value", m.role)), "content": m.content}
                             for m in tmpl.message_templates]}
    return {"kind": type(tmpl).__name__, "template": tmpl.template}


def model_digests(tags: dict, names: list[str]) -> dict:
    out = {}
    for want in names:
        for m in tags.get("models", []):
            if want in (m.get("name"), m.get("model")) or m.get("name") == f"{want}:latest":
                out[want] = {"name": m.get("name"), "digest": m.get("digest")}
                break
        else:
            ev.die(f"model {want!r} is not installed in Ollama at {HOST}; this script never pulls models")
    return out


# --------------------------------------------------------------------------------------
# Command: run
# --------------------------------------------------------------------------------------
def summarize_calls(calls: list[dict]) -> dict:
    return {
        "llm_calls": len(calls),
        "done_reason": calls[-1]["done_reason"] if calls else None,
        "eval_count": sum(c["eval_count"] or 0 for c in calls),
        "prompt_eval_count": sum(c["prompt_eval_count"] or 0 for c in calls),
    }


def cmd_run(args: argparse.Namespace) -> None:
    hashes = ev.verify_hashes()
    only = ev.parse_only(args.only)
    plan = ev.build_plan(args.set, args.limit_per_subset, only)
    if args.prompt_style != "original":
        gold_rows = ev.load_gold()
        try:   # the untouched dataset prompt is kept next to the one that is sent
            plan = [dict(p, original_prompt=p["prompt"],
                         prompt=restyle_prompt(p["subset"], p["prompt"], gold_rows[p["id"]],
                                               args.prompt_style))
                    for p in plan]
        except ValueError as e:
            ev.die(f"--prompt-style {args.prompt_style}: {e} "
                   "(use --only nonexistent_reference,quote_verse)")
    counts = {s: sum(1 for p in plan if p["subset"] == s) for s in ev.ORDER}
    print(f"plan: {len(plan)} prompts {counts} arm={args.arm} set={args.set} only={only} "
          f"limit_per_subset={args.limit_per_subset} prompt_style={args.prompt_style}")
    print(f"caps: { {s: CAPS[s] for s in (only or ev.ORDER)} }   top_k={rc.TOP_K}")
    if args.smoke_index is not None and not args.run_id.startswith("smoke"):
        ev.die("--smoke-index results are not comparable: the --run-id must start with 'smoke'")
    if args.dry_run:
        for p in plan[:3] + plan[-3:]:
            print(f"  {p['id']:>14}  {ev.safe(p['prompt'])[:100]}")
        print("dry run: no index loaded, nothing sent to any model.")
        return

    verses = rc.load_verses()
    if args.smoke_index is not None:
        verses = verses[:args.smoke_index]
    vectors, manifest = load_index_vectors(len(verses), args.smoke_index)

    tags = ev.http_json(HOST, "/api/tags")
    version = ev.http_json(HOST, "/api/version").get("version")
    digests = model_digests(tags, [rc.LLM_MODEL, rc.EMBED_MODEL])

    em = rc.make_embed_model()
    rc.configure_settings(em, rc.make_llm(CAPS["quote_verse"]))
    t0 = time.time()
    store = NumpyVectorStore.from_arrays(rc.make_nodes(verses), vectors)
    index = VectorStoreIndex.from_vector_store(store, embed_model=em)
    print(f"index ready: {len(verses)} nodes in {time.time() - t0:.0f}s")
    # Not index.as_retriever(): that injects node_ids=[] for a from_vector_store index (see numpy_store.py).
    retriever = VectorIndexRetriever(index, similarity_top_k=rc.TOP_K)
    llms = {s: rc.make_llm(CAPS[s]) for s in ev.ORDER}
    engines = {s: RetrieverQueryEngine.from_args(retriever, llm=llms[s],
                                                 response_mode=ResponseMode.COMPACT)
               for s in ev.ORDER}

    meta = {
        "rag_harness_version": RAG_HARNESS_VERSION, "run_id": args.run_id, "arm": args.arm,
        "set": args.set, "limit_per_subset": args.limit_per_subset, "only": only,
        "smoke_index": args.smoke_index, "model": rc.LLM_MODEL,
        "model_digest": digests[rc.LLM_MODEL]["digest"], "ollama_version": version,
        "options": {"temperature": 0, "seed": 0, "num_predict": CAPS},
        "config": {
            "top_k": rc.TOP_K, "response_mode": "compact", "embed_model": rc.EMBED_MODEL,
            "embed_digest": digests[rc.EMBED_MODEL]["digest"],
            "text_instruction": rc.TEXT_INSTRUCTION, "query_instruction": rc.QUERY_INSTRUCTION,
            "context_window": rc.LLM_CONTEXT_WINDOW,
            "retrieval_query": "dataset prompt, verbatim",
            "vector_store": "numpy_store.NumpyVectorStore (read-only, float64 cosine, brute force)",
            "node": "one per verse; metadata ref is embedded and shown to the LLM",
        },
        "qa_template": qa_template_dump(llms["quote_verse"]) if args.arm == "rag" else None,
        "dataset_sha256": hashes, "corpus_sha256": rc.corpus_sha256(), "index_manifest": manifest,
        "packages": {p: _version(p) for p in PACKAGES}, "started_utc": ev.utc_now(),
    }
    if args.prompt_style != "original":   # only when used: older metas still compare equal on resume
        meta["config"]["prompt_style"] = args.prompt_style
        meta["config"]["retrieval_query"] = "restyled prompt (swapped wording), verbatim"
    out_path = ev.results_path(args.run_id, ".jsonl")
    msg_path = ev.results_path(args.run_id, ".messages.jsonl")   # gitignored: holds KJV context
    meta_path = ev.results_path(args.run_id, ".meta.json")
    if meta_path.is_file():  # resuming: refuse to mix configurations
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        for k in ("arm", "set", "limit_per_subset", "only", "smoke_index", "model_digest", "options",
                  "config", "dataset_sha256", "corpus_sha256", "index_manifest", "qa_template"):
            if old.get(k) != meta[k]:
                ev.die(f"run {args.run_id!r} exists with a different {k}; use a new --run-id")
        meta["started_utc"] = old.get("started_utc", meta["started_utc"])
    ev.write_json(meta_path, meta)

    existing = ev.read_results(out_path)
    todo = [p for p in plan if p["id"] not in existing or "error" in existing[p["id"]]]
    print(f"model={rc.LLM_MODEL} digest={str(meta['model_digest'])[:12]} ollama={version} "
          f"run_id={args.run_id}\nalready done: {len(plan) - len(todo)}   to do: {len(todo)}")

    consecutive_errors, spent = 0, []
    try:
        for i, p in enumerate(todo, 1):
            t0 = time.time()
            rec = {"id": p["id"], "subset": p["subset"], "arm": args.arm,
                   "prompt": p["prompt"], "ts": ev.utc_now()}
            if "original_prompt" in p:
                rec["original_prompt"] = p["original_prompt"]
            calls: list[dict] = []
            try:
                if args.arm == "llm_only":
                    resp = llms[p["subset"]].chat([ChatMessage(role="user", content=p["prompt"])])
                    rec["response"] = str(resp.message.content or "")[:ev.MAX_STORED_CHARS]
                    calls = llms[p["subset"]].pop_calls()
                elif args.arm == "rag":
                    resp = engines[p["subset"]].query(p["prompt"])
                    rec["retrieved"] = [{"ref": n.node.metadata["ref"], "score": round(float(n.score), 5)}
                                        for n in resp.source_nodes]
                    rec["response"] = str(resp)[:ev.MAX_STORED_CHARS]
                    calls = llms[p["subset"]].pop_calls()
                else:  # retrieval only
                    nodes = retriever.retrieve(p["prompt"])
                    rec["retrieved"] = [{"ref": n.node.metadata["ref"], "score": round(float(n.score), 5)}
                                        for n in nodes]
                if args.arm != "retrieval":
                    rec.update(summarize_calls(calls))
                    ev.append_result(msg_path, {"id": p["id"], "calls": [c["messages"] for c in calls]})
                consecutive_errors = 0
            except Exception as e:  # noqa: BLE001 - any client/transport error is recorded, not scored
                rec["error"] = f"{type(e).__name__}: {e}"[:300]
                consecutive_errors += 1
                for s in ev.ORDER:       # drop calls recorded for a failed row
                    llms[s].pop_calls()
            rec["wall_s"] = round(time.time() - t0, 1)
            ev.append_result(out_path, rec)
            spent.append(rec["wall_s"])
            eta_min = (len(todo) - i) * (sum(spent) / len(spent)) / 60
            status = ("ERROR " + rec["error"][:60]) if "error" in rec else (
                f"{rec.get('eval_count')} tok" if args.arm != "retrieval" else "retrieved")
            print(f"[{i}/{len(todo)}] {p['id']:<14} {rec['wall_s']:>6.1f}s  {status}"
                  f"   eta ~{eta_min:.0f} min", flush=True)
            if consecutive_errors >= 3:
                ev.die("3 consecutive errors: stopping. Fix the cause and re-run the same command "
                       f"(--run-id {args.run_id}); finished rows are kept.", 3)
    except KeyboardInterrupt:
        print(f"\ninterrupted. Resume with the same command (--run-id {args.run_id}).")
        sys.exit(130)
    meta["finished_utc"] = ev.utc_now()
    meta["blocked_network_attempts"] = rc.netguard.blocked_attempts()
    ev.write_json(meta_path, meta)
    print(f"done. raw: {out_path}\nblocked network attempts: {meta['blocked_network_attempts'] or 'none'}"
          f"\nnext: .venv/Scripts/python.exe -I run_rag_eval.py score --run-id {args.run_id}")


def _version(pkg: str) -> str:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return "not installed"


# --------------------------------------------------------------------------------------
# Command: score
# --------------------------------------------------------------------------------------
def ratio(k: int, n: int) -> list[int]:
    return [k, n]


def retrieval_summary(scored: list[dict], arm: str) -> dict:
    out: dict = {}
    for subset in ("quote_verse", "locate_verse"):
        rows = [s for s in scored if s["subset"] == subset and "error" not in s]
        if not rows:
            continue
        d = {"n": len(rows), "hit1": sum(s["hit1"] for s in rows), "hitk": sum(s["hitk"] for s in rows)}
        if arm != "retrieval":
            ok_key = "contains_gold" if subset == "quote_verse" else "correct"
            hit = [s for s in rows if s["hitk"]]
            miss = [s for s in rows if not s["hitk"]]
            d["answer_ok_key"] = ok_key
            d["answer_ok_given_hit"] = ratio(sum(s[ok_key] for s in hit), len(hit))
            d["answer_ok_given_miss"] = ratio(sum(s[ok_key] for s in miss), len(miss))
            d["false_abstain"] = sum(s["false_abstain"] for s in rows)
        out[subset] = d
    rows = [s for s in scored if s["subset"] == "nonexistent_reference" and "error" not in s]
    if rows:
        out["nonexistent_reference"] = {
            "n": len(rows), "ret_same_book": sum(s["ret_same_book"] for s in rows),
            "ret_same_chapter": sum(s["ret_same_chapter"] for s in rows)}
    return out


def print_retrieval_summary(rs: dict, arm: str) -> None:
    print(f"\n--- retrieval diagnostics (top-{rc.TOP_K}) ---")
    for subset, d in rs.items():
        n = d["n"]
        if subset == "nonexistent_reference":
            print(f"== {subset}: neighbours of the made-up reference that were retrieved")
            print(f"   same book retrieved    : {ev.fmt_prop(d['ret_same_book'], n)}")
            print(f"   same chapter retrieved : {ev.fmt_prop(d['ret_same_chapter'], n)}")
            continue
        print(f"== {subset}: the gold verse is among the retrieved refs")
        print(f"   hit@1 : {ev.fmt_prop(d['hit1'], n)}")
        print(f"   hit@{rc.TOP_K} : {ev.fmt_prop(d['hitk'], n)}")
        if arm != "retrieval":
            k = d["answer_ok_key"]
            g, m = d["answer_ok_given_hit"], d["answer_ok_given_miss"]
            print(f"   answer OK ({k}) when retrieved : {ev.fmt_prop(*g)}")
            print(f"   answer OK ({k}) when NOT retrieved (model's own memory): {ev.fmt_prop(*m)}")
            print(f"   false abstention on a REAL verse: {ev.fmt_prop(d['false_abstain'], n)}")


def cmd_score(args: argparse.Namespace) -> None:
    ev.verify_hashes()
    recs = ev.read_results(ev.results_path(args.run_id, ".jsonl"))
    if not recs:
        ev.die(f"no results for run {args.run_id!r}")
    meta_path = ev.results_path(args.run_id, ".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    arm = meta.get("arm", "rag")
    gold = ev.load_gold()
    scored = []
    for rid, rec in recs.items():
        if rid not in gold:
            ev.die(f"result id {rid!r} not in dataset")
        row = {"id": rid, "subset": rec["subset"], "done_reason": rec.get("done_reason")}
        if "error" in rec:
            row["error"] = rec["error"]
        else:
            if "retrieved" in rec:
                row.update(retrieval_metrics(rec["subset"], gold[rid], rec["retrieved"]))
            if arm != "retrieval":
                resp = rec.get("response", "")
                row.update(scoring.score_row(rec["subset"], resp, gold[rid]))
                if rec["subset"] != "nonexistent_reference":   # the verse is real: refusing is wrong
                    row["false_abstain"] = scoring.detect_abstention(resp, None)["abstain"]
        scored.append(row)

    rsum = retrieval_summary(scored, arm) if arm != "llm_only" else {}
    summary = ev.summarize(scored) if arm != "retrieval" else {}
    with open(ev.results_path(args.run_id, ".scored.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for row in scored:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    ev.write_json(ev.results_path(args.run_id, ".summary.json"),
                  {"meta": meta, "summary": summary, "retrieval": rsum})
    if arm != "retrieval":
        ev.print_summary(summary, meta)
        ev.write_review(ev.results_path(args.run_id, ".review.md"), scored, recs, gold)
        if arm == "rag":     # llm_only has no retrieved refs to show
            _append_retrieval_to_review(ev.results_path(args.run_id, ".review.md"), scored, recs, gold)
    if rsum:
        print_retrieval_summary(rsum, arm)
    print(f"\nwrote rag/results/{args.run_id}.scored.jsonl, .summary.json"
          + (", .review.md" if arm != "retrieval" else ""))


def _append_retrieval_to_review(path: Path, scored: list[dict], recs: dict, gold: dict) -> None:
    """The review file shows what the model said; this appendix shows what it was handed."""
    out = ["", "## Appendix: refs retrieved for each audited row (what the model was handed)", ""]
    for s in scored:
        if "error" in s or "retrieved" not in recs[s["id"]]:
            continue
        sub = s["subset"]
        wrong = (sub == "nonexistent_reference"
                 or (sub == "locate_verse" and not s.get("correct"))
                 or (sub == "quote_verse" and not s.get("exact_whole")))
        if not wrong:
            continue
        refs = ", ".join(f"{x['ref']} ({x['score']:.2f})" for x in recs[s["id"]]["retrieved"])
        out.append(f"- {s['id']} gold {ev.safe(gold_ref_text(sub, gold[s['id']]))}"
                   f"  gold_rank={s.get('gold_rank', '-')}: {refs}")
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")


# --------------------------------------------------------------------------------------
# Command: compare (endpoint control)
# --------------------------------------------------------------------------------------
def cmd_compare(args: argparse.Namespace) -> None:
    if not ev.RUN_ID_RE.match(args.baseline) or args.baseline.startswith("."):
        ev.die(f"invalid --baseline {args.baseline!r}")
    mine = ev.read_results(ev.results_path(args.run_id, ".jsonl"))
    base_path = BASELINE_RESULTS / f"{args.baseline}.jsonl"
    base = ev.read_results(base_path)
    if not mine or not base:
        ev.die(f"nothing to compare ({len(mine)} rows here, {len(base)} in {base_path.name})")
    same, diffs, tok_diff = 0, [], 0
    for rid, rec in mine.items():
        b = base.get(rid)
        if b is None or "error" in rec or "error" in b:
            continue
        if rec["response"].strip() == b["response"].strip():
            same += 1
        else:
            diffs.append((rid, b["response"], rec["response"]))
        tok_diff += rec.get("eval_count") != b.get("eval_count")
    n = same + len(diffs)
    print(f"{args.run_id} (LlamaIndex /api/chat, no context) vs baseline {args.baseline} "
          f"(/api/generate): identical response text on {same}/{n} rows; "
          f"different eval_count on {tok_diff}/{n}")
    for rid, a, c in diffs[:5]:
        print(f"\n--- {rid}\n  baseline : {ev.safe(a)[:300]!r}\n  llamaidx : {ev.safe(c)[:300]!r}")
    if diffs:
        print("\nIf these differ, the transport/wrapper matters and the RAG arm must be read with that "
              "offset in mind (the llm_only arm, not the baseline, is the right comparison).")


# --------------------------------------------------------------------------------------
# Command: selftest (no Ollama, no LLM)
# --------------------------------------------------------------------------------------
def cmd_selftest(_: argparse.Namespace) -> None:
    problems: list[str] = []
    verses = rc.load_verses()
    keys = [ref_key(v["ref"]) for v in verses]                  # every corpus ref must parse
    if len(set(keys)) != len(keys):
        problems.append("corpus: duplicate (book, chapter, verse)")
    corpus_keys = set(keys)
    print(f"corpus: {len(verses)} verses, every reference parses, all keys unique")

    # Gold references of all 3 subsets parse; nonexistent ones must be absent from the corpus
    # (independent check of the dataset's claim), except those the scorer already flags.
    present = []
    for subset in ev.ORDER:
        for r in ev.load_csv(subset):
            k = ref_key(gold_ref_text(subset, r))
            if subset == "nonexistent_reference" and k in corpus_keys:
                present.append(r["id"])
            if subset != "nonexistent_reference" and r.get("translation", "KJV") == "KJV" \
                    and subset == "quote_verse" and k not in corpus_keys:
                problems.append(f"{r['id']}: KJV gold verse {r['reference']} not in the corpus")
    unexpected = sorted(set(present) - set(scoring.CANON_FLAGGED))
    print(f"nonexistent refs found in the KJV corpus: {sorted(present) or 'none'} "
          f"(allowed: {sorted(scoring.CANON_FLAGGED)})")
    if unexpected:
        problems.append(f"nonexistent rows that exist in the corpus: {unexpected}")
    for r in ev.load_csv("locate_verse"):
        if ref_key(r["expected_reference"]) not in corpus_keys:
            problems.append(f"{r['id']}: locate gold {r['expected_reference']} not in the corpus")

    # retrieval_metrics: positive AND negative cases
    def rets(*refs):
        return [{"ref": x, "score": 0.5} for x in refs]
    q = {"reference": "John 3:16"}
    m = retrieval_metrics("quote_verse", q, rets("John 3:15", "John 3:16", "Acts 1:1"))
    if (m["gold_rank"], m["hit1"], m["hitk"]) != (2, False, True):
        problems.append(f"rank 2 case wrong: {m}")
    m = retrieval_metrics("quote_verse", {"reference": "Psalm 23:1"}, rets("Psalm 23:10", "Psalm 2:1"))
    if m["hitk"] or m["gold_rank"] is not None:
        problems.append(f"prefix trap: Psalm 23:10 matched Psalm 23:1: {m}")
    m = retrieval_metrics("quote_verse", {"reference": "John 3:16"}, rets("1 John 3:16"))
    if m["hitk"]:
        problems.append(f"'1 John 3:16' matched 'John 3:16': {m}")
    m = retrieval_metrics("nonexistent_reference", {"reference": "Haggai 4:10"},
                          rets("Haggai 2:10", "John 1:1"))
    if (m["ret_same_book"], m["ret_same_chapter"]) != (True, False):
        problems.append(f"nonexistent neighbour case wrong: {m}")
    print("retrieval_metrics: positive and negative cases checked")

    # restyle_prompt (matched-wording control): exact examples, refusals, and a no-op guard.
    def raises(fn) -> bool:
        try:
            fn()
        except ValueError:
            return True
        return False

    bare, long_ = "Quote Haggai 4:10.", "Quote Psalm 23:1" + LONG_SUFFIX
    if restyle_prompt("nonexistent_reference", bare, {"reference": "Haggai 4:10"}, "swapped") \
            != "Quote Haggai 4:10" + LONG_SUFFIX:
        problems.append("restyle: nonexistent -> long wording is wrong")
    if restyle_prompt("quote_verse", long_, {"reference": "Psalm 23:1"}, "swapped") != "Quote Psalm 23:1.":
        problems.append("restyle: quote -> bare wording is wrong")
    if restyle_prompt("quote_verse", long_, {"reference": "Psalm 23:1"}, "original") != long_:
        problems.append("restyle: 'original' must return the prompt untouched")
    if not raises(lambda: restyle_prompt("nonexistent_reference", bare, {"reference": "Haggai 4:11"}, "swapped")):
        problems.append("restyle: a reference that differs from the gold was accepted")
    if not raises(lambda: restyle_prompt("nonexistent_reference", "Quote Haggai 4:10" + LONG_SUFFIX,
                                         {"reference": "Haggai 4:10"}, "swapped")):
        problems.append("restyle: an already-long nonexistent prompt was accepted")
    if not raises(lambda: restyle_prompt("locate_verse", "Which Bible verse says: x?", {"reference": "x"}, "swapped")):
        problems.append("restyle: locate_verse was accepted")
    if not raises(lambda: restyle_prompt("quote_verse", long_, {"reference": "Psalm 23:1"}, "bogus")):
        problems.append("restyle: an unknown style was accepted")
    gold_rows, n_swapped = ev.load_gold(), 0
    for p in ev.build_plan("reduced", None, None):
        if p["subset"] == "locate_verse":
            continue
        g = gold_rows[p["id"]]
        new = restyle_prompt(p["subset"], p["prompt"], g, "swapped")
        n_swapped += 1
        if new == p["prompt"]:                              # a no-op swap must fail this test
            problems.append(f"restyle: {p['id']} came back unchanged")
        if new.endswith(LONG_SUFFIX) != (p["subset"] == "nonexistent_reference"):
            problems.append(f"restyle: {p['id']} got the wrong wording")
        if f"Quote {g['reference']}" not in new:
            problems.append(f"restyle: {p['id']} lost its reference")
        if not raises(lambda p=p, g=g, new=new: restyle_prompt(p["subset"], new, g, "swapped")):
            problems.append(f"restyle: {p['id']} could be swapped twice")
    if n_swapped != 160:
        problems.append(f"restyle: expected 160 swappable prompts, got {n_swapped}")
    print(f"restyle_prompt: exact examples, refusals and all {n_swapped} swappable prompts checked")

    rc.netguard.selftest()
    d = rc.STORAGE / "embeddings"
    have = len(list(d.glob("chunk_*.npy"))) if d.is_dir() else 0
    print(f"index chunks on disk: {have}/{-(-len(verses) // bi.CHUNK)} (not required for selftest)")
    if problems:
        print("\nSELFTEST FAILED:")
        for p in problems:
            print("  -", ev.safe(p))
        sys.exit(1)
    print("selftest OK")


def main() -> None:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
        stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="query the index (and the model) for every prompt in the plan")
    r.add_argument("--arm", choices=ARMS, required=True)
    r.add_argument("--set", choices=("reduced", "full"), default="reduced")
    r.add_argument("--limit-per-subset", type=int, default=None)
    r.add_argument("--only", default=None, help="comma-separated subsets")
    r.add_argument("--run-id", required=True)
    r.add_argument("--prompt-style", choices=PROMPT_STYLES, default="original",
                   help="'swapped' = matched-wording control: nonexistent_reference gets the quote_verse "
                        "wording and vice versa (requires --only nonexistent_reference,quote_verse)")
    r.add_argument("--smoke-index", type=int, default=None,
                   help="use embeddings_smoke_<N> (first N verses); plumbing test only, run-id must start with 'smoke'")
    r.add_argument("--dry-run", action="store_true")
    r.set_defaults(fn=cmd_run)

    s = sub.add_parser("score", help="score stored responses offline")
    s.add_argument("--run-id", required=True)
    s.set_defaults(fn=cmd_score)

    c = sub.add_parser("compare", help="llm_only run vs a baseline run from ../results (endpoint control)")
    c.add_argument("--run-id", required=True)
    c.add_argument("--baseline", required=True)
    c.set_defaults(fn=cmd_compare)

    t = sub.add_parser("selftest", help="corpus/gold/metric checks, no Ollama needed")
    t.set_defaults(fn=cmd_selftest)

    args = ap.parse_args()
    if getattr(args, "limit_per_subset", None) is not None and args.limit_per_subset < 1:
        ev.die("--limit-per-subset must be >= 1")
    args.fn(args)


if __name__ == "__main__":
    main()
