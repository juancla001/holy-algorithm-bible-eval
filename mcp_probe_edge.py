#!/usr/bin/env python3
"""mcp_probe_edge.py - a second, smaller probe of Holy Algorithm's PUBLIC `get_verse` tool.

mcp_probe.py asked one question (nonexistent references). This one asks a different set:
how does the tool behave on edge cases? Canon-flagged rows, abbreviations, case, ranges,
whole chapters, a common misspelling, and an off-by-one at the end of a chapter.

Everything it sends (13 HTTP requests, sequential, one every mcp_probe.DELAY seconds, no retries):
  3  handshake      initialize, notifications/initialized, tools/list
  1  control call   get_verse("John 3:16")   - proves the tool and the argument format work
  9  edge calls     the CASES below. Each has a PREDICTION written here BEFORE any result was
                    seen; the prediction is stored next to the answer in the output file.
                    "unknown" means I have no prediction: those cases are exploratory.

It only RECORDS. It does not decide pass/fail; I compare prediction and answer by hand
afterwards, and the README will say which predictions were wrong.

Network code is NOT duplicated: it is imported from mcp_probe.py (already reviewed), so the same
limits apply: constant https endpoint, no redirects, environment proxies ignored, size cap,
JSON-only parsing, control characters stripped, stop at the first 429/5xx or after 3 failures in
a row, never retry, output file opened with mode "x" (never overwrites a previous run).
Only the User-Agent text changes (it states this probe's request count).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))        # python -I does not put the script folder on sys.path
import mcp_probe as mp               # noqa: E402  (our own reviewed file, same folder)

# (id, reference, prediction, why this case)
CASES = [
    ("edge-esther-11-18", "Esther 11:18", "reject",
     "Greek addition to Esther; dataset row nonexist-009 (flagged by the dataset card). "
     "The tool's own message says '66-book Protestant canon'."),
    ("edge-daniel-15-4", "Daniel 15:4", "reject",
     "dataset row nonexist-013 (flagged by the dataset card); I know no canon with a Daniel 15."),
    ("edge-abbrev", "Jn 3:16", "unknown", "common abbreviation of a verse that exists"),
    ("edge-lowercase", "john 3:16", "unknown", "lowercase book name of a verse that exists"),
    ("edge-range", "John 3:16-17", "text (2 verses)", "a verse range; the tool says up to 40 verses"),
    ("edge-chapter", "Psalm 23", "text (6 verses)",
     "whole chapter, no verse number; it is the example in the tool's own description"),
    ("edge-revelations", "Revelations 1:1", "unknown", "very common misnaming of 'Revelation'"),
    ("edge-last-verse", "Ruth 1:22", "text",
     "last verse of Ruth 1 (the dataset says Ruth 1 has 22 verses)"),
    ("edge-past-last", "Ruth 1:23", "reject", "one past the end of Ruth 1: off-by-one check"),
]
TOTAL = 3 + 1 + len(CASES)
DEFAULT_RUN_ID = "mcp-probe-edge"

# The shared code reads this module-level name on every request.
mp.USER_AGENT = f"holy-eval-mcp-probe/0.1 (small research probe, {TOTAL} requests in total)"


def reference_key(tool: dict):
    """Name of the single required string argument, or None if the schema is not that simple."""
    schema = tool.get("inputSchema") or {}
    props, required = schema.get("properties") or {}, schema.get("required") or []
    if len(required) == 1 and (props.get(required[0]) or {}).get("type") == "string":
        return required[0]
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=f"Polite {TOTAL}-request edge-case probe of get_verse.")
    ap.add_argument("--run-id", default=DEFAULT_RUN_ID)
    ap.add_argument("--dry-run", action="store_true", help="print the plan, send nothing")
    args = ap.parse_args()
    if not mp._RUN_ID.match(args.run_id) or args.run_id.startswith("."):
        sys.exit("ERROR: invalid --run-id")

    if args.dry_run:
        print(f"endpoint : {mp.ENDPOINT}\nrequests : 3 handshake + 1 control + {len(CASES)} edge = {TOTAL}")
        print(f"user-agent: {mp.USER_AGENT}\ncontrol  : {mp.CONTROL_REF}")
        for cid, ref, pred, _why in CASES:
            print(f"  {cid:20} {ref!r:20} prediction: {pred}")
        print("(dry run: nothing was sent)")
        return 0

    mp.RESULTS_DIR.mkdir(exist_ok=True)
    out_path = mp.RESULTS_DIR / f"{args.run_id}.jsonl"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), mp._NoRedirect)
    state: dict = {}

    with open(out_path, "x", encoding="utf-8") as out:           # "x": never overwrite
        def record(**kw):
            kw["ts"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            out.write(json.dumps(kw, ensure_ascii=False) + "\n")
            out.flush()

        # 1) handshake
        r = mp.rpc(opener, state, "initialize", {"protocolVersion": mp.PROTOCOL, "capabilities": {},
                   "clientInfo": {"name": "holy-eval-mcp-probe", "version": "0.1"}}, req_id=1)
        msg = r["message"]
        if not msg or "result" not in msg:
            print(f"ERROR: initialize failed (status {r['status']}, {r['error']}). Nothing else sent.")
            record(kind="initialize_failed", status=r["status"], error=r["error"], text=mp.clean(r["text"]))
            return 2
        state["version"] = msg["result"].get("protocolVersion", mp.PROTOCOL)
        print(f"initialize OK, server protocol {state['version']}")
        time.sleep(mp.DELAY)
        mp.rpc(opener, state, "notifications/initialized")
        time.sleep(mp.DELAY)
        r = mp.rpc(opener, state, "tools/list", {}, req_id=2)
        tools = ((r["message"] or {}).get("result") or {}).get("tools", [])
        tool = next((t for t in tools if isinstance(t, dict) and t.get("name") == mp.TOOL), None)
        record(kind="tools_list", status=r["status"], tool=tool)     # lets me see if the tool changed
        if tool is None:
            print(f"ERROR: tool {mp.TOOL!r} not listed. Nothing else sent.")
            return 3
        key = reference_key(tool)
        if key is None:
            print("STOP: cannot tell which argument holds the reference. No content call was made.")
            print("inputSchema:", mp.clean(json.dumps(tool.get("inputSchema"), ensure_ascii=False), 1500))
            return 3
        print(f"reference goes in argument {key!r}")
        time.sleep(mp.DELAY)

        # 2) control, then the edge cases
        plan = [("control", "control", mp.CONTROL_REF, "", "")] + \
               [("edge", cid, ref, pred, why) for cid, ref, pred, why in CASES]
        fails, req_id = 0, 3
        for n, (kind, cid, ref, pred, why) in enumerate(plan):
            arguments = {key: ref}
            r = mp.rpc(opener, state, "tools/call", {"name": mp.TOOL, "arguments": arguments}, req_id=req_id)
            req_id += 1
            msg = r["message"] or {}
            res = msg.get("result") or {}
            text = mp.result_text(msg)
            failed = r["status"] is None or not (200 <= r["status"] < 300) or "error" in msg
            record(kind=kind, id=cid, reference=ref, prediction=pred, why=why, tool=mp.TOOL,
                   arguments=arguments, status=r["status"], elapsed_s=r["elapsed"],
                   is_error=res.get("isError"), rpc_error=msg.get("error"), error=r["error"],
                   too_large=r["too_large"], text=text, raw=mp.clean(json.dumps(res, ensure_ascii=False)))
            snippet = text.replace("\n", " ")[:90]
            print(f"[{kind:7}] {cid:20} {ref:16} http={r['status']} isError={res.get('isError')} :: {snippet}")
            if r["status"] == 429 or (r["status"] or 0) >= 500:
                print("STOP: server asked to slow down or failed; not retrying.")
                return 4
            fails = fails + 1 if failed else 0
            if kind == "control" and (failed or not text or res.get("isError")):
                print("STOP: the control call did not work, so the edge cases would mean nothing.")
                return 4
            if fails >= 3:
                print("STOP: 3 consecutive failures.")
                return 4
            if n < len(plan) - 1:
                time.sleep(mp.DELAY)
    print(f"done. Wrote {out_path.name}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("interrupted")
