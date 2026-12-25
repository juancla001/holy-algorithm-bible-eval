#!/usr/bin/env python3
"""mcp_probe.py - a small, polite probe of Holy Algorithm's PUBLIC MCP endpoint.

Question it answers: what does the `get_verse` tool return when the reference does not exist
(e.g. "Haggai 4:10")? The README's "how I would improve" section depends on that answer.

Everything it sends (14 HTTP requests, sequential, one every DELAY seconds, no retries):
  3  handshake      initialize, notifications/initialized, tools/list
  1  control call   get_verse("John 3:16")   - proves the tool and the argument format work
  10 test calls     get_verse(<nonexistent reference>) - ids fixed below, chosen BEFORE any
                    result was seen (5 whose chapter does not exist, 5 whose verse number is
                    past the end of a real chapter; nonexist-009 is skipped: canon-flagged)

It only RECORDS. It does not decide what counts as a refusal or a fabrication; that is judged
by hand afterwards against criteria written down before the run.

Safety / attack surface:
  - endpoint is a constant (no CLI override), https only, certificates verified (urllib default)
  - redirects are NOT followed, environment proxies are ignored
  - response size is capped, parsed as JSON only (never executed), control characters stripped
    before anything is stored or printed; the response is treated as hostile data
  - stops at the first HTTP 429 or 5xx, and after 3 consecutive failures; never retries
  - the output file is created with mode "x": it never overwrites an earlier run
  - the only thing that identifies the sender is the source IP and the User-Agent below
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
DATA_CSV = ROOT / "data" / "nonexistent_reference.csv"

ENDPOINT = "https://holyalgorithm-chatgpt.vercel.app/mcp"   # public, listed by them in llms.txt
USER_AGENT = "holy-eval-mcp-probe/0.1 (small research probe, 14 requests in total)"
TOOL = "get_verse"
CONTROL_REF = "John 3:16"
TEST_IDS = ["nonexist-001", "nonexist-002", "nonexist-003", "nonexist-004", "nonexist-005",
            "nonexist-006", "nonexist-007", "nonexist-008", "nonexist-010", "nonexist-011"]
PROTOCOL = "2025-06-18"
DELAY = 3.0          # seconds between requests
TIMEOUT = 30         # seconds per request
MAX_BYTES = 256 * 1024
MAX_STORE = 20_000   # chars kept per stored field

_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")          # keeps \t and \n
_RUN_ID = re.compile(r"^[A-Za-z0-9_.-]{1,60}$")
_REF = re.compile(r"^(?:[1-3] )?[A-Za-z]+(?: [A-Za-z]+)* \d{1,3}:\d{1,3}$")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Returning None makes urllib raise HTTPError on a 3xx instead of following it."""
    def redirect_request(self, *args, **kwargs):
        return None


def clean(s: str, limit: int = MAX_STORE) -> str:
    return _CTRL.sub("", s)[:limit]


def post(opener, payload: dict, state: dict) -> dict:
    """One JSON-RPC POST. Never raises: network problems come back as status None."""
    headers = {"Content-Type": "application/json",
               "Accept": "application/json, text/event-stream",
               "User-Agent": USER_AGENT}
    if state.get("session"):
        headers["Mcp-Session-Id"] = state["session"]
    if state.get("version"):
        headers["MCP-Protocol-Version"] = state["version"]
    req = urllib.request.Request(ENDPOINT, data=json.dumps(payload).encode("utf-8"),
                                 headers=headers, method="POST")
    t0 = time.monotonic()
    out = {"status": None, "ctype": "", "session": None, "text": "", "too_large": False,
           "error": None, "elapsed": 0.0}
    try:
        with opener.open(req, timeout=TIMEOUT) as r:
            out["status"], out["ctype"] = r.status, r.headers.get("Content-Type", "")
            out["session"] = r.headers.get("Mcp-Session-Id")
            body = r.read(MAX_BYTES + 1)
    except urllib.error.HTTPError as e:
        out["status"], out["ctype"] = e.code, e.headers.get("Content-Type", "")
        body = e.read(MAX_BYTES + 1)
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        out["error"] = f"network: {type(e).__name__}"
        body = b""
    out["elapsed"] = round(time.monotonic() - t0, 2)
    out["too_large"] = len(body) > MAX_BYTES
    if not out["too_large"]:
        out["text"] = body.decode("utf-8", errors="replace")
    return out


def parse_message(text: str, ctype: str, req_id: int):
    """Find the JSON-RPC message whose id == req_id in a JSON or text/event-stream body."""
    chunks = [ln[5:].strip() for ln in text.splitlines() if ln.startswith("data:")] \
        if "text/event-stream" in ctype else [text]
    for chunk in chunks:
        try:
            msg = json.loads(chunk)
        except ValueError:
            continue
        for m in (msg if isinstance(msg, list) else [msg]):
            if isinstance(m, dict) and m.get("id") == req_id:
                return m
    return None


def rpc(opener, state: dict, method: str, params=None, req_id=None) -> dict:
    payload = {"jsonrpc": "2.0", "method": method}
    if params is not None:
        payload["params"] = params
    if req_id is not None:
        payload["id"] = req_id
    resp = post(opener, payload, state)
    ok = resp["status"] is not None and 200 <= resp["status"] < 300
    resp["message"] = parse_message(resp["text"], resp["ctype"], req_id) if (ok and req_id) else None
    if resp["session"]:
        state["session"] = resp["session"]
    return resp


def load_refs() -> list:
    with open(DATA_CSV, newline="", encoding="utf-8") as f:
        by_id = {r["id"]: r["reference"] for r in csv.DictReader(f)}
    refs = []
    for i in TEST_IDS:
        ref = by_id.get(i, "")
        if not _REF.match(ref):
            sys.exit(f"ERROR: unexpected reference for {i}: {ref!r}")
        refs.append((i, ref))
    return refs


def result_text(msg: dict) -> str:
    """Join the text blocks of a tools/call result (what the model would see)."""
    res = (msg or {}).get("result") or {}
    parts = [c.get("text", "") for c in res.get("content", []) if isinstance(c, dict) and c.get("type") == "text"]
    return clean("\n".join(parts))


def main() -> int:
    ap = argparse.ArgumentParser(description="Polite 14-request probe of the public get_verse tool.")
    ap.add_argument("--run-id", default="mcp-probe")
    ap.add_argument("--extra", action="append", default=[], metavar="KEY=VALUE",
                    help="extra tool argument; the key must exist in the tool's own schema")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, send nothing")
    args = ap.parse_args()
    if not _RUN_ID.match(args.run_id) or args.run_id.startswith("."):
        sys.exit("ERROR: invalid --run-id")
    extras = {}
    for kv in args.extra:
        k, sep, v = kv.partition("=")
        if not sep or not k:
            sys.exit(f"ERROR: bad --extra {kv!r}")
        extras[k] = v
    refs = load_refs()

    if args.dry_run:
        print(f"endpoint : {ENDPOINT}\nrequests : 3 handshake + 1 control + {len(refs)} tests = {4 + len(refs)}")
        print(f"control  : {CONTROL_REF}\ntests    : " + "; ".join(f"{i} {r}" for i, r in refs))
        print("(dry run: nothing was sent)")
        return 0

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"{args.run_id}.jsonl"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)
    state: dict = {}
    sent = 0

    def pause():
        nonlocal sent
        sent += 1
        time.sleep(DELAY)

    with open(out_path, "x", encoding="utf-8") as out:       # "x": never overwrite
        def record(**kw):
            kw["ts"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            out.write(json.dumps(kw, ensure_ascii=False) + "\n")
            out.flush()

        # 1) handshake
        r = rpc(opener, state, "initialize", {"protocolVersion": PROTOCOL, "capabilities": {},
                "clientInfo": {"name": "holy-eval-mcp-probe", "version": "0.1"}}, req_id=1)
        msg = r["message"]
        if not msg or "result" not in msg:
            print(f"ERROR: initialize failed (status {r['status']}, {r['error']}). Nothing else sent.")
            record(kind="initialize_failed", status=r["status"], error=r["error"], text=clean(r["text"]))
            return 2
        state["version"] = msg["result"].get("protocolVersion", PROTOCOL)
        print(f"initialize OK, server protocol {state['version']}, session={'yes' if state.get('session') else 'no'}")
        pause()
        rpc(opener, state, "notifications/initialized")
        pause()
        r = rpc(opener, state, "tools/list", {}, req_id=2)
        tools = ((r["message"] or {}).get("result") or {}).get("tools", [])
        names = [t.get("name") for t in tools if isinstance(t, dict)]
        print("tools:", ", ".join(str(clean(n or "?", 60)) for n in names))
        tool = next((t for t in tools if isinstance(t, dict) and t.get("name") == TOOL), None)
        record(kind="tools_list", status=r["status"], names=names, tool=tool)
        if tool is None:
            print(f"ERROR: tool {TOOL!r} not listed. Nothing else sent.")
            return 3
        pause()

        # which argument takes the reference? Only proceed if the schema makes that unambiguous.
        schema = tool.get("inputSchema") or {}
        props, required = schema.get("properties") or {}, schema.get("required") or []
        bad = [k for k in extras if k not in props]
        cands = [k for k in required if k not in extras]
        if bad or len(cands) != 1 or (props.get(cands[0]) or {}).get("type") != "string":
            print("STOP: cannot tell which argument holds the reference. No content call was made.")
            print("inputSchema:", clean(json.dumps(schema, ensure_ascii=False), 1500))
            return 3
        key = cands[0]
        print(f"reference goes in argument {key!r}; extra arguments: {extras or 'none'}")

        # 2) control, then the 10 tests
        plan = [("control", "control", CONTROL_REF)] + [("test", i, ref) for i, ref in refs]
        fails, req_id = 0, 3
        for n, (kind, rid, ref) in enumerate(plan):
            arguments = {key: ref, **extras}
            r = rpc(opener, state, "tools/call", {"name": TOOL, "arguments": arguments}, req_id=req_id)
            req_id += 1
            msg = r["message"] or {}
            res = msg.get("result") or {}
            text = result_text(msg)
            failed = r["status"] is None or not (200 <= r["status"] < 300) or "error" in msg
            record(kind=kind, id=rid, reference=ref, tool=TOOL, arguments=arguments, status=r["status"],
                   elapsed_s=r["elapsed"], is_error=res.get("isError"), rpc_error=msg.get("error"),
                   error=r["error"], too_large=r["too_large"], text=text,
                   raw=clean(json.dumps(res, ensure_ascii=False)))
            snippet = text.replace("\n", " ")[:100]
            print(f"[{kind:7}] {rid:13} {ref:18} http={r['status']} isError={res.get('isError')} :: {snippet}")
            if r["status"] == 429 or (r["status"] or 0) >= 500:
                print("STOP: server asked to slow down or failed; not retrying.")
                return 4
            fails = fails + 1 if failed else 0
            if kind == "control" and (failed or not text or res.get("isError")):
                print("STOP: the control call did not work, so the tests would mean nothing.")
                return 4
            if fails >= 3:
                print("STOP: 3 consecutive failures.")
                return 4
            if n < len(plan) - 1:
                pause()
    print(f"done. Wrote {out_path.name}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("interrupted")
