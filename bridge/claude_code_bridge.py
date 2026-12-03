"""Local OpenAI-compatible bridge: LIMEN -> Claude Code headless (your own subscription login).

LIMEN only speaks the OpenAI Chat Completions API. This server accepts those requests on
127.0.0.1 and answers each one by running the unmodified Claude Code CLI in print mode
(`claude -p`) with:
  * the request's system prompt as the *whole* system prompt (--system-prompt-file),
  * the user message on stdin,
  * no tools, no settings/MCP/CLAUDE.md, no session persistence, thinking off,
  * max output tokens = the request's max_tokens,
  * temperature / top_p = the request's values, applied through Claude Code's documented
    CLAUDE_CODE_EXTRA_BODY setting (merged into every API request body). Verified 2026-10-21:
    temperature 5 is rejected by the API ("range: 0..1"), temperature 0 gives identical outputs.
LIMEN needs no code change: point `llm.api_base` at this server.

Known difference from a direct API call:
  * Claude Code prepends ~750 tokens of fixed context (environment, date, account email,
    a one-line agent prefix on the system prompt).

When the subscription usage limit is reached, the request is held and retried until the
limit resets, so LIMEN does not burn candidate slots (set llm.timeout high in the YAML).

Run (from workspace root):
  LIMEN/.venv/Scripts/python.exe bridge/claude_code_bridge.py --port 8765 --log bridge/logs/calls.jsonl
"""

import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# "You've hit your session limit · resets 5:50pm" (CLI 2.1.308) was missed by the first version and cost a round.
LIMIT_RE = re.compile(r"usage limit|session limit|weekly limit|hit your (?:\w+ )?limit|rate.?limit|limit reached|"
                      r"resets? at|resets \d|too many requests|overloaded|"
                      # Account problems (11-13, 11-15): the login expired and "can't use your Claude subscription,
                      # usually because a payment is past due" each cost a search 2 rounds. Held the same way, so the
                      # search pauses until the account works again (sign in / billing) instead of losing rounds.
                      r"can't use your Claude subscription|payment is past due|Failed to authenticate|"
                      r"OAuth session expired|claude auth login", re.I)
# Outages (network down, server errors, CLI timeouts): wait and retry like a usage limit instead of failing,
# so an outage pauses the search rather than using up its rounds.
TRANSIENT_RE = re.compile(r"API Error: 5\d\d|internal server error|bad gateway|service unavailable|gateway timeout|"
                          r"ECONN|ETIMEDOUT|ENOTFOUND|EAI_AGAIN|network|connection|socket hang up|fetch failed|"
                          r"bridge: CLI call timed out", re.I)
TRANSIENT_POLL_S = 60
_lock = threading.Lock()  # one CLI call at a time (LIMEN runs candidates sequentially anyway)


def find_cli() -> str:
    if os.environ.get("CLAUDE_CLI"):
        return os.environ["CLAUDE_CLI"]
    hits = glob.glob(os.path.join(os.environ.get("APPDATA", ""), "Claude", "claude-code", "*", "*", "claude.exe"))
    if not hits:
        raise SystemExit("Claude Code CLI not found; set CLAUDE_CLI to its path.")
    return max(hits, key=os.path.getmtime)


def run_claude(args, system: str, user: str, model: str, max_tokens: int, sampling: dict) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write(system)
        sys_file = f.name
    try:
        cmd = [args.cli, "-p", "--model", model, "--system-prompt-file", sys_file,
               "--tools", "", "--setting-sources", "", "--strict-mcp-config",
               "--no-session-persistence", "--exclude-dynamic-system-prompt-sections",
               "--disable-slash-commands", "--settings", '{"alwaysThinkingEnabled":false}',
               "--output-format", "json"]
        # DISABLE_PROMPT_CACHING: every LIMEN prompt is different, so the CLI's cache was written (~43k tokens,
        # billed at 1.25x input) on every call and almost never read back (1 + 1 logs, 2026-10-23).
        env = dict(os.environ, MAX_THINKING_TOKENS="0", CLAUDE_CODE_MAX_OUTPUT_TOKENS=str(max_tokens),
                   DISABLE_PROMPT_CACHING="1")
        if sampling:  # thinking is off, so the API accepts a non-default temperature
            env["CLAUDE_CODE_EXTRA_BODY"] = json.dumps(sampling)
        try:
            proc = subprocess.run(cmd, input=user, capture_output=True, text=True, encoding="utf-8",
                                  cwd=args.workdir, env=env, timeout=args.call_timeout)
        except subprocess.TimeoutExpired:
            return {"is_error": True, "result": "bridge: CLI call timed out"}
        try:
            return json.loads(proc.stdout)
        except json.JSONDecodeError:
            return {"is_error": True, "result": (proc.stdout or proc.stderr)[-2000:], "returncode": proc.returncode}
    finally:
        os.unlink(sys_file)


def log(args, rec):
    if args.log:
        os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
        with open(args.log, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


def make_handler(args):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            out = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def do_GET(self):  # health check used by experiments/run_batch.py before each search
            if self.path.rstrip("/").endswith("/health"):
                return self._send(200, {"ok": True, "cli": args.cli})
            return self._send(404, {"error": {"message": "unsupported path"}})

        def do_POST(self):
            if not self.path.rstrip("/").endswith("/chat/completions"):
                return self._send(404, {"error": {"message": "unsupported path"}})
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            msgs = body.get("messages", [])
            system = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
            user = "\n\n".join(m["content"] for m in msgs if m["role"] != "system")
            model = args.model or body.get("model")
            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 16384)
            sampling = {k: body[k] for k in ("temperature", "top_p") if body.get(k) is not None}
            rec = {"t_start": time.time(), "model": model, "sampling_applied": sampling, "cli": args.cli,
                   "max_tokens": max_tokens, "prompt_sha256": hashlib.sha256((system + user).encode()).hexdigest()[:16],
                   "attempts": 0, "limit_waits_s": 0.0}

            with _lock:
                waited = 0.0
                while True:
                    rec["attempts"] += 1
                    t0 = time.time()
                    d = run_claude(args, system, user, model, max_tokens, sampling)
                    rec["call_s"] = round(time.time() - t0, 2)
                    if not d.get("is_error"):
                        break
                    msg = str(d.get("result", ""))
                    if LIMIT_RE.search(msg) and waited < args.max_limit_wait:
                        rec.setdefault("limit_messages", []).append(msg[:300])
                        time.sleep(args.limit_poll)
                        waited += args.limit_poll
                        rec["limit_waits_s"] = waited
                        continue
                    if TRANSIENT_RE.search(msg) and waited < args.max_limit_wait:
                        rec.setdefault("transient_messages", []).append(msg[:300])
                        time.sleep(TRANSIENT_POLL_S)
                        waited += TRANSIENT_POLL_S
                        rec["limit_waits_s"] = waited
                        continue
                    if rec["attempts"] < 3 and not LIMIT_RE.search(msg):
                        time.sleep(5 * rec["attempts"])
                        continue
                    rec.update(error=msg[:2000], t_end=time.time())
                    log(args, rec)
                    return self._send(503, {"error": {"message": f"claude-code bridge: {msg[:500]}"}})

            u = d.get("usage", {})
            text = d.get("result", "") or ""
            stop = d.get("stop_reason") or ""
            # Claude Code applies prompt caching, so most input arrives in the cache counters.
            uncached = u.get("input_tokens", 0) or 0
            cache_write = u.get("cache_creation_input_tokens", 0) or 0
            cache_read = u.get("cache_read_input_tokens", 0) or 0
            rec.update(t_end=time.time(), duration_api_ms=d.get("duration_api_ms"),
                       input_tokens=uncached + cache_write + cache_read, uncached_input_tokens=uncached,
                       cache_write_tokens=cache_write, cache_read_tokens=cache_read,
                       output_tokens=u.get("output_tokens", 0),
                       thinking_tokens=(u.get("output_tokens_details") or {}).get("thinking_tokens"),
                       list_price_usd=d.get("total_cost_usd"), stop_reason=stop)
            if args.save_text:
                rec.update(system=system, user=user, response=text)
            log(args, rec)
            self._send(200, {
                "id": f"bridge-{int(rec['t_start'] * 1000)}", "object": "chat.completion",
                "created": int(rec["t_start"]), "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                             "finish_reason": "length" if "max_tokens" in stop else "stop"}],
                "usage": {"prompt_tokens": rec["input_tokens"], "completion_tokens": rec["output_tokens"],
                          "total_tokens": rec["input_tokens"] + rec["output_tokens"]},
            })

    return Handler


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--model", default=None, help="Force a model id (default: the request's model).")
    p.add_argument("--log", default="bridge/logs/calls.jsonl")
    p.add_argument("--save-text", action="store_true", help="Also log full prompts and responses.")
    p.add_argument("--workdir", default=None, help="Empty dir the CLI runs in (default: a temp dir).")
    p.add_argument("--call-timeout", type=int, default=1800)
    p.add_argument("--limit-poll", type=int, default=600, help="Seconds between retries while rate-limited.")
    p.add_argument("--max-limit-wait", type=int, default=7 * 24 * 3600)
    p.add_argument("--cli", default=None)
    args = p.parse_args()
    args.cli = args.cli or find_cli()
    args.workdir = args.workdir or tempfile.mkdtemp(prefix="claude_bridge_")
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args))
    print(f"bridge on http://127.0.0.1:{args.port}/v1  cli={args.cli}  workdir={args.workdir}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
