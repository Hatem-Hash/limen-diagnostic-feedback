"""Test T3: full LIMEN loop through diag/run_experiment.py against a local stub OpenAI-compatible server (no paid calls).

The stub returns, in order: (1) code that crashes the JIT stage, (2) the shipped example
interface (as the crash repair), then the example interface for every later call.
Runs 2 iterations, then resumes the same run directory for a 3rd iteration.
Every request (system + user prompt) is saved to <run_dir>/stub_requests.jsonl.

Usage (from workspace root): LIMEN/.venv/Scripts/python.exe smoke/t3_diag_stub_loop.py <on|off> [inprocess|local-export]
"""

import json
import os
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TASK = "hard_rule_chain"
ARM = sys.argv[1]
GPU = sys.argv[2] if len(sys.argv) > 2 else "inprocess"  # "local-export" exercises the remote-training path
RUN_DIR = os.path.join("smoke", "runs", f"t3_stub_diag_{ARM}" + ("" if GPU == "inprocess" else f"_{GPU}"))
GOOD = open(os.path.join(ROOT, "LIMEN", "examples", "evolved_interfaces", f"{TASK}.py")).read()
BROKEN = '''import jax
import jax.numpy as jnp

def get_observation(state):
    return state.agent.position.astype(jnp.float32)

def compute_reward(state, action, next_state):
    if next_state.step_num > 3:  # Python control flow on a traced value -> JIT crash
        return jnp.float32(1.0)
    return jnp.float32(0.0)
'''
calls = []


class Stub(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        calls.append(body)
        code = BROKEN if len(calls) == 1 else GOOD
        text = f"```python\n{code}\n```"
        resp = {
            "id": f"stub-{len(calls)}", "object": "chat.completion", "created": 0,
            "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": len(json.dumps(body["messages"])) // 4,
                      "completion_tokens": len(text) // 4,
                      "total_tokens": 0},
        }
        out = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


def run(extra):
    cmd = [sys.executable, os.path.join("diag", "run_experiment.py"), "--diagnostics", ARM, "--diag-episodes", "4", "--gpu", GPU,
           "--config", os.path.join("smoke", f"{TASK}.smoke.yaml"),
           "--task", "Pick up the blue pyramid (transforms to green ball), place near yellow hex.",
           "--api-base", f"http://127.0.0.1:{port}/v1", "--model", "stub-model", "--seed", "43"] + extra
    env = dict(os.environ, OPENAI_API_KEY="stub-no-calls")
    return subprocess.run(cmd, cwd=ROOT, env=env).returncode


if __name__ == "__main__":
    os.chdir(ROOT)
    shutil.rmtree(RUN_DIR, ignore_errors=True)
    server = HTTPServer(("127.0.0.1", 0), Stub)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    rc1 = run(["--run-dir", RUN_DIR, "--iterations", "2"])
    n_first = len(calls)
    rc2 = run(["--resume", RUN_DIR, "--iterations", "3"]) if "noresume" not in sys.argv else None
    server.shutdown()

    with open(os.path.join(RUN_DIR, "stub_requests.jsonl"), "w") as f:
        for c in calls:
            f.write(json.dumps(c) + "\n")
    shown = sum("## Behaviour Diagnostics for Parent" in json.dumps(c) for c in calls)
    print(json.dumps({"rc_first": rc1, "rc_resume": rc2, "llm_calls_first_run": n_first,
                      "llm_calls_total": len(calls), "prompts_with_our_section": shown}))
