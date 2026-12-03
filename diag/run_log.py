"""Our own per-run log of every LLM call and every candidate evaluation (logging only).

LIMEN's evolution_trace.jsonl never records the prompt text (its include_prompts flag is not wired
through) and skips candidates that crashed. Analyses need both: what each prompt contained (did it
show the diagnostics section?) and every evaluation, crashes included. This wraps LIMEN's
LLMEnsemble.generate and CascadeEvaluator.evaluate, calls them unchanged, and appends one JSON line
per call to <run_dir>/our_log.jsonl.
"""

import hashlib
import json
import threading
import time

_lock = threading.Lock()
_path = None
_consecutive_llm_errors = 0
DIAG_HEADER = "## Behaviour Diagnostics for Parent"
FAILURE_LIST_HEADER = "## Common Failure Modes to Avoid"


def _write(rec):
    with _lock, open(_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def note(event, **fields):
    """Append one extra record (e.g. a GPU call's timing); does nothing when no run log is installed."""
    if _path is not None:
        _write(dict({"event": event, "t": time.time()}, **fields))


def _sha(text):
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


def _versions():
    import subprocess
    import sys
    root = __file__.rsplit("diag", 1)[0]
    out = {"python": sys.version.split()[0]}
    try:
        out["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                                           text=True).stdout.strip()
        out["git_dirty"] = bool(subprocess.run(["git", "status", "--porcelain", "--", "diag", "experiments",
                                                "modal_app", "bridge"], cwd=root, capture_output=True,
                                               text=True).stdout.strip())
        from importlib import metadata  # the venv is made with uv and has no pip
        freeze = ";".join(sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions()))
        out["packages_sha"] = _sha(freeze)
    except Exception as e:  # noqa: BLE001
        out["version_error"] = str(e)[:200]
    return out


def install(run_dir, start_info=None):
    global _path
    import os
    _path = os.path.join(run_dir, "our_log.jsonl")
    # Start marker: lets the analysis see each (re)start and drop records of rounds that were redone, and
    # records the code version and package set for drift checks (stats review, threat I1).
    _write(dict({"event": "start", "t": time.time(), **_versions()}, **(start_info or {})))
    from limen import evaluator, llm_client

    gen = llm_client.LLMEnsemble.generate

    def generate(self, prompt):
        global _consecutive_llm_errors
        t = time.time()
        user = prompt.get("user", "")
        try:
            resp = gen(self, prompt)
        except Exception as e:  # noqa: BLE001
            # Log the failed call, and stop the search if the LLM route is down:
            # SystemExit is not caught by LIMEN, and this round was never checkpointed, so --resume redoes it.
            _consecutive_llm_errors += 1
            _write({"event": "llm_error", "t_start": t, "t_end": time.time(), "prompt_sha": _sha(user),
                    "error": f"{type(e).__name__}: {e}"[:1000], "consecutive": _consecutive_llm_errors})
            from diag import settings
            if _consecutive_llm_errors >= settings.MAX_CONSECUTIVE_LLM_ERRORS:
                raise SystemExit(f"[diag] {_consecutive_llm_errors} LLM calls failed in a row ({e}); search stopped. "
                                 f"Check the bridge, then resume with --resume.")
            raise
        _consecutive_llm_errors = 0
        _write({"event": "llm", "t_start": t, "t_end": time.time(), "prompt_sha": _sha(user),
                "prompt_chars": len(user), "showed_diagnostics": DIAG_HEADER in user,
                "showed_failure_list": FAILURE_LIST_HEADER in user,
                "is_crash_repair": "This program crashed before training" in user,
                "prompt_user": user, "response_has_code": resp.code is not None,
                "code_sha": _sha(resp.code), "input_tokens": resp.input_tokens, "output_tokens": resp.output_tokens,
                "model": getattr(resp, "model", None)})
        return resp

    ev = evaluator.CascadeEvaluator.evaluate

    def evaluate(self, code):
        t = time.time()
        res = ev(self, code)
        m = res.metrics or {}
        cr = res.crash_result
        _write({"event": "eval", "t_start": t, "t_end": time.time(), "code_sha": _sha(code),
                "stage": res.stage.value, "success_rate": m.get("success_rate"), "obs_dim": res.obs_dim,
                "crash_stage": getattr(cr, "stage_failed", None),
                "crash_error": (getattr(cr, "error_message", None) or "")[:500], "code": code})
        return res

    llm_client.LLMEnsemble.generate = generate
    evaluator.CascadeEvaluator.evaluate = evaluate
