"""Run a batch of searches unattended, both versions per k, then each search's final retrain.

  LIMEN/.venv/Scripts/python.exe experiments/run_batch.py --ks 0 1 2 3 4 5 6 7 8 9 --mode full    # 10 + 10
  LIMEN/.venv/Scripts/python.exe experiments/run_batch.py --ks 0 1 2 --mode reward_only         # 3 + 3
Options: --dry-run (print the commands only), --skip-final, --iterations 30.

Order is counterbalanced: even k runs the original first, odd k runs ours first, so neither version is
always second (time-of-day, quota and tool-update effects hit both).

Safety:
- before each search: the bridge must answer /v1/health and the Modal worker must exist;
- a search already at the target round count is skipped; an unfinished one is resumed;
- after a search, the batch stops if it did not reach the target round count (an outage stopped it);
- a final retrain that already has final_retrain.json is not re-run (no double billing, no overwrite);
- a step that lost its Modal connection (exit code 75) is restarted from its last saved round.
Each step is logged to runs/batch_log.jsonl. Needs the LLM bridge running (see README.md).
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PY = sys.executable
TASK = {"config": "experiments/hard_rule_chain.yaml",
        "sentence": "Pick up the blue pyramid (transforms to green ball), place near yellow hex."}
BRIDGE_HEALTH = "http://127.0.0.1:8765/v1/health"
LOST_EXIT = 75          # diag/settings.py REMOTE_LOST_EXIT: the search lost its Modal connection
MAX_LOST_RESTARTS = 10


def log_step(log, **rec):
    with open(log, "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(rec, t=time.time())) + "\n")


def step(cmd, dry, log, label):
    print(">>", label, "\n  ", " ".join(f'"{c}"' if " " in c else c for c in cmd), flush=True)
    if dry:
        return 0
    for attempt in range(MAX_LOST_RESTARTS + 1):
        t = time.time()
        rc = subprocess.call(cmd, cwd=ROOT, env=dict(os.environ, OPENAI_API_KEY="unused"))
        log_step(log, label=label, start=t, end=time.time(), rc=rc, attempt=attempt)
        if rc != LOST_EXIT:
            return rc
        # the Modal connection was lost (diag/adapter.py _spawn_and_poll): restart from the last saved round
        print(f"   Modal connection lost; restarting ({attempt + 1}/{MAX_LOST_RESTARTS}) in 60 s", flush=True)
        time.sleep(60)
        if "diag/run_experiment.py" in cmd and "--run-dir" in cmd:  # a search resumes; a retrain just re-runs
            cmd = [("--resume" if c == "--run-dir" else c) for c in cmd]
    return rc


def preflight():
    """True if the bridge answers and the Modal worker function exists (both free checks)."""
    try:
        with urllib.request.urlopen(BRIDGE_HEALTH, timeout=10) as r:
            ok = json.load(r).get("ok")
        if not ok:
            raise RuntimeError("bridge health not ok")
    except Exception as e:  # noqa: BLE001
        print(f"PRE-FLIGHT FAILED: bridge not answering at {BRIDGE_HEALTH} ({e}). Start it (see README.md).", flush=True)
        return False
    try:
        import modal
        sys.path.insert(0, ROOT)
        from diag import settings
        modal.Function.from_name(settings.MODAL_APP, "train").hydrate()
    except Exception as e:  # noqa: BLE001
        print(f"PRE-FLIGHT FAILED: Modal worker not reachable ({type(e).__name__}: {e}). "
              f"Deploy: modal deploy modal_app/worker.py", flush=True)
        return False
    return True


def rounds_done(run_dir):
    p = os.path.join(ROOT, run_dir, "controller_state.json")
    return json.load(open(p)).get("iteration", 0) if os.path.exists(p) else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ks", type=int, nargs="+", required=True)
    p.add_argument("--mode", choices=["full", "reward_only"], default="full")
    p.add_argument("--iterations", type=int, default=30)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--skip-final", action="store_true")
    a = p.parse_args()
    os.makedirs(os.path.join(ROOT, "runs"), exist_ok=True)
    log = os.path.join(ROOT, "runs", "batch_log.jsonl")
    for k in a.ks:
        arms = ("off", "on") if k % 2 == 0 else ("on", "off")  # counterbalanced order
        for arm in arms:
            run_dir = f"runs/hard_{a.mode}_{arm}_k{k}"
            done = rounds_done(run_dir)
            if done is not None and done >= a.iterations:
                print(f"== {run_dir}: already at {done} rounds, search skipped", flush=True)
            else:
                if not a.dry_run and not preflight():
                    log_step(log, label=f"preflight failed before {run_dir}")
                    return 2
                where = ["--resume", run_dir] if done is not None else ["--run-dir", run_dir]
                cmd = [PY, "diag/run_experiment.py", "--diagnostics", arm, "--gpu", "modal", "--mode", a.mode,
                       "--config", TASK["config"], "--task", TASK["sentence"], "--iterations", str(a.iterations),
                       "--seed", str(42 + k)] + where
                # one call per design from search 1 on, in both versions; search 0 keeps the path it started on
                cmd += ["--one-call-per-design"] if k >= 1 else []
                rc = step(cmd, a.dry_run, log, f"search {run_dir}")
                done = rounds_done(run_dir)
                if not a.dry_run and (rc != 0 or done is None or done < a.iterations):
                    print(f"search {run_dir} stopped at round {done} (rc {rc}); batch halted. "
                          f"Fix the cause, then rerun this command to resume.", flush=True)
                    return 1
            if a.skip_final:
                continue
            if os.path.exists(os.path.join(ROOT, run_dir, "final_retrain.json")):
                print(f"== {run_dir}: final retrain already done, skipped", flush=True)
                continue
            if not a.dry_run and not preflight():
                return 2
            fr = [PY, "experiments/final_retrain.py", "--run-dir", run_dir, "--config", TASK["config"], "--gpu", "modal"]
            if step(fr, a.dry_run, log, f"final retrain {run_dir}") != 0:
                print("final retrain failed; rerun this command to retry it", flush=True)
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
