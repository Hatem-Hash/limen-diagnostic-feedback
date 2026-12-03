"""Run a LIMEN search with the diagnostics add-on.

Both arms record behaviour after every training run (adapter "xminigrid_diag"); only the
treatment arm shows it to the LLM. All other arguments go unchanged to LIMEN's run.py.

  # baseline arm
  python diag/run_experiment.py --diagnostics off --run-dir runs/x --config experiments/hard_rule_chain.yaml ...
  # treatment arm
  python diag/run_experiment.py --diagnostics on  --run-dir runs/y --config ...

Optional: --diag-episodes N (recording episodes per training run, default 50).
Optional: --gpu inprocess|modal|local-export (default inprocess). "modal": the PC builds each training
program, the deployed Modal worker (modal_app/worker.py) compiles and trains it, and the fitness games
and recording run on the PC. "local-export" runs the same path entirely in this process (tests).
"""

import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "LIMEN"))
sys.path.insert(0, ROOT)


def main():
    from diag.utf8 import ensure_utf8_mode
    ensure_utf8_mode()  # Windows: keep LLM code with non-ASCII characters from crashing (see diag/utf8.py)
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--diagnostics", choices=["on", "off"], required=True)
    p.add_argument("--diag-episodes", type=int, default=None)
    p.add_argument("--gpu", choices=["inprocess", "modal", "local-export"], default="inprocess")
    p.add_argument("--one-call-per-design", action="store_true",
                   help="screening and full training of a design in one GPU call (results unchanged)")
    ours, rest = p.parse_known_args()
    if "--run-dir" not in rest and "--resume" not in rest:
        raise SystemExit("Pass --run-dir (or --resume) so the condition can be recorded with the run.")

    from diag import settings
    settings.SHOW_IN_PROMPT = ours.diagnostics == "on"
    if ours.diag_episodes:
        settings.EPISODES = ours.diag_episodes
    if ours.gpu == "local-export":
        settings.GPU_EXECUTOR, settings.EXPORT_PLATFORMS = "local", ("cpu", "cuda")
    adapter_type = "xminigrid_diag" if ours.gpu == "inprocess" else "xminigrid_diag_remote"

    # Seeding: LIMEN's --seed sets only the training seeds. Use the same value
    # for Python's global random (LIMEN's prompt sampling) and for the archive's sampler (fixed at 42 in
    # LIMEN), so search k is reproducible in its own choices and matched between the two versions.
    search_seed = int(rest[rest.index("--seed") + 1]) if "--seed" in rest else None
    if search_seed is not None:
        import random
        random.seed(search_seed)

    import diag.adapter  # noqa: F401  (registers "xminigrid_diag")
    if ours.one_call_per_design:
        diag.adapter.XMinigridDiagRemoteAdapter.ONE_CALL_PER_DESIGN = True
    from diag.prompts import DiagnosticPromptBuilder
    import limen.controller
    from limen.config import Config

    original = Config.from_yaml.__func__

    def from_yaml(cls, path):
        cfg = original(cls, path)
        if cfg.environment.adapter_type != "xminigrid":
            raise SystemExit("The diagnostics add-on currently supports XLand-MiniGrid configs only.")
        cfg.environment.adapter_type = adapter_type
        if search_seed is not None:
            cfg.database.random_seed = search_seed
        return cfg

    Config.from_yaml = classmethod(from_yaml)
    limen.controller.PromptBuilder = DiagnosticPromptBuilder

    flag = "--run-dir" if "--run-dir" in rest else "--resume"
    run_dir = rest[rest.index(flag) + 1]
    os.makedirs(run_dir, exist_ok=True)
    condition = {"diagnostics_shown": settings.SHOW_IN_PROMPT, "episodes": settings.EPISODES, "gpu": ours.gpu,
                 "search_seed": search_seed, "seed_offset": settings.SEED_OFFSET, "thresholds": settings.THRESHOLDS,
                 "one_call_per_design": ours.one_call_per_design}
    cond_path = os.path.join(run_dir, "diag_condition.json")
    state_path = os.path.join(run_dir, "controller_state.json")
    resumed_from = None
    if flag == "--resume" and os.path.exists(cond_path):
        # Refuse to resume a run under a different version or seed.
        old = json.load(open(cond_path))
        for k in ("diagnostics_shown", "search_seed", "thresholds"):
            if old.get(k) != condition[k]:
                raise SystemExit(f"[diag] --resume with a different {k} than the run was started with "
                                 f"({old.get(k)!r} vs {condition[k]!r}); refusing to mix conditions.")
        if os.path.exists(state_path):
            resumed_from = json.load(open(state_path)).get("iteration")
    from diag import run_log
    # logging only: every prompt and every evaluation, crashes included; the start marker records restarts
    run_log.install(run_dir, {"resume": flag == "--resume", "resumed_from_iteration": resumed_from, **condition})
    with open(cond_path, "w") as f:
        json.dump(condition, f, indent=2)

    # Logging only (2026-10-24): LIMEN's log file takes DEBUG from every library. Modal's network libraries
    # then wrote the request headers, including the Modal token secret, into evolution.log. Keep them out.
    import logging
    for name in ("hpack", "h2", "grpclib", "httpcore", "modal", "asyncio"):
        logging.getLogger(name).setLevel(logging.WARNING)

    import run as limen_run
    sys.argv = [os.path.join(ROOT, "LIMEN", "run.py")] + rest
    limen_run.main()


if __name__ == "__main__":
    main()
