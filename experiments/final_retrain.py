"""Final retrain (primary outcome): retrain a search's best design from scratch on fresh seeds.

Reads <run_dir>/best_interface.py and the run's mode (controller_state.json), trains it with the
task's final budget on seeds 1000..1009 (all seeds in one GPU call through the same path as the
searches), scores each seed with LIMEN's own 50-game fitness eval, and records behaviour. Writes
<run_dir>/final_retrain.json: per-seed success, mean, SD and a 95% t-interval.

Usage (from workspace root):
  LIMEN/.venv/Scripts/python.exe experiments/final_retrain.py --run-dir runs/hard_full_on_k0 \
      --config experiments/hard_rule_chain.yaml --gpu modal
Options: --seeds 10 --first-seed 1000 --timesteps N (default: the paper's final budget for the task)
         --gpu modal|inprocess|local-export
"""

import argparse
import dataclasses
import json
import math
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

FINAL_BUDGET = {"hard_rule_chain": 6_000_000}  # paper Table 3


def main():
    from diag.utf8 import ensure_utf8_mode
    ensure_utf8_mode()  # before changing directory, so the relaunch finds this script
    os.chdir(ROOT)
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--gpu", choices=["modal", "inprocess", "local-export"], default="modal")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--first-seed", type=int, default=1000)
    p.add_argument("--timesteps", type=int, default=None)
    a = p.parse_args()

    from diag import settings
    if a.gpu == "local-export":
        settings.GPU_EXECUTOR, settings.EXPORT_PLATFORMS = "local", ("cpu", "cuda")
    from diag.adapter import XMinigridDiagAdapter, XMinigridDiagRemoteAdapter
    from limen.config import Config
    from limen.interface import MDPInterface

    state = json.load(open(os.path.join(a.run_dir, "controller_state.json")))
    mode = state["evolution_mode"]
    cfg = Config.from_yaml(a.config)
    task = os.path.splitext(os.path.basename(cfg.environment.ruleset_file or a.config))[0]
    steps = a.timesteps or FINAL_BUDGET[task]
    cfg = dataclasses.replace(cfg, evolution_mode=mode,
                              training=dataclasses.replace(cfg.training, seed=a.first_seed, num_seeds=a.seeds))
    adapter = (XMinigridDiagAdapter if a.gpu == "inprocess" else XMinigridDiagRemoteAdapter)(cfg)

    raw = open(os.path.join(a.run_dir, "best_interface.py"), "rb").read()
    try:
        code = raw.decode("utf-8")
    except UnicodeDecodeError:  # LIMEN writes this file with the OS default encoding (cp1252 on Windows)
        code = raw.decode("cp1252")
    # LIMEN writes this file in text mode (CRLF on Windows), and MDPInterface.from_code writes it again in text
    # mode, giving CR CR LF: a design with a backslash line continuation then fails to parse (ours k9, 11-16).
    # The search trained the LLM's code with plain LF, so normalizing restores exactly that code.
    code = code.replace("\r\n", "\n")
    from diag.load_design import load_interface
    iface = load_interface(code, mode, adapter)  # required functions and mode overrides as in LIMEN's evaluator
    obs_dim = int(iface.get_observation(adapter.get_dummy_state()).shape[0])

    t = time.time()
    configs = [dataclasses.replace(cfg, training=dataclasses.replace(cfg.training, seed=a.first_seed + i))
               for i in range(a.seeds)]
    trained = adapter._train_seeds(configs, iface, obs_dim, steps)
    per_seed = []
    for c, tr in zip(configs, trained):
        m = adapter._metrics(c, iface, obs_dim, steps, *tr)
        per_seed.append({"seed": c.training.seed, "success_rate": m["success_rate"],
                         "success_curve": m["success_curve"], "learning_curve": m["learning_curve"],
                         "diag": m["diag"]})
    s = [r["success_rate"] for r in per_seed]
    n, mean = len(s), sum(s) / len(s)
    sd = math.sqrt(sum((x - mean) ** 2 for x in s) / (n - 1)) if n > 1 else 0.0
    from scipy import stats
    half = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n) if n > 1 else float("nan")
    out = {"run_dir": a.run_dir, "mode": mode, "task": task, "timesteps": steps, "gpu": a.gpu,
           "seeds": [r["seed"] for r in per_seed], "success_mean": mean, "success_sd": sd,
           "ci95": [mean - half, mean + half], "per_seed": per_seed, "wall_s": time.time() - t,
           "remote_timing": getattr(adapter, "last_remote_timing", None)}
    path = os.path.join(a.run_dir, "final_retrain.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(json.dumps({k: out[k] for k in ("success_mean", "success_sd", "ci95", "seeds", "timesteps")}))
    print("saved", path)


if __name__ == "__main__":
    main()
