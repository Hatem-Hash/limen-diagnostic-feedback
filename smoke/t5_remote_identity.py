"""Test T5: the remote adapter (PC builds the program, executor trains, PC runs the games) must give
the same metrics as the in-process diagnostics adapter, for a single run and for multi-seed training.
The executor runs in this process here (no Modal). Tiny CPU budget (smoke config).

Usage (from workspace root): LIMEN/.venv/Scripts/python.exe smoke/t5_remote_identity.py <task> [design] [full|reward_only]
"""

import dataclasses
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from diag import settings  # noqa: E402
settings.EPISODES = 8
settings.GPU_EXECUTOR, settings.EXPORT_PLATFORMS = "local", ("cpu", "cuda")

from diag.adapter import XMinigridDiagAdapter, XMinigridDiagRemoteAdapter  # noqa: E402
from limen.config import Config  # noqa: E402
from limen.interface import MDPInterface  # noqa: E402

TIMES = {"training_time", "recording_time"}


def strip(m):
    out = {k: v for k, v in m.items() if k not in TIMES}
    if "diag" in out:
        out["diag"] = {k: v for k, v in out["diag"].items() if k not in TIMES}
        if "per_seed" in out["diag"]:
            out["diag"]["per_seed"] = [{k: v for k, v in d.items() if k not in TIMES} for d in out["diag"]["per_seed"]]
    return out


task = sys.argv[1]
design = sys.argv[2] if len(sys.argv) > 2 else "good"
mode = sys.argv[3] if len(sys.argv) > 3 else "full"
cfg = dataclasses.replace(Config.from_yaml(f"smoke/{task}.smoke.yaml"), evolution_mode=mode)
iface = MDPInterface.from_code(open(f"pilot/interfaces/{task}/{design}.py", encoding="utf-8").read())
local, remote = XMinigridDiagAdapter(cfg), XMinigridDiagRemoteAdapter(cfg)
if mode == "reward_only":  # as LIMEN's evaluator does before training
    iface.get_observation = local.get_default_obs_fn()
obs_dim = int(iface.get_observation(local.get_dummy_state()).shape[0])

checks = {}
a, b = strip(local.run_training(cfg, iface, obs_dim)), strip(remote.run_training(cfg, iface, obs_dim))
checks["single_run_identical"] = a == b
a = strip(local.run_training_multi_seed(cfg, iface, obs_dim, cfg.training.total_timesteps_full))
b = strip(remote.run_training_multi_seed(cfg, iface, obs_dim, cfg.training.total_timesteps_full))
checks["multi_seed_identical"] = a == b
if not checks["multi_seed_identical"]:
    checks["diff_keys"] = [k for k in a if a.get(k) != b.get(k)]
    checks["diag_diff_keys"] = [k for k in a["diag"] if a["diag"].get(k) != b["diag"].get(k)]
checks["remote_timing"] = {k: v for k, v in remote.last_remote_timing.items()}
print(json.dumps(checks, indent=1, default=str))
sys.exit(0 if checks["single_run_identical"] and checks["multi_seed_identical"] else 1)
