"""Test T1: the diagnostics adapter must reproduce stock LIMEN training numbers exactly,
and produce a behaviour summary + prompt section. Tiny CPU budget (smoke config).

Usage (from workspace root): LIMEN/.venv/Scripts/python.exe smoke/t1_diag_identity.py <task> <mode>
"""

import dataclasses
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from diag import settings
settings.EPISODES = 8

from diag import diagnostics
from diag.adapter import XMinigridDiagAdapter
from limen.adapters.xminigrid import XMinigridAdapter
from limen.config import Config
from limen.interface import MDPInterface

task, mode = sys.argv[1], sys.argv[2]
cfg = dataclasses.replace(Config.from_yaml(f"smoke/{task}.smoke.yaml"), evolution_mode=mode)
code = open(f"LIMEN/examples/evolved_interfaces/{task}.py").read()

stock, diag_ad = XMinigridAdapter(cfg), XMinigridDiagAdapter(cfg)
iface = MDPInterface.from_code(code)
if mode == "reward_only":
    iface.get_observation = stock.get_default_obs_fn()
obs_dim = int(iface.get_observation(stock.get_dummy_state()).shape[0])

a = stock.run_training(cfg, iface, obs_dim)
b = diag_ad.run_training(cfg, iface, obs_dim)
keys = ["final_return", "final_length", "success_rate", "learning_curve", "success_curve"]
identical = all(a[k] == b[k] for k in keys)
print(json.dumps({"task": task, "mode": mode, "identical_to_stock": identical,
                  "stock": {k: a[k] for k in keys}, "diag_adapter": {k: b[k] for k in keys},
                  "recording_time_s": round(b["diag"]["recording_time"], 1)}, indent=1))
print("\n--- prompt section (treatment arm) ---\n")
print(diagnostics.render(b, mode))
sys.exit(0 if identical else 1)
