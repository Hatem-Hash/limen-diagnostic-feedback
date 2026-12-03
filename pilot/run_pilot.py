"""Train one pilot interface with the diagnostics adapter and report success + which warnings fire.

No LLM is involved. The same function runs locally at smoke scale (to check the code) and,
later, inside a Modal GPU job at screening/full budgets.

Usage (from workspace root):
  LIMEN/.venv/Scripts/python.exe pilot/run_pilot.py <config.yaml> <task> <interface> [seed] [timesteps]
"""

import dataclasses
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from diag import diagnostics, settings
from diag.adapter import XMinigridDiagAdapter
from limen.config import Config
from limen.interface import MDPInterface

EXPECTED = {"good": [], "sparse": ["D7"], "farm": ["D3"], "flood": ["D4"],
            "distractor": ["D8"], "unpaid_success": ["D2"]}


def run(config_path, task, name, seed=42, timesteps=None, mode="full"):
    settings.THRESHOLDS["max_warnings"] = 99  # the pilot needs every rule's verdict, not the prompt's top 3
    cfg = Config.from_yaml(config_path)
    training = dataclasses.replace(cfg.training, seed=seed,
                                   total_timesteps=timesteps or cfg.training.total_timesteps)
    cfg = dataclasses.replace(cfg, evolution_mode=mode, training=training)
    adapter = XMinigridDiagAdapter(cfg)
    iface = MDPInterface.from_code(open(f"pilot/interfaces/{task}/{name}.py").read())
    obs_dim = int(iface.get_observation(adapter.get_dummy_state()).shape[0])
    t0 = time.time()
    m = adapter.run_training(cfg, iface, obs_dim)
    fired = [w.code for w in diagnostics.diagnose(m["diag"], mode)]
    return {"task": task, "interface": name, "seed": seed, "timesteps": cfg.training.total_timesteps,
            "success_rate": m["success_rate"], "success_curve": m["success_curve"],
            "warnings_fired": fired, "expected": EXPECTED.get(name),
            "wall_time_s": round(time.time() - t0, 1), "diag": m["diag"]}


if __name__ == "__main__":
    cfg_path, task, name = sys.argv[1], sys.argv[2], sys.argv[3]
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 42
    steps = int(sys.argv[5]) if len(sys.argv) > 5 else None
    r = run(cfg_path, task, name, seed, steps)
    print(json.dumps({k: v for k, v in r.items() if k != "diag"}))
