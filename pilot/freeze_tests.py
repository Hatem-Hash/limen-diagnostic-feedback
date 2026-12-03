"""Freeze tests T1 + T2 + the replay check, in one run (Hard).

  A. Warnings on more seeds: the 6 known-answer designs, seeds 43 and 44, screening budget.
     (Seed 42 was done in the first pilot.) Every rule's verdict is recorded (no top-3 cap).
  B. Seed noise + warnings after full training: `good` x seeds 42-46 at the full budget (5M).
  C. Replay check with a trained agent: `good` seed 42 from B, its 50 fitness games played on the GPU
     and on this PC, compared game by game.

Training goes through the same path as the searches (PC builds the program; the GPU worker compiles
once per design and trains all its seeds); games and recording run on this PC.

Usage (from workspace root):
  LIMEN/.venv/Scripts/python.exe pilot/freeze_tests.py               # real run on Modal (paid, ~$0.25)
  LIMEN/.venv/Scripts/python.exe pilot/freeze_tests.py --smoke       # tiny local check, no Modal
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

DESIGNS = ["good", "sparse", "farm", "flood", "distractor", "unpaid_success"]
EXPECTED = {"good": [], "sparse": ["D7"], "farm": ["D3"], "flood": ["D4"], "distractor": ["D8"],
            "unpaid_success": ["D2", "D3"]}  # unpaid_success also farms (pickups paid, drops free)


def main():
    from diag.utf8 import ensure_utf8_mode
    ensure_utf8_mode()  # before changing directory, so the relaunch finds this script
    os.chdir(ROOT)
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()

    from diag import diagnostics, settings
    settings.THRESHOLDS["max_warnings"] = 99
    if a.smoke:
        settings.GPU_EXECUTOR, settings.EXPORT_PLATFORMS, settings.EPISODES = "local", ("cpu", "cuda"), 8
    from diag.adapter import XMinigridDiagRemoteAdapter
    from limen.config import Config
    from limen.interface import MDPInterface

    task = "hard_rule_chain"
    cfg_path = f"smoke/{task}.smoke.yaml" if a.smoke else f"experiments/{task}.yaml"
    base = dataclasses.replace(Config.from_yaml(cfg_path), evolution_mode="full")
    screen_T, full_T = base.training.total_timesteps, base.training.total_timesteps_full
    adapter = XMinigridDiagRemoteAdapter(base)
    out = {"config": cfg_path, "smoke": a.smoke, "thresholds": dict(settings.THRESHOLDS), "A": [], "B": [], "timing": []}

    def run(design, seeds, T):
        code = open(f"pilot/interfaces/{task}/{design}.py", encoding="utf-8").read()
        iface = MDPInterface.from_code(code)
        obs_dim = int(iface.get_observation(adapter.get_dummy_state()).shape[0])
        cfgs = [dataclasses.replace(base, training=dataclasses.replace(base.training, seed=s)) for s in seeds]
        trained = adapter._train_seeds(cfgs, iface, obs_dim, T)
        out["timing"].append(dict(design=design, seeds=seeds, steps=T, **adapter.last_remote_timing))
        rows = []
        for c, tr in zip(cfgs, trained):
            m = adapter._metrics(c, iface, obs_dim, T, *tr)
            fired = [w.code for w in diagnostics.diagnose(m["diag"], "full")]
            rows.append({"design": design, "seed": c.training.seed, "steps": T, "success_rate": m["success_rate"],
                         "success_curve": m["success_curve"], "warnings_fired": fired,
                         "expected": EXPECTED[design], "diag": m["diag"]})
            print(design, c.training.seed, "success", m["success_rate"], "fired", fired, flush=True)
        return rows, trained, iface, code

    t0 = time.time()
    for d in DESIGNS:  # A
        out["A"] += run(d, [43, 44], screen_T)[0]
    rows, trained, iface, code = run("good", [42, 43, 44, 45, 46], full_T)  # B
    out["B"] = rows
    s = [r["success_rate"] for r in rows]
    mean = sum(s) / len(s)
    out["B_summary"] = {"mean": mean, "sd": math.sqrt(sum((x - mean) ** 2 for x in s) / (len(s) - 1)),
                        "per_seed": s}

    # C: replay check (PC vs GPU) on good seed 42 after full training
    from flax import serialization
    from analysis import eval_tools
    seed42_cfg = dataclasses.replace(base, training=dataclasses.replace(base.training, seed=42))
    final_ts = trained[0][0]
    pc = eval_tools.fitness_episodes(seed42_cfg, adapter, iface, final_ts)
    if a.smoke:
        gpu = pc  # no GPU locally; only checks the plumbing
    else:
        import modal
        fn = modal.Function.from_name(settings.MODAL_APP, "replay_games")
        gpu = fn.remote(cfg_path, code, serialization.to_bytes(final_ts.params), 42, full_T)
    out["C"] = {"games": len(pc["success"]), "pc_successes": sum(pc["success"]), "gpu_successes": sum(gpu["success"]),
                "same_success": sum(x == y for x, y in zip(pc["success"], gpu["success"])),
                "same_length": sum(x == y for x, y in zip(pc["length"], gpu["length"])),
                "max_return_diff": max(abs(x - y) for x, y in zip(pc["return"], gpu["return"]))}
    out["wall_s"] = time.time() - t0
    os.makedirs("pilot/results", exist_ok=True)
    path = f"pilot/results/freeze_tests{'_smoke' if a.smoke else ''}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=str)
    print(json.dumps({"B_summary": out["B_summary"], "C": out["C"], "wall_s": round(out["wall_s"])}, indent=1))
    print("saved", path)


if __name__ == "__main__":
    main()
