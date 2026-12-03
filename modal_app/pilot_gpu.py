"""Modal GPU job for the calibration pilot: train the known-answer designs and record which warnings fire.

Trains with our diagnostics adapter at the research config (`experiments/hard_rule_chain.yaml`, 8,192 envs),
in one container with a hard time limit, so the cost cannot exceed the cap. Paid (Modal GPU time).

Usage (from the repository root):
  LIMEN/.venv/Scripts/modal.exe run modal_app/pilot_gpu.py::pilot --task hard_rule_chain --seeds 1 --budget screening
"""

import json
import os
import time

import modal

PILOT_LIMIT_S = 35 * 60      # <= ~$0.47 GPU; runs not finished by then are reported as skipped

ROOT = "/root/proj"
image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install_from_requirements("env/linux-gpu.requirements.txt")
    .pip_install("jax[cuda12]==0.6.2", "flatbuffers==25.12.19")
    .env({"PYTHONPATH": f"{ROOT}:{ROOT}/LIMEN"})
    .add_local_dir("LIMEN", f"{ROOT}/LIMEN", ignore=[".venv", ".git", "docs", "**/__pycache__", "limen.egg-info"])
    .add_local_dir("diag", f"{ROOT}/diag", ignore=["**/__pycache__"])
    .add_local_dir("pilot", f"{ROOT}/pilot", ignore=["**/__pycache__", "results"])
    .add_local_dir("experiments", f"{ROOT}/experiments")
    .add_local_dir("analysis", f"{ROOT}/analysis", ignore=["**/__pycache__", "results"])
)
app = modal.App("limen-diag-pilot", image=image)
GPU_ARGS = dict(gpu="L4", cpu=2, memory=8192, scaledown_window=2)


def _versions():
    import subprocess
    import jax
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    return {"nvidia_smi": smi, "jax": jax.__version__, "devices": [str(d) for d in jax.devices()]}


@app.function(timeout=PILOT_LIMIT_S, **GPU_ARGS)
def pilot_remote(task, designs, seeds, timesteps, stop_after_s):
    from pilot import run_pilot
    t0, results = time.time(), []
    for seed in seeds:
        for name in designs:
            if time.time() - t0 > stop_after_s:
                results.append({"task": task, "interface": name, "seed": seed, "skipped": "time cap"})
                continue
            r = run_pilot.run(f"experiments/{task}.yaml", task, name, seed=seed, timesteps=timesteps)
            r["diag"] = {k: v for k, v in r["diag"].items() if not isinstance(v, list) or len(v) < 50}
            results.append(r)
    return {"versions": _versions(), "results": results, "total_s": round(time.time() - t0, 1)}


def _save(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=1, default=str)
    print("saved", path)


@app.local_entrypoint()
def pilot(task: str = "hard_rule_chain", seeds: int = 1, budget: str = "screening"):
    # good first, so a time-capped run still answers the false-alarm question
    designs = ["good", "farm", "flood", "unpaid_success", "distractor", "sparse"]
    steps = {"screening": None, "full": {"hard_rule_chain": 5_000_000}[task]}[budget]
    res = pilot_remote.remote(task, designs, list(range(42, 42 + seeds)), steps, PILOT_LIMIT_S - 5 * 60)
    _save(f"pilot/results/{task}_{budget}_{seeds}seed_{int(time.time())}.json", res)
