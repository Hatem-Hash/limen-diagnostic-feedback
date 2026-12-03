"""The GPU worker used by searches: compiles and runs a training program built on the PC.

The PC (diag.adapter.XMinigridDiagRemoteAdapter) sends the exported program plus one input set
per seed; this compiles once and trains each seed, then the GPU is released. Fitness games and
recording run on the PC. Kernel-tuning results and compiled programs are kept on a Volume so
later calls reuse them (same programs, same kernel choices).

Deploy once (free while idle):  LIMEN/.venv/Scripts/modal.exe deploy modal_app/worker.py
Fallback worker: a second app that takes an A10 when no L4 is free.
  LIMEN_WORKER_APP=limen-diag-worker-fb LIMEN_WORKER_GPUS=L4,A10 LIMEN/.venv/Scripts/modal.exe deploy modal_app/worker.py
A search uses it when the environment variable LIMEN_MODAL_APP names it.
"""

import os

import modal

ROOT = "/root/proj"
image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install_from_requirements("env/linux-gpu.requirements.txt")
    .pip_install("jax[cuda12]==0.6.2", "flatbuffers==25.12.19")
    .env({
        "PYTHONPATH": f"{ROOT}:{ROOT}/LIMEN",
        "XLA_FLAGS": "--xla_gpu_per_fusion_autotune_cache_dir=/cache/autotune",
    })
    .add_local_dir("LIMEN/limen", f"{ROOT}/LIMEN/limen", ignore=["**/__pycache__"])
    .add_local_dir("LIMEN/rulesets", f"{ROOT}/LIMEN/rulesets", ignore=["**/__pycache__"])
    .add_local_dir("diag", f"{ROOT}/diag", ignore=["**/__pycache__"])
    .add_local_dir("analysis", f"{ROOT}/analysis", ignore=["**/__pycache__", "results", "exports"])
    .add_local_dir("experiments", f"{ROOT}/experiments", ignore=["**/__pycache__"])
)
app = modal.App(os.environ.get("LIMEN_WORKER_APP", "limen-diag-worker"), image=image)
GPU = os.environ.get("LIMEN_WORKER_GPUS", "L4").split(",")  # Modal tries the list in order
GPU = GPU[0] if len(GPU) == 1 else GPU
cache_vol = modal.Volume.from_name("limen-xla-cache", create_if_missing=True)
# L4 first: the PC sends an L4-only call with a token and switches to the fallback worker if the
# token has not appeared here within settings.L4_FIRST_S (diag/adapter.py _l4_first).
started = modal.Dict.from_name("limen-call-started", create_if_missing=True)


def _mark_started(token):
    if token:
        try:
            started.put(token, True)
        except Exception:  # noqa: BLE001  (a missing mark only sends a later call to the fallback)
            pass


# Imports at container start, before any call is taken, so a call cancelled by the L4-first routing can't stop
# halfway through `import jax` and leave a broken module for the next call. The imports inside the functions
# below are then no-ops.
if not modal.is_local():
    import jax
    jax.config.update("jax_compilation_cache_dir", "/cache/jax")
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    import jax.numpy  # noqa: F401
    import tensorflow_probability.substrates.jax  # noqa: F401
    from diag import remote_train  # noqa: F401  (limen.train and its dependencies)


@app.function(gpu=GPU, cpu=2, memory=8192, timeout=40 * 60, scaledown_window=2,
              volumes={"/cache": cache_vol})
def train(blob, packed_inputs_list, token=None):
    _mark_started(token)
    import time
    t0 = time.time()
    os.makedirs("/cache/autotune", exist_ok=True)
    import jax
    jax.config.update("jax_compilation_cache_dir", "/cache/jax")
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    from diag import remote_train
    import_s = time.time() - t0
    outputs, timing = remote_train.run_exported(blob, packed_inputs_list)
    t = time.time()
    cache_vol.commit()
    timing.update(import_s=import_s, commit_s=time.time() - t, device=str(jax.devices()[0]), gpu=jax.devices()[0].device_kind)
    return outputs, timing


@app.function(gpu=GPU, cpu=2, memory=12288, timeout=40 * 60, scaledown_window=2,
              volumes={"/cache": cache_vol})
def train_many(jobs, token=None):
    """One call per design: a design's screening and full-training programs in one call, compiled at the
    same time, then trained in order. 12 GiB: two programs compiling at once peaked at ~7 GB."""
    _mark_started(token)
    import time
    t0 = time.time()
    os.makedirs("/cache/autotune", exist_ok=True)
    import jax
    jax.config.update("jax_compilation_cache_dir", "/cache/jax")
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    from diag import remote_train
    import_s = time.time() - t0
    out = remote_train.run_exported_many(jobs)
    t = time.time()
    cache_vol.commit()
    for _, timing in out:
        timing.update(import_s=import_s, commit_s=time.time() - t, device=str(jax.devices()[0]), gpu=jax.devices()[0].device_kind)
    return out


@app.function(gpu=GPU, cpu=2, memory=8192, timeout=15 * 60, scaledown_window=2,
              volumes={"/cache": cache_vol})
def replay_games(config_rel, code, params_bytes, seed, total_timesteps, mode="full"):
    """Check only: play LIMEN's 50 fitness games on the GPU with weights trained earlier, and return
    each game's outcome, so the PC's replay of the same games can be compared one by one."""
    import dataclasses
    os.chdir(ROOT)
    from flax import serialization
    from analysis import eval_tools
    from diag.adapter import XMinigridDiagAdapter
    from limen.config import Config
    from limen.interface import MDPInterface
    from limen.train import make_states
    cfg = Config.from_yaml(config_rel)
    cfg = dataclasses.replace(cfg, evolution_mode=mode, training=dataclasses.replace(cfg.training, seed=seed))
    adapter = XMinigridDiagAdapter(cfg)
    from diag.load_design import load_interface
    iface = load_interface(code, mode, adapter)
    obs_dim = int(iface.get_observation(adapter.get_dummy_state()).shape[0])
    _, _, _, _, ts = make_states(cfg, adapter, iface, obs_dim, total_timesteps)
    ts = ts.replace(params=serialization.from_bytes(ts.params, params_bytes))
    return eval_tools.fitness_episodes(cfg, adapter, iface, ts)
