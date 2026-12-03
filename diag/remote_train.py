"""Build LIMEN's training program on the PC; only compile + train on the GPU.

`prepare()` runs LIMEN's own set-up (`make_states`, `make_train`) on the PC and exports the exact pmap'd
training function with `jax.export` (wrapped in jit, nothing else changed) for the GPU. The GPU side
(`run_exported`) only deserialises, compiles and runs it. `finish()` rebuilds LIMEN's training output on
the PC. Only the final weights and the training curves come back (not the optimiser state or the
8,192 env states), and inputs travel compressed. One compiled program can train several seeds.

The returned dict has the same keys and values as `limen.train.run_training` up to the point where it
calls `_run_success_eval`; the fitness games and the recording then run on the PC.
"""

import io
import time

import jax
import numpy as np
from flax.jax_utils import replicate, unreplicate
from jax import export as jex

from limen.train import make_states, make_train


def _states(config, adapter, mdp_interface, obs_dim, total_timesteps):
    rng, env, env_params, init_hstate, train_state = make_states(config, adapter, mdp_interface, obs_dim, total_timesteps)
    # LIMEN splits the envs over local devices; this path assumes one device on both sides.
    assert jax.local_device_count() == 1, "remote_train assumes exactly one local device"
    devices = jax.local_devices()[:1]
    rng = jax.random.split(rng, num=1)
    return rng, env, env_params, replicate(init_hstate, devices), replicate(train_state, devices)


def seed_inputs(config, adapter, mdp_interface, obs_dim, total_timesteps):
    """PC side: inputs for one more seed of an already exported program (the program does not depend
    on the seed; only the initial weights and random key do). `config.training.seed` sets the seed."""
    rng, _, _, init_hstate, train_state = _states(config, adapter, mdp_interface, obs_dim, total_timesteps)
    leaves = jax.tree_util.tree_leaves((jax.random.key_data(rng), train_state, init_hstate))
    return pack([np.asarray(x) for x in leaves]), unreplicate(train_state)


def prepare(config, adapter, mdp_interface, obs_dim, total_timesteps, platforms=("cuda",)):
    """PC side. Returns (program bytes, packed inputs, context needed by finish())."""
    t = time.time()
    rng, env, env_params, init_hstate, train_state = _states(config, adapter, mdp_interface, obs_dim, total_timesteps)
    train_fn = make_train(env, env_params, config, total_timesteps, adapter.compute_success)

    leaves_in, treedef_in = jax.tree_util.tree_flatten((jax.random.key_data(rng), train_state, init_hstate))
    holder = {}

    def flat(*leaves):
        key_data, ts, hstate = jax.tree_util.tree_unflatten(treedef_in, leaves)
        out = train_fn(jax.random.wrap_key_data(key_data), ts, hstate)
        keep = (out["runner_state"][1].params, out["loss_info"])
        out_leaves, holder["treedef_out"] = jax.tree_util.tree_flatten(keep)
        return tuple(out_leaves)

    exported = jex.export(jax.jit(flat), platforms=list(platforms))(*leaves_in)
    blob = exported.serialize()
    inputs = pack([np.asarray(x) for x in leaves_in])
    ctx = {"treedef_out": holder["treedef_out"], "base_train_state": unreplicate(train_state),
           "prepare_s": time.time() - t}
    return blob, inputs, ctx


def pack(arrays):
    buf = io.BytesIO()
    np.savez_compressed(buf, *arrays)
    return buf.getvalue()


def unpack(data):
    with np.load(io.BytesIO(data)) as z:
        return [z[f"arr_{i}"] for i in range(len(z.files))]


def run_exported(blob, packed_inputs_list):
    """GPU side: deserialise and compile once, then train each input set (e.g. one per seed).
    Returns packed outputs per input set, and timings."""
    t = time.time()
    exported = jex.deserialize(bytearray(blob))
    first = unpack(packed_inputs_list[0])
    compiled = jax.jit(exported.call).lower(*first).compile()
    timing = {"compile_s": time.time() - t, "train_s": []}
    results = []
    for i, packed in enumerate(packed_inputs_list):
        inputs = first if i == 0 else unpack(packed)
        t = time.time()
        out = jax.block_until_ready(compiled(*inputs))
        timing["train_s"].append(time.time() - t)
        results.append(pack([np.asarray(o) for o in out]))
    return results, timing


def run_exported_many(jobs):
    """GPU side, one call for several programs (one call per design): compile all of them at
    the same time (threads; measured 144 s one after the other vs. 78 s together), then train each in
    order, exactly as run_exported would. jobs = [(blob, packed_inputs_list), ...]. Returns one
    (results, timing) per job; a job after the first that fails returns (None, {"error": ...}) instead,
    so a problem in an extra program never fails the first one."""
    import threading
    t0 = time.time()
    compiled, errors, timings = {}, {}, [{"train_s": []} for _ in jobs]

    def build(i, blob, packed_list):
        t = time.time()
        try:
            compiled[i] = jax.jit(jex.deserialize(bytearray(blob)).call).lower(*unpack(packed_list[0])).compile()
        except Exception as e:  # noqa: BLE001
            errors[i] = e
        timings[i]["compile_s"] = time.time() - t

    threads = [threading.Thread(target=build, args=(i, b, p)) for i, (b, p) in enumerate(jobs)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    compile_wall = time.time() - t0
    out = []
    for i, (_, packed_list) in enumerate(jobs):
        timings[i]["compile_wall_s"] = compile_wall
        try:
            if i in errors:
                raise errors[i]
            results = []
            for packed in packed_list:
                t = time.time()
                o = jax.block_until_ready(compiled[i](*unpack(packed)))
                timings[i]["train_s"].append(time.time() - t)
                results.append(pack([np.asarray(x) for x in o]))
            out.append((results, timings[i]))
        except Exception as e:  # noqa: BLE001
            if i == 0:
                raise
            out.append((None, dict(timings[i], error=f"{type(e).__name__}: {e}"[:500])))
    return out


def finish(packed_outputs, ctx):
    """PC side: rebuild the final train state and training curves that limen.train.run_training has
    before its fitness eval."""
    params_rep, loss_info_rep = jax.tree_util.tree_unflatten(ctx["treedef_out"], unpack(packed_outputs))
    final_train_state = ctx["base_train_state"].replace(params=unreplicate(params_rep))
    return final_train_state, unreplicate(loss_info_rep)
