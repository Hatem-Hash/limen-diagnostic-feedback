"""Per-episode copies of LIMEN's 50-game fitness evaluation (`limen.train._run_success_eval`).

Same env, same seed (training seed + 99999), same rollout, same success test; it returns the per-game
success flags (plus length and return) instead of only the rate. `weights_as_input=True` passes the trained weights into the
compiled program as an input instead of baking them in, so JAX's compile cache can reuse it across
seeds. Whether that changes any game outcome is exactly what the comparison checks.
"""

import jax
import jax.numpy as jnp
import numpy as np

from limen.train_utils import rollout


def fitness_episodes(config, adapter, mdp_interface, train_state, weights_as_input=False, num_episodes=None):
    tc = config.training
    num_episodes = num_episodes or tc.eval_episodes_for_fitness
    env, env_params = adapter.make_eval_env(
        mdp_interface.get_observation, mdp_interface.compute_reward, max_steps=tc.eval_max_steps,
    )
    eval_rngs = jax.random.split(jax.random.key(tc.seed + 99999), num_episodes)
    init_hstate = jnp.zeros((1, tc.rnn_num_layers, tc.rnn_hidden_dim), dtype=jnp.bfloat16 if tc.enable_bf16 else None)

    if weights_as_input:
        @jax.jit
        def _eval_batch(rngs, ts):
            return jax.vmap(rollout, in_axes=(0, None, None, None, None, None))(rngs, env, env_params, ts, init_hstate, 1)
        stats = jax.block_until_ready(_eval_batch(eval_rngs, train_state))
    else:
        @jax.jit
        def _eval_batch(rngs):
            return jax.vmap(rollout, in_axes=(0, None, None, None, None, None))(rngs, env, env_params, train_state, init_hstate, 1)
        stats = jax.block_until_ready(_eval_batch(eval_rngs))
    return {"success": [int(x) for x in np.asarray(adapter.compute_success(stats, env_params))],
            "length": [int(x) for x in np.asarray(stats.length)],
            "return": [round(float(x), 5) for x in np.asarray(stats.reward)]}
