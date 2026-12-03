"""Behaviour-recording rollout for XLand-MiniGrid TileNear tasks.

After a policy is trained, play `episodes` games with it (stochastic actions, as in LIMEN's
fitness evaluation) on the training horizon, and record per step: action, generated reward,
pocket before/after, whether the agent holds the goal object while facing a cell next to the
target, policy entropy, and termination. Summary statistics are returned as plain floats.

Goal and rule tiles are read from the environment state, so nothing is task-specific:
  goal_encoding = [4, a_tile, a_colour, b_tile, b_colour]   (TileNearGoal: put a next to b)
  rule row      = [1, src_tile, src_colour, prod_tile, prod_colour, ...]  (AgentHoldRule)
"""

from __future__ import annotations

import math
from typing import Any, Dict

import jax
import jax.numpy as jnp
import numpy as np

from limen.adapters.xminigrid import MDPInterfaceWrapper

DIRECTIONS = jnp.array([[-1, 0], [0, 1], [1, 0], [0, -1]], dtype=jnp.int32)
ACTION_NAMES = ["forward", "turn_right", "turn_left", "pickup", "putdown", "toggle"]


def _same(a, b):
    return jnp.all(a == b, axis=-1)


def _facing_target_neighbour(state, tile_b):
    """True if the cell in front of the agent is next to (4-neighbour) a tile_b cell."""
    h, w = state.grid.shape[0], state.grid.shape[1]
    pos = state.agent.position.astype(jnp.int32)
    front = pos + DIRECTIONS[state.agent.direction.astype(jnp.int32)]
    nb = front[None, :] + DIRECTIONS
    ny = jnp.clip(nb[:, 0], 0, h - 1)
    nx = jnp.clip(nb[:, 1], 0, w - 1)
    tiles = state.grid[ny, nx]
    return jnp.any(_same(tiles, tile_b))


def record(adapter, interface, train_state, config, key, episodes: int) -> Dict[str, np.ndarray]:
    """Run the recording rollout and return per-step arrays of shape (episodes, T)."""
    tc = config.training
    base_env, env_params = adapter._make_base_env()
    env = MDPInterfaceWrapper(base_env, interface.get_observation, interface.compute_reward)
    horizon = int(env_params.max_steps)
    init_h = jnp.zeros((1, tc.rnn_num_layers, tc.rnn_hidden_dim),
                       dtype=jnp.bfloat16 if tc.enable_bf16 else None)

    def one_episode(k):
        k, rk = jax.random.split(k)
        ts = env.reset(env_params, rk)
        tile_a = ts.state.goal_encoding[1:3]
        tile_b = ts.state.goal_encoding[3:5]

        def step(carry, _):
            k, ts, prev_a, prev_r, h, alive = carry
            k, sk = jax.random.split(k)
            dist, _, h = train_state.apply_fn(
                train_state.params,
                {"obs": ts.observation[None, None, ...],
                 "prev_action": prev_a[None, None, ...],
                 "prev_reward": prev_r[None, None, ...]},
                h,
            )
            a = dist.sample(seed=sk).squeeze()
            ent = dist.entropy().squeeze()
            before = ts.state
            holding_a = _same(before.agent.pocket, tile_a)
            placing = holding_a & _facing_target_neighbour(before, tile_b)
            nts = env.step(env_params, ts, a)
            last = nts.last()
            terminated = last & (nts.discount == 0)
            rec = {
                "alive": alive,
                "action": a.astype(jnp.int32),
                "reward": jnp.asarray(nts.reward, jnp.float32),
                "pocket_before": before.agent.pocket.astype(jnp.int32),
                "pocket_after": nts.state.agent.pocket.astype(jnp.int32),
                "placing": placing,
                "entropy": ent.astype(jnp.float32),
                "terminated": terminated & alive,
            }
            carry = (k, nts, a, nts.reward, h, alive & ~last)
            return carry, rec

        carry = (k, ts, jnp.asarray(0), jnp.asarray(0.0), init_h, jnp.asarray(True))
        _, recs = jax.lax.scan(step, carry, None, length=horizon)
        recs["tile_a"] = tile_a.astype(jnp.int32)
        recs["tile_b"] = tile_b.astype(jnp.int32)
        recs["rules"] = ts.state.rule_encoding.astype(jnp.int32)
        return recs

    keys = jax.random.split(key, episodes)
    out = jax.jit(jax.vmap(one_episode))(keys)
    out = jax.tree_util.tree_map(np.asarray, jax.block_until_ready(out))
    out["horizon"] = horizon
    return out


def summarize(rec: Dict[str, Any], eval_max_steps: int, num_actions: int = 6) -> Dict[str, Any]:
    """Turn recorded arrays into the plain-number behaviour summary used by the rules."""
    alive = rec["alive"].astype(bool)                      # (E, T)
    E, T = alive.shape
    act = rec["action"]
    r = rec["reward"].astype(np.float64)
    pb, pa = rec["pocket_before"], rec["pocket_after"]     # (E, T, 2)
    tile_a = rec["tile_a"][0]
    term = rec["terminated"].astype(bool)

    empty_b = np.all(pb == 0, axis=-1)
    empty_a = np.all(pa == 0, axis=-1)
    pickup = alive & (act == 3) & empty_b & ~empty_a
    drop = alive & (act == 4) & ~empty_b & empty_a
    holds_a = np.all(pa == tile_a, axis=-1)
    target_pickup = pickup & holds_a
    distractor_pickup = pickup & ~holds_a
    placing = alive & rec["placing"].astype(bool)

    success_ep = term.any(axis=1)
    term_idx = np.where(success_ep, term.argmax(axis=1), T)
    success_short_ep = success_ep & (term_idx + 1 < eval_max_steps)  # LIMEN: length < max_steps
    held_ep = (alive & holds_a).any(axis=1)
    placing_ep = placing.any(axis=1)

    event = target_pickup | placing | term
    other = alive & ~event & ~pickup & ~drop
    ret = (r * alive).sum(axis=1)

    def mean_where(x, m):
        return float(x[m].mean()) if m.any() else None

    n_alive = int(alive.sum())
    fail_rows = ~success_ep
    # Net reward a failed episode collects on ordinary steps (wandering, holding, turning).
    # Potential-style shaping roughly cancels out over loops; per-step bonuses do not.
    ordinary_net_fail = (r * (other | drop))[fail_rows].sum(axis=1) if fail_rows.any() else np.zeros(0)
    tile_b = rec["tile_b"][0]
    target_obj_pickup = pickup & np.all(pa == tile_b, axis=-1)

    counts = np.bincount(act[alive].ravel(), minlength=num_actions)[:num_actions]
    ent = rec["entropy"][alive]

    hold_rule_src = None
    for row in rec["rules"][0]:
        if row[0] == 1 and np.all(row[3:5] == tile_a):
            hold_rule_src = row[1:3].tolist()

    return {
        "episodes": E,
        "horizon": int(rec["horizon"]),
        "eval_max_steps": int(eval_max_steps),
        "success_long": float(success_ep.mean()),
        "success_short": float(success_short_ep.mean()),
        "funnel_held_goal_object": float(held_ep.mean()),
        "funnel_placing_position": float(placing_ep.mean()),
        "pickups_per_episode": float(pickup.sum() / E),
        "target_pickups_per_episode": float(target_pickup.sum() / E),
        "drops_per_episode": float(drop.sum() / E),
        "distractor_episode_share": float((distractor_pickup & ~target_obj_pickup).any(axis=1).mean()),
        "wrong_object_target_episode_share": float(target_obj_pickup.any(axis=1).mean()),
        "n_target_pickups": int(target_pickup.sum()),
        "n_successes": int(term.sum()),
        "action_share": {ACTION_NAMES[i]: float(c / max(n_alive, 1)) for i, c in enumerate(counts)},
        "entropy_ratio": float(ent.mean() / math.log(num_actions)) if ent.size else None,
        "reward_nonzero_share": float((np.abs(r[alive]) > 1e-8).mean()) if n_alive else None,
        "reward_step_std": float(r[alive].std()) if n_alive else None,
        "reward_mean_other_step": mean_where(r, other),
        "reward_median_other_step": float(np.median(r[other])) if other.any() else None,
        "reward_mean_target_pickup": mean_where(r, target_pickup),
        "reward_mean_pickup": mean_where(r, alive & pickup),
        "reward_mean_drop": mean_where(r, drop),
        "reward_mean_success_step": mean_where(r, term),
        "return_mean_success": float(ret[success_ep].mean()) if success_ep.any() else None,
        "return_mean_fail": float(ret[fail_rows].mean()) if fail_rows.any() else None,
        "fail_ordinary_net_reward": float(ordinary_net_fail.mean()) if ordinary_net_fail.size else None,
        "reward_max_event_step": float(r[alive & event].max()) if (alive & event).any() else None,
        "goal_object": tile_a.tolist(),
        "goal_target": rec["tile_b"][0].tolist(),
        "hold_rule_source": hold_rule_src,
    }


def average(summaries):
    """Average numeric fields across seeds (None-safe); keep per-seed list. Seeds whose recording
    failed are left out of the average (and counted); if all failed, an error summary is returned."""
    ok = [s for s in summaries if "recording_error" not in s]
    if not ok:
        return {"per_seed": summaries, "recording_error": summaries[0].get("recording_error", "all seeds failed")}
    out: Dict[str, Any] = {"per_seed": summaries, "recording_errors": len(summaries) - len(ok)}
    summaries = ok
    keys = summaries[0].keys()
    for k in keys:
        vals = [s[k] for s in summaries]
        if all(isinstance(v, (int, float)) and v is not None for v in vals):
            out[k] = float(sum(vals) / len(vals))
        elif all(isinstance(v, dict) for v in vals):
            out[k] = {kk: float(sum(v[kk] for v in vals) / len(vals)) for kk in vals[0]}
        else:
            nums = [v for v in vals if isinstance(v, (int, float))]
            out[k] = float(sum(nums) / len(nums)) if nums else vals[0]
    return out
