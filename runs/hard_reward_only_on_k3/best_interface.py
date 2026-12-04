"""
Best MDP Interface — evolved by LIMEN

Task:         Pick up the blue pyramid (transforms to green ball), place near yellow hex.
Success rate: 21%
Obs dim:      347
Generation:   4
Iteration:    30
Mode:         reward_only
"""

import jax
import jax.numpy as jnp


def compute_reward(state, action, next_state):
    PYRAMID = 5
    BALL = 3
    HEX = 11
    BLUE = 3
    GREEN = 2
    YELLOW = 5
    PUTDOWN = 4

    H = next_state.grid.shape[0]
    W = next_state.grid.shape[1]

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    # ---- Locate blue pyramid (from state before action) ----
    blue_pyr_mask = (state.grid[:, :, 0] == PYRAMID) & (state.grid[:, :, 1] == BLUE)
    blue_pyr_count = jnp.sum(blue_pyr_mask).astype(jnp.float32)
    blue_pyr_y = jnp.sum(yy * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)
    blue_pyr_x = jnp.sum(xx * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)

    # ---- Locate yellow hex (from both states) ----
    yellow_hex_mask_s = (state.grid[:, :, 0] == HEX) & (state.grid[:, :, 1] == YELLOW)
    yellow_hex_count_s = jnp.sum(yellow_hex_mask_s).astype(jnp.float32)
    yellow_hex_y_s = jnp.sum(yy * yellow_hex_mask_s).astype(jnp.float32) / jnp.maximum(yellow_hex_count_s, 1.0)
    yellow_hex_x_s = jnp.sum(xx * yellow_hex_mask_s).astype(jnp.float32) / jnp.maximum(yellow_hex_count_s, 1.0)

    yellow_hex_mask_ns = (next_state.grid[:, :, 0] == HEX) & (next_state.grid[:, :, 1] == YELLOW)
    yellow_hex_count_ns = jnp.sum(yellow_hex_mask_ns).astype(jnp.float32)
    yellow_hex_y_ns = jnp.sum(yy * yellow_hex_mask_ns).astype(jnp.float32) / jnp.maximum(yellow_hex_count_ns, 1.0)
    yellow_hex_x_ns = jnp.sum(xx * yellow_hex_mask_ns).astype(jnp.float32) / jnp.maximum(yellow_hex_count_ns, 1.0)

    # ---- Agent positions ----
    agent_y = next_state.agent.position[0].astype(jnp.float32)
    agent_x = next_state.agent.position[1].astype(jnp.float32)
    prev_agent_y = state.agent.position[0].astype(jnp.float32)
    prev_agent_x = state.agent.position[1].astype(jnp.float32)

    # ---- Pocket states ----
    holding_green_ball = (next_state.agent.pocket[0] == BALL) & (next_state.agent.pocket[1] == GREEN)
    was_holding_green_ball = (state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)
    pocket_empty_next = (next_state.agent.pocket[0] == 0)
    pocket_empty_prev = (state.agent.pocket[0] == 0)

    # ---- Green ball placed on grid ----
    green_ball_mask_ns = (next_state.grid[:, :, 0] == BALL) & (next_state.grid[:, :, 1] == GREEN)
    green_ball_count = jnp.sum(green_ball_mask_ns).astype(jnp.float32)
    green_ball_y = jnp.sum(yy * green_ball_mask_ns).astype(jnp.float32) / jnp.maximum(green_ball_count, 1.0)
    green_ball_x = jnp.sum(xx * green_ball_mask_ns).astype(jnp.float32) / jnp.maximum(green_ball_count, 1.0)

    # ---- Distractor detection ----
    holding_anything_next = (next_state.agent.pocket[0] != 0)
    holding_wrong = holding_anything_next & ~holding_green_ball
    just_picked_wrong = pocket_empty_prev & holding_wrong

    # ================================================================
    # SUCCESS REWARD — dominant signal
    # ================================================================
    just_placed = was_holding_green_ball & pocket_empty_next & (green_ball_count > 0)
    dist_ball_to_hex = jnp.abs(green_ball_y - yellow_hex_y_ns) + jnp.abs(green_ball_x - yellow_hex_x_ns)
    placed_near_hex = just_placed & (dist_ball_to_hex <= 1.5)

    success_reward = jax.lax.select(placed_near_hex, jnp.float32(200.0), jnp.float32(0.0))

    # ================================================================
    # DISTANCES for shaping
    # ================================================================
    dist_prev_to_pyr = jnp.abs(prev_agent_y - blue_pyr_y) + jnp.abs(prev_agent_x - blue_pyr_x)
    dist_next_to_pyr = jnp.abs(agent_y - blue_pyr_y) + jnp.abs(agent_x - blue_pyr_x)

    dist_prev_to_hex = jnp.abs(prev_agent_y - yellow_hex_y_s) + jnp.abs(prev_agent_x - yellow_hex_x_s)
    dist_next_to_hex = jnp.abs(agent_y - yellow_hex_y_ns) + jnp.abs(agent_x - yellow_hex_x_ns)

    # ================================================================
    # PHASE 1 SHAPING: approach blue pyramid (not holding green ball)
    # ================================================================
    phase1_active = ~was_holding_green_ball & ~holding_green_ball & (blue_pyr_count > 0)
    phase1_shaping = jax.lax.select(
        phase1_active,
        (dist_prev_to_pyr - dist_next_to_pyr) * 1.5,
        jnp.float32(0.0)
    )

    # ================================================================
    # PICKUP MILESTONE: one-time bonus for picking up the green ball
    # Non-farmable: drop penalty (-15) > pickup bonus (10)
    # ================================================================
    just_picked_green = pocket_empty_prev & holding_green_ball
    pickup_bonus = jax.lax.select(just_picked_green, jnp.float32(10.0), jnp.float32(0.0))

    # ================================================================
    # PHASE 2 SHAPING: approach yellow hex while holding green ball
    # Stronger weight to make completion the dominant objective
    # ================================================================
    phase2_active = was_holding_green_ball & holding_green_ball
    phase2_shaping = jax.lax.select(
        phase2_active,
        (dist_prev_to_hex - dist_next_to_hex) * 2.0,
        jnp.float32(0.0)
    )

    # ================================================================
    # ADJACENCY BONUS: reward for being next to hex while holding green ball
    # Encourages getting into position to place
    # ================================================================
    adjacent_to_hex_next = holding_green_ball & (dist_next_to_hex <= 1.5)
    adjacent_to_hex_prev = was_holding_green_ball & (dist_prev_to_hex <= 1.5)
    just_became_adjacent = adjacent_to_hex_next & ~adjacent_to_hex_prev
    adjacency_bonus = jax.lax.select(just_became_adjacent, jnp.float32(10.0), jnp.float32(0.0))

    # ================================================================
    # PUTDOWN BONUS: reward PUTDOWN action when adjacent to hex
    # This directly addresses the agent's failure to execute the final step
    # Only fires when putdown actually places ball near hex (= success)
    # ================================================================
    is_putdown = (action == PUTDOWN)
    putdown_near_bonus = jax.lax.select(
        is_putdown & placed_near_hex,
        jnp.float32(50.0),
        jnp.float32(0.0)
    )

    # ================================================================
    # PENALTIES — prevent farming and wrong behavior
    # ================================================================
    # Drop not near hex: -15 > pickup_bonus(10) => net -5 per cycle
    dropped_not_near = was_holding_green_ball & pocket_empty_next & ~placed_near_hex
    drop_penalty = jax.lax.select(dropped_not_near, jnp.float32(-15.0), jnp.float32(0.0))

    # Penalty for picking up wrong object
    wrong_pickup_penalty = jax.lax.select(just_picked_wrong, jnp.float32(-8.0), jnp.float32(0.0))

    # Per-step penalty for holding wrong object
    holding_wrong_step = jax.lax.select(holding_wrong, jnp.float32(-0.2), jnp.float32(0.0))

    # Small step penalty for efficiency
    step_penalty = jnp.float32(-0.01)

    total = (
        success_reward
        + phase1_shaping
        + pickup_bonus
        + phase2_shaping
        + adjacency_bonus
        + putdown_near_bonus
        + drop_penalty
        + wrong_pickup_penalty
        + holding_wrong_step
        + step_penalty
    ).astype(jnp.float32)

    return total
