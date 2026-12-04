"""
Best MDP Interface — evolved by LIMEN

Task:         Pick up the blue pyramid (transforms to green ball), place near yellow hex.
Success rate: 0%
Obs dim:      347
Generation:   0
Iteration:    30
Mode:         reward_only
"""

import jax
import jax.numpy as jnp

def compute_reward(state, action, next_state):
    # Tile and color constants
    PYRAMID = 5
    BALL = 3
    HEX = 11
    BLUE = 3
    GREEN = 2
    YELLOW = 5
    FLOOR = 1

    H = next_state.grid.shape[0]
    W = next_state.grid.shape[1]

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    agent_y = next_state.agent.position[0].astype(jnp.float32)
    agent_x = next_state.agent.position[1].astype(jnp.float32)

    # --- Find blue pyramid in next_state ---
    blue_pyramid_mask = (next_state.grid[:, :, 0] == PYRAMID) & (next_state.grid[:, :, 1] == BLUE)
    blue_pyramid_count = jnp.sum(blue_pyramid_mask).astype(jnp.float32)
    bp_y = jnp.sum(yy * blue_pyramid_mask).astype(jnp.float32) / jnp.maximum(blue_pyramid_count, 1.0)
    bp_x = jnp.sum(xx * blue_pyramid_mask).astype(jnp.float32) / jnp.maximum(blue_pyramid_count, 1.0)

    # --- Find yellow hex in next_state ---
    yellow_hex_mask = (next_state.grid[:, :, 0] == HEX) & (next_state.grid[:, :, 1] == YELLOW)
    yellow_hex_count = jnp.sum(yellow_hex_mask).astype(jnp.float32)
    yh_y = jnp.sum(yy * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)
    yh_x = jnp.sum(xx * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)

    # --- Agent pocket state ---
    # Holding green ball = task item was picked up (blue pyramid transforms to green ball)
    holding_green_ball = (next_state.agent.pocket[0] == BALL) & (next_state.agent.pocket[1] == GREEN)
    holding_green_ball_f = holding_green_ball.astype(jnp.float32)

    # Was holding green ball before action?
    prev_holding_green_ball = (state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)

    # Just picked up (transition: not holding -> holding green ball)
    just_picked_up = (~prev_holding_green_ball) & holding_green_ball
    just_picked_up_f = just_picked_up.astype(jnp.float32)

    # --- Phase 1: Approach blue pyramid (only when not holding it) ---
    dist_to_pyramid = jnp.abs(agent_y - bp_y) + jnp.abs(agent_x - bp_x)
    # Normalize by grid size
    max_dist = jnp.float32(H + W)
    norm_dist_pyramid = dist_to_pyramid / max_dist

    # Previous agent position for progress
    prev_agent_y = state.agent.position[0].astype(jnp.float32)
    prev_agent_x = state.agent.position[1].astype(jnp.float32)
    prev_dist_to_pyramid = jnp.abs(prev_agent_y - bp_y) + jnp.abs(prev_agent_x - bp_x)
    approach_pyramid_progress = (prev_dist_to_pyramid - dist_to_pyramid) / max_dist

    # --- Phase 2: After pickup, approach yellow hex ---
    dist_to_hex = jnp.abs(agent_y - yh_y) + jnp.abs(agent_x - yh_x)
    norm_dist_hex = dist_to_hex / max_dist

    prev_dist_to_hex = jnp.abs(prev_agent_y - yh_y) + jnp.abs(prev_agent_x - yh_x)
    approach_hex_progress = (prev_dist_to_hex - dist_to_hex) / max_dist

    # --- Phase 3: Place green ball near yellow hex ---
    # Check if green ball was placed on grid (pocket was holding, now empty) near hex
    # Look for green ball on the grid in next_state
    green_ball_on_grid_mask = (next_state.grid[:, :, 0] == BALL) & (next_state.grid[:, :, 1] == GREEN)
    green_ball_on_grid_count = jnp.sum(green_ball_on_grid_mask).astype(jnp.float32)
    gb_y = jnp.sum(yy * green_ball_on_grid_mask).astype(jnp.float32) / jnp.maximum(green_ball_on_grid_count, 1.0)
    gb_x = jnp.sum(xx * green_ball_on_grid_mask).astype(jnp.float32) / jnp.maximum(green_ball_on_grid_count, 1.0)

    # Distance from placed green ball to yellow hex
    dist_ball_to_hex = jnp.abs(gb_y - yh_y) + jnp.abs(gb_x - yh_x)

    # Ball was placed (previously holding, now not, and action was PUTDOWN=4)
    just_placed = prev_holding_green_ball & (~holding_green_ball)
    just_placed_f = just_placed.astype(jnp.float32)

    # Success: green ball placed within 2 tiles of yellow hex
    ball_near_hex = (green_ball_on_grid_count > 0.0) & (dist_ball_to_hex <= 2.0)
    ball_near_hex_f = ball_near_hex.astype(jnp.float32)

    # Very close (adjacent)
    ball_adjacent_hex = (green_ball_on_grid_count > 0.0) & (dist_ball_to_hex <= 1.0)
    ball_adjacent_hex_f = ball_adjacent_hex.astype(jnp.float32)

    # --- Compose reward ---
    # Phase 1 reward: approach pyramid when not holding green ball
    phase1_reward = jnp.where(
        ~holding_green_ball,
        approach_pyramid_progress * 0.3,
        jnp.float32(0.0)
    )

    # Milestone: picking up the pyramid
    pickup_bonus = just_picked_up_f * 1.0

    # Phase 2 reward: approach hex when holding green ball
    phase2_reward = jnp.where(
        holding_green_ball,
        approach_hex_progress * 0.3,
        jnp.float32(0.0)
    )

    # Phase 3 reward: placing green ball near hex
    # Bonus for placing near hex
    place_near_hex_bonus = just_placed_f * jnp.where(
        ball_near_hex,
        jnp.float32(2.0),
        jnp.float32(-0.1)  # small penalty for placing far from hex
    )

    # Success bonus: ball is near hex (persistent signal)
    success_bonus = ball_near_hex_f * 2.0
    adjacent_bonus = ball_adjacent_hex_f * 1.0

    reward = (
        phase1_reward
        + pickup_bonus
        + phase2_reward
        + place_near_hex_bonus
        + success_bonus
        + adjacent_bonus
    )

    return reward.astype(jnp.float32)
