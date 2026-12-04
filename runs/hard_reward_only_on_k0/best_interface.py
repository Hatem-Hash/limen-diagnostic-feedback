"""
Best MDP Interface — evolved by LIMEN

Task:         Pick up the blue pyramid (transforms to green ball), place near yellow hex.
Success rate: 1%
Obs dim:      347
Generation:   1
Iteration:    30
Mode:         reward_only
"""

import jax
import jax.numpy as jnp

def compute_reward(state, action, next_state):
    # Tile and color constants
    BALL = 3
    PYRAMID = 5
    HEX = 11
    BLUE = 3
    GREEN = 2
    YELLOW = 5

    H = state.grid.shape[0]
    W = state.grid.shape[1]

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    # --- Locate blue pyramid ---
    blue_pyr_mask = (state.grid[:, :, 0] == PYRAMID) & (state.grid[:, :, 1] == BLUE)
    blue_pyr_count = jnp.sum(blue_pyr_mask).astype(jnp.float32)
    blue_pyr_y = jnp.sum(yy * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)
    blue_pyr_x = jnp.sum(xx * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)

    # --- Locate yellow hex (use both states to handle persistence) ---
    yellow_hex_mask = (state.grid[:, :, 0] == HEX) & (state.grid[:, :, 1] == YELLOW)
    yellow_hex_count = jnp.sum(yellow_hex_mask).astype(jnp.float32)
    yellow_hex_y = jnp.sum(yy * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)
    yellow_hex_x = jnp.sum(xx * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)

    # Also check next_state for yellow hex position (it persists)
    yellow_hex_mask_next = (next_state.grid[:, :, 0] == HEX) & (next_state.grid[:, :, 1] == YELLOW)
    yellow_hex_count_next = jnp.sum(yellow_hex_mask_next).astype(jnp.float32)
    yellow_hex_y_next = jnp.sum(yy * yellow_hex_mask_next).astype(jnp.float32) / jnp.maximum(yellow_hex_count_next, 1.0)
    yellow_hex_x_next = jnp.sum(xx * yellow_hex_mask_next).astype(jnp.float32) / jnp.maximum(yellow_hex_count_next, 1.0)

    # Use next_state hex position as the reference (more reliable)
    ref_hex_y = yellow_hex_y_next
    ref_hex_x = yellow_hex_x_next
    ref_hex_count = yellow_hex_count_next

    # --- Agent positions ---
    agent_y = state.agent.position[0].astype(jnp.float32)
    agent_x = state.agent.position[1].astype(jnp.float32)
    next_agent_y = next_state.agent.position[0].astype(jnp.float32)
    next_agent_x = next_state.agent.position[1].astype(jnp.float32)

    # --- Pocket states ---
    prev_pocket_tile = state.agent.pocket[0]
    prev_pocket_color = state.agent.pocket[1]
    next_pocket_tile = next_state.agent.pocket[0]
    next_pocket_color = next_state.agent.pocket[1]

    # Holding green ball (transformed blue pyramid)
    holding_green_ball = (next_pocket_tile == BALL) & (next_pocket_color == GREEN)
    prev_holding_green_ball = (prev_pocket_tile == BALL) & (prev_pocket_color == GREEN)

    # Just picked up green ball (transition from not holding to holding)
    just_picked_up_green = (~prev_holding_green_ball) & holding_green_ball

    # Just placed down (was holding green ball, now pocket empty)
    just_placed = prev_holding_green_ball & (next_pocket_tile == 0)

    # --- Check if green ball is placed near yellow hex (success) ---
    green_ball_mask_next = (next_state.grid[:, :, 0] == BALL) & (next_state.grid[:, :, 1] == GREEN)
    green_ball_count_next = jnp.sum(green_ball_mask_next).astype(jnp.float32)
    green_ball_y_next = jnp.sum(yy * green_ball_mask_next).astype(jnp.float32) / jnp.maximum(green_ball_count_next, 1.0)
    green_ball_x_next = jnp.sum(xx * green_ball_mask_next).astype(jnp.float32) / jnp.maximum(green_ball_count_next, 1.0)

    dist_ball_to_hex = jnp.abs(green_ball_y_next - ref_hex_y) + jnp.abs(green_ball_x_next - ref_hex_x)
    ball_near_hex = (green_ball_count_next > 0.5) & (dist_ball_to_hex <= 2.0) & (ref_hex_count > 0.5)

    # Success: placed green ball near hex
    success = just_placed & ball_near_hex

    # --- Phase 1: Navigate to blue pyramid (not holding green ball) ---
    dist_to_pyramid = jnp.abs(agent_y - blue_pyr_y) + jnp.abs(agent_x - blue_pyr_x)
    next_dist_to_pyramid = jnp.abs(next_agent_y - blue_pyr_y) + jnp.abs(next_agent_x - blue_pyr_x)
    progress_to_pyramid = (dist_to_pyramid - next_dist_to_pyramid) / jnp.maximum(jnp.float32(H + W), 1.0)

    # --- Phase 2: Navigate toward yellow hex while holding green ball ---
    dist_to_hex = jnp.abs(agent_y - ref_hex_y) + jnp.abs(agent_x - ref_hex_x)
    next_dist_to_hex = jnp.abs(next_agent_y - ref_hex_y) + jnp.abs(next_agent_x - ref_hex_x)
    progress_to_hex = (dist_to_hex - next_dist_to_hex) / jnp.maximum(jnp.float32(H + W), 1.0)

    # --- Reward components ---

    # Phase 1 shaping: move toward pyramid only when not holding green ball
    phase1_shaping = jnp.where(
        (~prev_holding_green_ball) & (blue_pyr_count > 0.5),
        progress_to_pyramid * 0.5,
        jnp.float32(0.0)
    )

    # ONE-TIME pickup bonus: only fires once (when just picked up)
    # To prevent re-pickup farming, we give a larger one-time bonus
    pickup_bonus = jnp.where(just_picked_up_green, jnp.float32(2.0), jnp.float32(0.0))

    # Phase 2 shaping: move toward hex only when holding green ball
    phase2_shaping = jnp.where(
        holding_green_ball & (ref_hex_count > 0.5),
        progress_to_hex * 1.0,
        jnp.float32(0.0)
    )

    # Success bonus (large)
    success_bonus = jnp.where(success, jnp.float32(10.0), jnp.float32(0.0))

    # Penalty for picking up wrong objects (not green ball)
    # Picking up anything that's not the green ball when not holding green ball
    just_picked_up_something = (prev_pocket_tile == 0) & (next_pocket_tile != 0)
    picked_up_wrong = just_picked_up_something & (~just_picked_up_green)
    wrong_pickup_penalty = jnp.where(picked_up_wrong, jnp.float32(-0.5), jnp.float32(0.0))

    # Small step penalty for efficiency
    step_penalty = jnp.float32(-0.002)

    total_reward = (phase1_shaping + pickup_bonus + phase2_shaping +
                    success_bonus + wrong_pickup_penalty + step_penalty)

    return total_reward.astype(jnp.float32)
