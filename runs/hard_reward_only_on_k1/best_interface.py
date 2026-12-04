"""
Best MDP Interface — evolved by LIMEN

Task:         Pick up the blue pyramid (transforms to green ball), place near yellow hex.
Success rate: 3%
Obs dim:      347
Generation:   1
Iteration:    30
Mode:         reward_only
"""

import jax
import jax.numpy as jnp

def compute_reward(state, action, next_state):
    H, W = state.grid.shape[:2]
    
    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')
    
    # Tile IDs
    BALL = 3
    PYRAMID = 5
    HEX = 11
    
    # Color IDs
    GREEN = 2
    BLUE = 3
    YELLOW = 5
    
    # Agent positions
    agent_pos = next_state.agent.position.astype(jnp.float32)
    prev_pos = state.agent.position.astype(jnp.float32)
    
    # --- Find blue pyramid in BOTH states ---
    blue_pyramid_mask = (state.grid[:, :, 0] == PYRAMID) & (state.grid[:, :, 1] == BLUE)
    blue_pyramid_count = jnp.sum(blue_pyramid_mask).astype(jnp.float32)
    blue_pyramid_y = jnp.sum(yy * blue_pyramid_mask).astype(jnp.float32) / jnp.maximum(blue_pyramid_count, 1.0)
    blue_pyramid_x = jnp.sum(xx * blue_pyramid_mask).astype(jnp.float32) / jnp.maximum(blue_pyramid_count, 1.0)
    
    next_blue_pyramid_mask = (next_state.grid[:, :, 0] == PYRAMID) & (next_state.grid[:, :, 1] == BLUE)
    next_blue_pyramid_count = jnp.sum(next_blue_pyramid_mask).astype(jnp.float32)
    
    # --- Find yellow hex in both states ---
    yellow_hex_mask = (state.grid[:, :, 0] == HEX) & (state.grid[:, :, 1] == YELLOW)
    next_yellow_hex_mask = (next_state.grid[:, :, 0] == HEX) & (next_state.grid[:, :, 1] == YELLOW)
    
    yellow_hex_count = jnp.sum(yellow_hex_mask).astype(jnp.float32)
    next_yellow_hex_count = jnp.sum(next_yellow_hex_mask).astype(jnp.float32)
    
    hex_count = jnp.maximum(yellow_hex_count, next_yellow_hex_count)
    combined_hex_mask = yellow_hex_mask | next_yellow_hex_mask
    
    yellow_hex_y = jnp.sum(yy * combined_hex_mask).astype(jnp.float32) / jnp.maximum(hex_count, 1.0)
    yellow_hex_x = jnp.sum(xx * combined_hex_mask).astype(jnp.float32) / jnp.maximum(hex_count, 1.0)
    
    # --- Pocket states ---
    prev_holding_green_ball = (state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)
    next_holding_green_ball = (next_state.agent.pocket[0] == BALL) & (next_state.agent.pocket[1] == GREEN)
    prev_pocket_empty = (state.agent.pocket[0] == 0)
    next_pocket_empty = (next_state.agent.pocket[0] == 0)
    prev_holding_something = ~prev_pocket_empty
    next_holding_something = ~next_pocket_empty
    
    # Blue pyramid exists in state (not yet picked up)
    blue_pyramid_exists = blue_pyramid_count > 0.0
    
    # ========== PHASE 1: Approach and pick up the blue pyramid ==========
    # Only active when pyramid is still on grid AND not holding green ball
    in_phase1 = blue_pyramid_exists & (~prev_holding_green_ball)
    
    dist_to_pyramid_prev = (jnp.abs(prev_pos[0] - blue_pyramid_y) + 
                            jnp.abs(prev_pos[1] - blue_pyramid_x))
    dist_to_pyramid_next = (jnp.abs(agent_pos[0] - blue_pyramid_y) + 
                            jnp.abs(agent_pos[1] - blue_pyramid_x))
    
    # Dense shaping: reward getting closer to the pyramid
    approach_pyramid_reward = jnp.where(
        in_phase1,
        (dist_to_pyramid_prev - dist_to_pyramid_next) * 0.5,
        0.0
    )
    
    # ========== MILESTONE: Picked up blue pyramid (one-time bonus) ==========
    # Detect: pyramid existed before, disappeared now, and now holding green ball
    # This is truly one-time since the pyramid is consumed
    pyramid_just_picked = (
        blue_pyramid_exists & 
        (next_blue_pyramid_count == 0.0) & 
        next_holding_green_ball
    )
    pickup_bonus = jnp.where(pyramid_just_picked, 3.0, 0.0)
    
    # ========== PHASE 2: Carry green ball toward yellow hex ==========
    # Only active while holding green ball in BOTH states (not on pickup/drop step)
    in_phase2 = prev_holding_green_ball & next_holding_green_ball
    
    dist_to_hex_prev = (jnp.abs(prev_pos[0] - yellow_hex_y) + 
                        jnp.abs(prev_pos[1] - yellow_hex_x))
    dist_to_hex_next = (jnp.abs(agent_pos[0] - yellow_hex_y) + 
                        jnp.abs(agent_pos[1] - yellow_hex_x))
    
    # Dense shaping: reward getting closer to the hex while holding green ball
    approach_hex_reward = jnp.where(
        in_phase2,
        (dist_to_hex_prev - dist_to_hex_next) * 0.5,
        0.0
    )
    
    # ========== SUCCESS: Place green ball near yellow hex ==========
    # Must: was holding green ball -> now pocket empty (putdown)
    # AND the placed green ball is near yellow hex
    placed_green_ball = prev_holding_green_ball & next_pocket_empty
    
    # Find green ball in next state
    next_green_ball_mask = (next_state.grid[:, :, 0] == BALL) & (next_state.grid[:, :, 1] == GREEN)
    next_green_ball_count = jnp.sum(next_green_ball_mask).astype(jnp.float32)
    next_green_ball_y = jnp.sum(yy * next_green_ball_mask).astype(jnp.float32) / jnp.maximum(next_green_ball_count, 1.0)
    next_green_ball_x = jnp.sum(xx * next_green_ball_mask).astype(jnp.float32) / jnp.maximum(next_green_ball_count, 1.0)
    
    # Distance between placed green ball and yellow hex
    ball_to_hex_dist = (jnp.abs(next_green_ball_y - yellow_hex_y) + 
                        jnp.abs(next_green_ball_x - yellow_hex_x))
    
    # Near = within 2 tiles (Manhattan distance)
    placed_near_hex = ball_to_hex_dist <= 2.0
    
    success_reward = jnp.where(
        placed_green_ball & placed_near_hex & (next_green_ball_count > 0.0) & (hex_count > 0.0),
        10.0,
        0.0
    )
    
    # ========== PENALTIES ==========
    # Penalty for dropping green ball NOT near hex (penalize bad placement)
    bad_drop = jnp.where(
        placed_green_ball & (~placed_near_hex) & (next_green_ball_count > 0.0) & (hex_count > 0.0),
        -2.0,
        0.0
    )
    
    # Penalty for picking up wrong object (distractor)
    # Wrong pickup = was empty, now holding something that is NOT green ball
    wrong_pickup = jnp.where(
        prev_pocket_empty & next_holding_something & (~next_holding_green_ball),
        -2.0,
        0.0
    )
    
    # Penalty for holding wrong object (discourages staying with wrong object)
    # But NOT for holding green ball
    holding_wrong_penalty = jnp.where(
        prev_holding_something & (~prev_holding_green_ball),
        -0.05,
        0.0
    )
    
    # Small step penalty (very small, just to encourage efficiency)
    step_penalty = -0.001
    
    total_reward = (approach_pyramid_reward + 
                    pickup_bonus + 
                    approach_hex_reward + 
                    success_reward +
                    bad_drop +
                    wrong_pickup +
                    holding_wrong_penalty +
                    step_penalty)
    
    return total_reward.astype(jnp.float32)
