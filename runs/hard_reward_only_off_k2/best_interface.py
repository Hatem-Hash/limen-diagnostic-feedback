"""
Best MDP Interface — evolved by LIMEN

Task:         Pick up the blue pyramid (transforms to green ball), place near yellow hex.
Success rate: 10%
Obs dim:      347
Generation:   1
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

    H = state.grid.shape[0]
    W = state.grid.shape[1]

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    H_f = jnp.float32(H)
    W_f = jnp.float32(W)
    max_dist = H_f + W_f

    # -----------------------------------------------------------------------
    # Locate yellow hex (robust: check both states)
    # -----------------------------------------------------------------------
    yellow_hex_mask_s = (state.grid[:, :, 0] == HEX) & (state.grid[:, :, 1] == YELLOW)
    yellow_hex_count_s = jnp.sum(yellow_hex_mask_s)
    yellow_hex_y_s = jnp.sum(yy * yellow_hex_mask_s).astype(jnp.float32) / jnp.maximum(yellow_hex_count_s.astype(jnp.float32), 1.0)
    yellow_hex_x_s = jnp.sum(xx * yellow_hex_mask_s).astype(jnp.float32) / jnp.maximum(yellow_hex_count_s.astype(jnp.float32), 1.0)

    yellow_hex_mask_ns = (next_state.grid[:, :, 0] == HEX) & (next_state.grid[:, :, 1] == YELLOW)
    yellow_hex_count_ns = jnp.sum(yellow_hex_mask_ns)
    yellow_hex_y_ns = jnp.sum(yy * yellow_hex_mask_ns).astype(jnp.float32) / jnp.maximum(yellow_hex_count_ns.astype(jnp.float32), 1.0)
    yellow_hex_x_ns = jnp.sum(xx * yellow_hex_mask_ns).astype(jnp.float32) / jnp.maximum(yellow_hex_count_ns.astype(jnp.float32), 1.0)

    hex_y = jnp.where(yellow_hex_count_s > 0, yellow_hex_y_s, yellow_hex_y_ns)
    hex_x = jnp.where(yellow_hex_count_s > 0, yellow_hex_x_s, yellow_hex_x_ns)

    # -----------------------------------------------------------------------
    # Locate blue pyramid (robust: check both states)
    # -----------------------------------------------------------------------
    blue_pyr_mask_s = (state.grid[:, :, 0] == PYRAMID) & (state.grid[:, :, 1] == BLUE)
    blue_pyr_count_s = jnp.sum(blue_pyr_mask_s)
    blue_pyr_y_s = jnp.sum(yy * blue_pyr_mask_s).astype(jnp.float32) / jnp.maximum(blue_pyr_count_s.astype(jnp.float32), 1.0)
    blue_pyr_x_s = jnp.sum(xx * blue_pyr_mask_s).astype(jnp.float32) / jnp.maximum(blue_pyr_count_s.astype(jnp.float32), 1.0)

    blue_pyr_mask_ns = (next_state.grid[:, :, 0] == PYRAMID) & (next_state.grid[:, :, 1] == BLUE)
    blue_pyr_count_ns = jnp.sum(blue_pyr_mask_ns)
    blue_pyr_y_ns = jnp.sum(yy * blue_pyr_mask_ns).astype(jnp.float32) / jnp.maximum(blue_pyr_count_ns.astype(jnp.float32), 1.0)
    blue_pyr_x_ns = jnp.sum(xx * blue_pyr_mask_ns).astype(jnp.float32) / jnp.maximum(blue_pyr_count_ns.astype(jnp.float32), 1.0)

    pyr_y = jnp.where(blue_pyr_count_s > 0, blue_pyr_y_s, blue_pyr_y_ns)
    pyr_x = jnp.where(blue_pyr_count_s > 0, blue_pyr_x_s, blue_pyr_x_ns)

    # -----------------------------------------------------------------------
    # Agent positions
    # -----------------------------------------------------------------------
    agent_y = next_state.agent.position[0].astype(jnp.float32)
    agent_x = next_state.agent.position[1].astype(jnp.float32)
    prev_agent_y = state.agent.position[0].astype(jnp.float32)
    prev_agent_x = state.agent.position[1].astype(jnp.float32)

    # -----------------------------------------------------------------------
    # Front tile (in current state, for action context)
    # -----------------------------------------------------------------------
    DIRECTIONS = jnp.array([(-1, 0), (0, 1), (1, 0), (0, -1)])
    dy_s = DIRECTIONS[state.agent.direction][0]
    dx_s = DIRECTIONS[state.agent.direction][1]
    front_y_s = jnp.clip(state.agent.position[0].astype(jnp.int32) + dy_s, 0, H - 1)
    front_x_s = jnp.clip(state.agent.position[1].astype(jnp.int32) + dx_s, 0, W - 1)
    front_tile_id_s = state.grid[front_y_s, front_x_s, 0]
    front_tile_color_s = state.grid[front_y_s, front_x_s, 1]
    front_y_s_f = front_y_s.astype(jnp.float32)
    front_x_s_f = front_x_s.astype(jnp.float32)

    # Front tile in next state (for putdown positioning)
    dy_ns = DIRECTIONS[next_state.agent.direction][0]
    dx_ns = DIRECTIONS[next_state.agent.direction][1]
    front_y_ns = jnp.clip(next_state.agent.position[0].astype(jnp.int32) + dy_ns, 0, H - 1)
    front_x_ns = jnp.clip(next_state.agent.position[1].astype(jnp.int32) + dx_ns, 0, W - 1)
    front_y_ns_f = front_y_ns.astype(jnp.float32)
    front_x_ns_f = front_x_ns.astype(jnp.float32)

    # -----------------------------------------------------------------------
    # Pocket state
    # -----------------------------------------------------------------------
    prev_holding_green_ball = (state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)
    next_holding_green_ball = (next_state.agent.pocket[0] == BALL) & (next_state.agent.pocket[1] == GREEN)
    prev_pocket_empty = (state.agent.pocket[0] == 0)
    next_pocket_empty = (next_state.agent.pocket[0] == 0)

    # -----------------------------------------------------------------------
    # Key events
    # -----------------------------------------------------------------------
    just_picked_up = (~prev_holding_green_ball) & next_holding_green_ball
    just_placed = prev_holding_green_ball & next_pocket_empty

    # -----------------------------------------------------------------------
    # Green ball on grid (after placement)
    # -----------------------------------------------------------------------
    next_green_ball_mask = (next_state.grid[:, :, 0] == BALL) & (next_state.grid[:, :, 1] == GREEN)
    next_green_ball_count = jnp.sum(next_green_ball_mask)
    next_green_ball_y = jnp.sum(yy * next_green_ball_mask).astype(jnp.float32) / jnp.maximum(next_green_ball_count.astype(jnp.float32), 1.0)
    next_green_ball_x = jnp.sum(xx * next_green_ball_mask).astype(jnp.float32) / jnp.maximum(next_green_ball_count.astype(jnp.float32), 1.0)

    placed_ball_dist_to_hex = jnp.abs(next_green_ball_y - hex_y) + jnp.abs(next_green_ball_x - hex_x)

    # -----------------------------------------------------------------------
    # Success condition: ball placed adjacent/near hex
    # -----------------------------------------------------------------------
    ball_near_hex = (next_green_ball_count > 0) & next_pocket_empty & (placed_ball_dist_to_hex <= 1.5)
    success = just_placed & ball_near_hex

    # -----------------------------------------------------------------------
    # DISTANCES
    # -----------------------------------------------------------------------
    dist_to_pyr_next = jnp.abs(agent_y - pyr_y) + jnp.abs(agent_x - pyr_x)
    dist_to_pyr_prev = jnp.abs(prev_agent_y - pyr_y) + jnp.abs(prev_agent_x - pyr_x)

    dist_to_hex_next = jnp.abs(agent_y - hex_y) + jnp.abs(agent_x - hex_x)
    dist_to_hex_prev = jnp.abs(prev_agent_y - hex_y) + jnp.abs(prev_agent_x - hex_x)

    # -----------------------------------------------------------------------
    # STRUCTURALLY DIFFERENT APPROACH:
    # 
    # INSIGHT: Previous approaches all plateau at ~9%. The issue is likely
    # that the reward signals are too diffuse and the agent can gain reward
    # without making real progress.
    #
    # NEW STRATEGY: 
    # 1. PURE POTENTIAL-BASED SHAPING with LARGE phase gaps
    #    - Phase 0 (no ball held): potential = 0-10 based on dist to pyramid
    #    - Phase 1 (holding green ball): potential = 30-40 based on dist to hex
    #    - Phase 2 (ball placed near hex): potential = 100
    #    - The 20-point gap between phases ensures phase transitions dominate
    #
    # 2. NO per-action bonuses (these can be exploited)
    #    EXCEPTION: success bonus is pure milestone
    #
    # 3. CRITICAL: Use INVERSE distance (1/dist) not linear for stronger
    #    signal when CLOSE to target - this helps with the "last mile" problem
    #
    # 4. STRONG ANTI-PUTDOWN-AWAY-FROM-HEX: 
    #    If agent puts down ball far from hex, LARGE penalty
    # -----------------------------------------------------------------------

    # -----------------------------------------------------------------------
    # POTENTIAL FUNCTION - NEXT STATE
    # -----------------------------------------------------------------------
    
    # Phase 0: approaching pyramid (0 to 10)
    # Use inverse distance for stronger signal when close
    # inv_dist = 1/(1 + dist) ranges from 1 (at dist=0) to 0 (at dist=inf)
    inv_dist_pyr_next = jnp.float32(1.0) / (jnp.float32(1.0) + dist_to_pyr_next)
    phi_phase0_next = inv_dist_pyr_next * jnp.float32(10.0)

    # Phase 1: holding green ball, approaching hex (30 to 40)
    inv_dist_hex_next = jnp.float32(1.0) / (jnp.float32(1.0) + dist_to_hex_next)
    phi_phase1_next = jnp.float32(30.0) + inv_dist_hex_next * jnp.float32(10.0)

    # Phase 2: ball placed near hex (SUCCESS = 100)
    phi_phase2_next = jnp.where(ball_near_hex, jnp.float32(100.0), jnp.float32(50.0))

    # Select potential based on next state phase
    phi_next = jnp.where(
        next_holding_green_ball,
        phi_phase1_next,
        jnp.where(
            (next_green_ball_count > 0) & next_pocket_empty,
            phi_phase2_next,
            phi_phase0_next
        )
    )

    # -----------------------------------------------------------------------
    # POTENTIAL FUNCTION - PREVIOUS STATE
    # -----------------------------------------------------------------------
    
    inv_dist_pyr_prev = jnp.float32(1.0) / (jnp.float32(1.0) + dist_to_pyr_prev)
    phi_phase0_prev = inv_dist_pyr_prev * jnp.float32(10.0)

    inv_dist_hex_prev = jnp.float32(1.0) / (jnp.float32(1.0) + dist_to_hex_prev)
    phi_phase1_prev = jnp.float32(30.0) + inv_dist_hex_prev * jnp.float32(10.0)

    # Previous green ball on grid
    prev_green_ball_mask = (state.grid[:, :, 0] == BALL) & (state.grid[:, :, 1] == GREEN)
    prev_green_ball_count = jnp.sum(prev_green_ball_mask)
    prev_green_ball_y = jnp.sum(yy * prev_green_ball_mask).astype(jnp.float32) / jnp.maximum(prev_green_ball_count.astype(jnp.float32), 1.0)
    prev_green_ball_x = jnp.sum(xx * prev_green_ball_mask).astype(jnp.float32) / jnp.maximum(prev_green_ball_count.astype(jnp.float32), 1.0)
    prev_placed_ball_dist_to_hex = jnp.abs(prev_green_ball_y - hex_y) + jnp.abs(prev_green_ball_x - hex_x)
    prev_ball_near_hex = (prev_green_ball_count > 0) & prev_pocket_empty & (prev_placed_ball_dist_to_hex <= 1.5)

    phi_phase2_prev = jnp.where(prev_ball_near_hex, jnp.float32(100.0), jnp.float32(50.0))

    phi_prev = jnp.where(
        prev_holding_green_ball,
        phi_phase1_prev,
        jnp.where(
            (prev_green_ball_count > 0) & prev_pocket_empty,
            phi_phase2_prev,
            phi_phase0_prev
        )
    )

    # -----------------------------------------------------------------------
    # POTENTIAL-BASED REWARD (main signal)
    # -----------------------------------------------------------------------
    potential_reward = phi_next - phi_prev

    # -----------------------------------------------------------------------
    # SPARSE MILESTONE BONUSES
    # These provide strong, unambiguous signals for key transitions
    # -----------------------------------------------------------------------
    
    # Pickup: large bonus for picking up the blue pyramid (transforms to green ball)
    pickup_bonus = jnp.where(just_picked_up, jnp.float32(30.0), jnp.float32(0.0))

    # Success: very large terminal reward
    success_bonus = jnp.where(success, jnp.float32(200.0), jnp.float32(0.0))

    # -----------------------------------------------------------------------
    # CRITICAL POSITIONING REWARDS
    # These help with the "last mile" problem:
    # Agent needs to be adjacent to pyramid to pick it up
    # Agent needs front tile adjacent to hex to place ball near hex
    # -----------------------------------------------------------------------
    
    # Facing the blue pyramid (immediate pickup opportunity)
    facing_blue_pyramid = (front_tile_id_s == PYRAMID) & (front_tile_color_s == BLUE)
    facing_pyr_bonus = jnp.where(
        facing_blue_pyramid & prev_pocket_empty,
        jnp.float32(3.0),
        jnp.float32(0.0)
    )

    # Front tile (next state) distance to hex - for putdown positioning
    front_dist_to_hex_ns = jnp.abs(front_y_ns_f - hex_y) + jnp.abs(front_x_ns_f - hex_x)
    front_adjacent_to_hex_ns = front_dist_to_hex_ns <= jnp.float32(1.5)

    # Reward for being in position to place ball near hex
    good_putdown_position = jnp.where(
        next_holding_green_ball & front_adjacent_to_hex_ns,
        jnp.float32(5.0),
        jnp.float32(0.0)
    )

    # -----------------------------------------------------------------------
    # PENALTIES
    # -----------------------------------------------------------------------
    
    # Bad placement: placed ball far from hex
    bad_placement = just_placed & (next_green_ball_count > 0) & ~ball_near_hex
    bad_penalty = jnp.where(bad_placement, jnp.float32(-30.0), jnp.float32(0.0))

    # Small step penalty for efficiency
    step_penalty = jnp.float32(-0.01)

    total_reward = (
        potential_reward
        + pickup_bonus
        + success_bonus
        + facing_pyr_bonus
        + good_putdown_position
        + bad_penalty
        + step_penalty
    )

    return total_reward.astype(jnp.float32)
