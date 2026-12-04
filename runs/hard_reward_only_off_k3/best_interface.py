"""
Best MDP Interface — evolved by LIMEN

Task:         Pick up the blue pyramid (transforms to green ball), place near yellow hex.
Success rate: 15%
Obs dim:      347
Generation:   2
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

    H, W = state.grid.shape[:2]
    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    prev_pos = state.agent.position.astype(jnp.float32)
    curr_pos = next_state.agent.position.astype(jnp.float32)

    # ---- Locate blue pyramid ----
    bp_mask_s = (state.grid[:, :, 0] == PYRAMID) & (state.grid[:, :, 1] == BLUE)
    bp_count_s = jnp.sum(bp_mask_s).astype(jnp.float32)
    bp_y_s = jnp.sum(yy * bp_mask_s).astype(jnp.float32) / jnp.maximum(bp_count_s, 1.0)
    bp_x_s = jnp.sum(xx * bp_mask_s).astype(jnp.float32) / jnp.maximum(bp_count_s, 1.0)

    bp_mask_n = (next_state.grid[:, :, 0] == PYRAMID) & (next_state.grid[:, :, 1] == BLUE)
    bp_count_n = jnp.sum(bp_mask_n).astype(jnp.float32)
    bp_y_n = jnp.sum(yy * bp_mask_n).astype(jnp.float32) / jnp.maximum(bp_count_n, 1.0)
    bp_x_n = jnp.sum(xx * bp_mask_n).astype(jnp.float32) / jnp.maximum(bp_count_n, 1.0)

    pyr_y = jnp.where(bp_count_s > 0, bp_y_s, bp_y_n)
    pyr_x = jnp.where(bp_count_s > 0, bp_x_s, bp_x_n)
    pyr_any = (bp_count_s + bp_count_n) > 0

    # ---- Locate yellow hex ----
    yh_mask_s = (state.grid[:, :, 0] == HEX) & (state.grid[:, :, 1] == YELLOW)
    yh_count_s = jnp.sum(yh_mask_s).astype(jnp.float32)
    yh_y_s = jnp.sum(yy * yh_mask_s).astype(jnp.float32) / jnp.maximum(yh_count_s, 1.0)
    yh_x_s = jnp.sum(xx * yh_mask_s).astype(jnp.float32) / jnp.maximum(yh_count_s, 1.0)

    yh_mask_n = (next_state.grid[:, :, 0] == HEX) & (next_state.grid[:, :, 1] == YELLOW)
    yh_count_n = jnp.sum(yh_mask_n).astype(jnp.float32)
    yh_y_n = jnp.sum(yy * yh_mask_n).astype(jnp.float32) / jnp.maximum(yh_count_n, 1.0)
    yh_x_n = jnp.sum(xx * yh_mask_n).astype(jnp.float32) / jnp.maximum(yh_count_n, 1.0)

    hex_y = jnp.where(yh_count_s > 0, yh_y_s, yh_y_n)
    hex_x = jnp.where(yh_count_s > 0, yh_x_s, yh_x_n)
    hex_exists = (yh_count_s + yh_count_n) > 0

    # ---- Pocket state ----
    prev_tile = state.agent.pocket[0]
    prev_color = state.agent.pocket[1]
    next_tile = next_state.agent.pocket[0]
    next_color = next_state.agent.pocket[1]

    holding_gb = (next_tile == BALL) & (next_color == GREEN)
    prev_holding_gb = (prev_tile == BALL) & (prev_color == GREEN)
    next_empty = (next_tile == 0)

    just_picked_up = (~prev_holding_gb) & holding_gb
    just_placed = prev_holding_gb & next_empty

    # ---- Green ball on grid ----
    gb_mask = (next_state.grid[:, :, 0] == BALL) & (next_state.grid[:, :, 1] == GREEN)
    gb_count = jnp.sum(gb_mask).astype(jnp.float32)
    gb_y = jnp.sum(yy * gb_mask).astype(jnp.float32) / jnp.maximum(gb_count, 1.0)
    gb_x = jnp.sum(xx * gb_mask).astype(jnp.float32) / jnp.maximum(gb_count, 1.0)
    ball_hex_dist = jnp.abs(gb_y - hex_y) + jnp.abs(gb_x - hex_x)

    # ---- Distances ----
    dist_to_pyr = jnp.abs(curr_pos[0] - pyr_y) + jnp.abs(curr_pos[1] - pyr_x)
    prev_dist_to_pyr = jnp.abs(prev_pos[0] - pyr_y) + jnp.abs(prev_pos[1] - pyr_x)

    dist_to_hex = jnp.abs(curr_pos[0] - hex_y) + jnp.abs(curr_pos[1] - hex_x)
    prev_dist_to_hex = jnp.abs(prev_pos[0] - hex_y) + jnp.abs(prev_pos[1] - hex_x)

    # ---- Front tile ----
    DIRECTIONS = jnp.array([[-1, 0], [0, 1], [1, 0], [0, -1]])
    dy = DIRECTIONS[next_state.agent.direction][0]
    dx = DIRECTIONS[next_state.agent.direction][1]
    front_y = jnp.clip(curr_pos[0].astype(jnp.int32) + dy, 0, H - 1)
    front_x = jnp.clip(curr_pos[1].astype(jnp.int32) + dx, 0, W - 1)
    front_tile_id = next_state.grid[front_y, front_x, 0]
    front_tile_color = next_state.grid[front_y, front_x, 1]

    facing_pyr = (front_tile_id == PYRAMID) & (front_tile_color == BLUE)
    facing_hex = (front_tile_id == HEX) & (front_tile_color == YELLOW)

    # ---- Phase flags ----
    in_phase0 = pyr_any & (~holding_gb) & (~prev_holding_gb)
    in_phase1 = holding_gb & hex_exists

    # ---- Success thresholds ----
    near_1 = ball_hex_dist <= 1.0
    near_2 = ball_hex_dist <= 2.0
    near_3 = ball_hex_dist <= 3.0

    # ================================================================
    # STRUCTURALLY DIFFERENT APPROACH: 
    # 
    # Key insight: the population plateaus at ~14%. All prior attempts
    # use similar structures. Let's try a FUNDAMENTALLY different approach:
    #
    # 1. CURRICULUM-STYLE REWARD: Instead of giving all signals at once,
    #    make phase 1 reward MUCH stronger than phase 0 so the agent
    #    clearly understands the priority ordering.
    #
    # 2. ANTI-HACKING: The persistent ball_near_hex signal is good but
    #    can be gamed. Add a condition that the ball must be ON the grid
    #    (not in pocket) AND near hex to get the persistent reward.
    #
    # 3. COMPOSITE POTENTIAL: Use a single composite potential function
    #    that smoothly transitions between phases rather than hard switches.
    #    phi(s) = -dist_to_pyr if phase0, -(dist_to_hex + small_pyr_bonus) if phase1
    #
    # 4. PLACEMENT PRECISION: When agent places ball, reward should be
    #    MUCH larger for near_1 vs near_2 to teach precision.
    #
    # 5. CRITICAL NEW IDEA: Add a "combined approach" reward for phase 1 -
    #    when holding ball, reward should be based on distance from BALL
    #    to hex (which equals distance from agent to hex while holding).
    #    But also: penalize the agent for being far from hex when they place.
    #
    # 6. NEW: Use exponential decay for persistent success instead of 
    #    inverse distance - gives sharper gradient near hex.
    # ================================================================

    # === COMPOSITE POTENTIAL FUNCTION ===
    # Phase 0: potential = -dist_to_pyr (maximize = minimize distance to pyr)
    # Phase 1: potential = -dist_to_hex (maximize = minimize distance to hex)
    # Transition: when just_picked_up, get large bonus (already handled)
    
    # Phase 0 shaping: reward = phi(s') - phi(s) = prev_dist - curr_dist
    phase0_potential = jax.lax.select(
        in_phase0,
        (prev_dist_to_pyr - dist_to_pyr) * 3.0,
        jnp.float32(0.0)
    )

    # Phase 1 shaping: stronger coefficient since this is the final phase
    phase1_potential = jax.lax.select(
        in_phase1,
        (prev_dist_to_hex - dist_to_hex) * 5.0,
        jnp.float32(0.0)
    )

    # === PROXIMITY BONUSES ===
    # Phase 0: smooth gradient toward pyramid
    pyr_proximity = jax.lax.select(
        in_phase0,
        jnp.float32(2.0) / (dist_to_pyr + jnp.float32(0.5)),
        jnp.float32(0.0)
    )

    # Phase 1: stronger gradient toward hex while holding
    hex_proximity = jax.lax.select(
        in_phase1,
        jnp.float32(5.0) / (dist_to_hex + jnp.float32(0.5)),
        jnp.float32(0.0)
    )

    # === FACING BONUSES ===
    facing_pyr_bonus = jax.lax.select(
        in_phase0 & facing_pyr,
        jnp.float32(3.0),
        jnp.float32(0.0)
    )

    facing_hex_bonus = jax.lax.select(
        in_phase1 & facing_hex,
        jnp.float32(5.0),
        jnp.float32(0.0)
    )

    # === ADJACENCY BONUSES ===
    adj_pyr = jax.lax.select(
        in_phase0 & (dist_to_pyr <= 1.5),
        jnp.float32(1.5),
        jnp.float32(0.0)
    )

    adj_hex_holding = jax.lax.select(
        in_phase1 & (dist_to_hex <= 1.5),
        jnp.float32(8.0),
        jnp.float32(0.0)
    )

    # === MILESTONE REWARDS ===
    pickup_reward = jax.lax.select(just_picked_up, jnp.float32(25.0), jnp.float32(0.0))

    # === PLACEMENT REWARD ===
    # Make near_1 MUCH more valuable than near_2 to teach precision
    # Key: tiered rewards with large gap between tiers
    placement_reward = jax.lax.select(
        just_placed & hex_exists,
        jax.lax.select(near_1, jnp.float32(300.0),
            jax.lax.select(near_2, jnp.float32(50.0),
                jax.lax.select(near_3, jnp.float32(10.0),
                    jnp.float32(-30.0)))),
        jnp.float32(0.0)
    )

    # === PERSISTENT SUCCESS SIGNAL ===
    # NEW: Use exponential decay for sharper gradient near hex
    # exp(-dist) gives value 1.0 at dist=0, 0.37 at dist=1, 0.14 at dist=2
    # Multiply by large constant to make it significant
    ball_near_hex_exp = jax.lax.select(
        (gb_count > 0) & hex_exists & (~holding_gb),
        jnp.float32(20.0) * jnp.exp(-ball_hex_dist * jnp.float32(0.8)),
        jnp.float32(0.0)
    )

    # Also keep inverse distance signal (proven to work)
    ball_near_hex_inv = jax.lax.select(
        (gb_count > 0) & hex_exists & (~holding_gb),
        jnp.float32(8.0) / (ball_hex_dist + jnp.float32(0.5)),
        jnp.float32(0.0)
    )

    # Extra flat bonus for near_1 (strongest success signal)
    ball_very_near_hex = jax.lax.select(
        (gb_count > 0) & hex_exists & (~holding_gb) & near_1,
        jnp.float32(15.0),
        jnp.float32(0.0)
    )

    # === STEP PENALTY ===
    step_penalty = jnp.float32(-0.01)

    total = (
        phase0_potential
        + phase1_potential
        + pyr_proximity
        + hex_proximity
        + facing_pyr_bonus
        + facing_hex_bonus
        + adj_pyr
        + adj_hex_holding
        + pickup_reward
        + placement_reward
        + ball_near_hex_exp
        + ball_near_hex_inv
        + ball_very_near_hex
        + step_penalty
    )

    return total.astype(jnp.float32)
