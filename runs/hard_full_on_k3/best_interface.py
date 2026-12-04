"""
Best MDP Interface — evolved by LIMEN

Task:         Pick up the blue pyramid (transforms to green ball), place near yellow hex.
Success rate: 49%
Obs dim:      117
Generation:   2
Iteration:    30
Mode:         full
"""

import jax
import jax.numpy as jnp

# Tile and color constants
FLOOR = 1
BALL = 3
PYRAMID = 5
HEX = 11

RED = 1
GREEN = 2
BLUE = 3
YELLOW = 5

DIRECTIONS = jnp.array([(-1, 0), (0, 1), (1, 0), (0, -1)], dtype=jnp.int32)


def get_observation(state):
    H, W = state.grid.shape[:2]
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)

    agent_y_raw = state.agent.position[0].astype(jnp.int32)
    agent_x_raw = state.agent.position[1].astype(jnp.int32)
    agent_y_f = agent_y_raw.astype(jnp.float32)
    agent_x_f = agent_x_raw.astype(jnp.float32)
    agent_y_n = agent_y_f / (H_f - 1)
    agent_x_n = agent_x_f / (W_f - 1)

    # Direction one-hot
    dir_oh = jax.nn.one_hot(state.agent.direction, 4)

    # Pocket one-hot
    pocket_tile_oh = jax.nn.one_hot(state.agent.pocket[0], 13)
    pocket_color_oh = jax.nn.one_hot(state.agent.pocket[1], 12)

    # Pocket state flags
    holding_green_ball = ((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    holding_blue_pyramid = ((state.agent.pocket[0] == PYRAMID) & (state.agent.pocket[1] == BLUE)).astype(jnp.float32)
    pocket_empty = (state.agent.pocket[0] == 0).astype(jnp.float32)
    holding_something = (state.agent.pocket[0] != 0).astype(jnp.float32)
    holding_goal_object = jnp.maximum(holding_green_ball, holding_blue_pyramid)

    # Grid arrays
    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')
    tile_ids = state.grid[:, :, 0]
    color_ids = state.grid[:, :, 1]

    # --- Blue Pyramid ---
    bp_mask = (tile_ids == PYRAMID) & (color_ids == BLUE)
    bp_count = jnp.sum(bp_mask).astype(jnp.float32)
    bp_y = jnp.sum(yy * bp_mask).astype(jnp.float32) / jnp.maximum(bp_count, 1.0)
    bp_x = jnp.sum(xx * bp_mask).astype(jnp.float32) / jnp.maximum(bp_count, 1.0)
    bp_present = jnp.clip(bp_count, 0.0, 1.0)
    bp_y_n = bp_y / (H_f - 1)
    bp_x_n = bp_x / (W_f - 1)
    rel_bp_y = (bp_y - agent_y_f) / H_f
    rel_bp_x = (bp_x - agent_x_f) / W_f
    dist_to_bp = (jnp.abs(bp_y - agent_y_f) + jnp.abs(bp_x - agent_x_f)) / (H_f + W_f)
    dist_to_bp_raw = jnp.abs(bp_y - agent_y_f) + jnp.abs(bp_x - agent_x_f)

    # --- Yellow Hex ---
    yh_mask = (tile_ids == HEX) & (color_ids == YELLOW)
    yh_count = jnp.sum(yh_mask).astype(jnp.float32)
    yh_y = jnp.sum(yy * yh_mask).astype(jnp.float32) / jnp.maximum(yh_count, 1.0)
    yh_x = jnp.sum(xx * yh_mask).astype(jnp.float32) / jnp.maximum(yh_count, 1.0)
    yh_present = jnp.clip(yh_count, 0.0, 1.0)
    yh_y_n = yh_y / (H_f - 1)
    yh_x_n = yh_x / (W_f - 1)
    rel_yh_y = (yh_y - agent_y_f) / H_f
    rel_yh_x = (yh_x - agent_x_f) / W_f
    dist_to_yh = (jnp.abs(yh_y - agent_y_f) + jnp.abs(yh_x - agent_x_f)) / (H_f + W_f)
    dist_to_yh_raw = jnp.abs(yh_y - agent_y_f) + jnp.abs(yh_x - agent_x_f)

    # --- Green Ball (after transformation) ---
    gb_mask = (tile_ids == BALL) & (color_ids == GREEN)
    gb_count = jnp.sum(gb_mask).astype(jnp.float32)
    gb_y = jnp.sum(yy * gb_mask).astype(jnp.float32) / jnp.maximum(gb_count, 1.0)
    gb_x = jnp.sum(xx * gb_mask).astype(jnp.float32) / jnp.maximum(gb_count, 1.0)
    gb_present = jnp.clip(gb_count, 0.0, 1.0)
    gb_y_n = gb_y / (H_f - 1)
    gb_x_n = gb_x / (W_f - 1)
    dist_gb_to_yh_raw = jnp.abs(gb_y - yh_y) + jnp.abs(gb_x - yh_x)
    dist_gb_to_yh = dist_gb_to_yh_raw / (H_f + W_f)
    rel_gb_yh_y = (yh_y - gb_y) / H_f
    rel_gb_yh_x = (yh_x - gb_x) / W_f

    # --- Front tile ---
    dy = DIRECTIONS[state.agent.direction][0]
    dx = DIRECTIONS[state.agent.direction][1]
    front_y = jnp.clip(agent_y_raw + dy, 0, H - 1)
    front_x = jnp.clip(agent_x_raw + dx, 0, W - 1)
    front_tile_id = state.grid[front_y, front_x, 0]
    front_tile_color = state.grid[front_y, front_x, 1]
    front_tile_oh = jax.nn.one_hot(front_tile_id, 13)
    front_color_oh = jax.nn.one_hot(front_tile_color, 12)

    front_is_bp = ((front_tile_id == PYRAMID) & (front_tile_color == BLUE)).astype(jnp.float32)
    front_dist_to_yh = jnp.abs(front_y.astype(jnp.float32) - yh_y) + jnp.abs(front_x.astype(jnp.float32) - yh_x)
    front_near_yh = (front_dist_to_yh <= 1.5).astype(jnp.float32)
    front_is_floor = (front_tile_id == FLOOR).astype(jnp.float32)
    front_is_floor_near_yh = (front_is_floor * front_near_yh).astype(jnp.float32)

    # Can place near hex right now (holding green ball, front is floor adjacent to hex)
    can_place_near_hex = (front_is_floor_near_yh * holding_green_ball).astype(jnp.float32)
    # Can pick up blue pyramid right now
    can_pickup_bp = (front_is_bp * pocket_empty).astype(jnp.float32)

    # --- Task phase signals ---
    phase_need_pickup = (pocket_empty * bp_present).astype(jnp.float32)
    phase_carrying = holding_green_ball
    gb_near_yh = ((gb_count > 0.5) & (dist_gb_to_yh_raw <= 1.5)).astype(jnp.float32)

    # Phase-gated features
    dist_to_bp_gated = dist_to_bp * phase_need_pickup
    rel_bp_y_gated = rel_bp_y * phase_need_pickup
    rel_bp_x_gated = rel_bp_x * phase_need_pickup
    dist_to_yh_gated = dist_to_yh * holding_green_ball
    rel_yh_y_gated = rel_yh_y * holding_green_ball
    rel_yh_x_gated = rel_yh_x * holding_green_ball

    agent_near_yh = (dist_to_yh_raw <= 2.0).astype(jnp.float32)
    agent_near_yh_holding = (agent_near_yh * holding_green_ball).astype(jnp.float32)

    # Step normalized
    step_norm = state.step_num.astype(jnp.float32) / 255.0

    # 4-directional neighbors
    neighbor_features = []
    for d in range(4):
        ny = jnp.clip(agent_y_raw + DIRECTIONS[d][0], 0, H - 1)
        nx = jnp.clip(agent_x_raw + DIRECTIONS[d][1], 0, W - 1)
        n_tile = state.grid[ny, nx, 0]
        n_color = state.grid[ny, nx, 1]
        is_bp = ((n_tile == PYRAMID) & (n_color == BLUE)).astype(jnp.float32)
        is_yh = ((n_tile == HEX) & (n_color == YELLOW)).astype(jnp.float32)
        is_floor = (n_tile == FLOOR).astype(jnp.float32)
        is_gb = ((n_tile == BALL) & (n_color == GREEN)).astype(jnp.float32)
        neighbor_features.extend([is_bp, is_yh, is_floor, is_gb])
    neighbor_arr = jnp.array(neighbor_features, dtype=jnp.float32)  # 16

    # Direct vector from bp to yh (useful for planning the full path)
    rel_bp_to_yh_y = (yh_y - bp_y) / H_f
    rel_bp_to_yh_x = (yh_x - bp_x) / W_f
    dist_bp_to_yh = (jnp.abs(bp_y - yh_y) + jnp.abs(bp_x - yh_x)) / (H_f + W_f)

    # Agent distance to hex (holding-gated)
    dist_to_yh_holding = dist_to_yh_raw * holding_green_ball / (H_f + W_f)

    obs = jnp.concatenate([
        jnp.array([agent_y_n, agent_x_n], dtype=jnp.float32),                       # 2
        dir_oh.astype(jnp.float32),                                                   # 4
        pocket_tile_oh.astype(jnp.float32),                                           # 13
        pocket_color_oh.astype(jnp.float32),                                          # 12
        jnp.array([holding_green_ball, holding_blue_pyramid,
                   pocket_empty, holding_something,
                   holding_goal_object], dtype=jnp.float32),                          # 5
        jnp.array([bp_y_n, bp_x_n, bp_present, rel_bp_y, rel_bp_x,
                   dist_to_bp], dtype=jnp.float32),                                   # 6
        jnp.array([yh_y_n, yh_x_n, yh_present, rel_yh_y, rel_yh_x,
                   dist_to_yh], dtype=jnp.float32),                                   # 6
        jnp.array([gb_y_n, gb_x_n, gb_present, dist_gb_to_yh,
                   rel_gb_yh_y, rel_gb_yh_x], dtype=jnp.float32),                    # 6
        front_tile_oh.astype(jnp.float32),                                            # 13
        front_color_oh.astype(jnp.float32),                                           # 12
        jnp.array([front_is_bp, front_near_yh, front_is_floor,
                   front_is_floor_near_yh, can_place_near_hex,
                   can_pickup_bp], dtype=jnp.float32),                                # 6
        jnp.array([phase_need_pickup, phase_carrying, gb_near_yh], dtype=jnp.float32), # 3
        jnp.array([dist_to_bp_gated, rel_bp_y_gated, rel_bp_x_gated,
                   dist_to_yh_gated, rel_yh_y_gated, rel_yh_x_gated], dtype=jnp.float32), # 6
        jnp.array([agent_near_yh, agent_near_yh_holding,
                   dist_to_yh_holding], dtype=jnp.float32),                           # 3
        jnp.array([rel_bp_to_yh_y, rel_bp_to_yh_x, dist_bp_to_yh], dtype=jnp.float32), # 3
        neighbor_arr,                                                                  # 16
        jnp.array([step_norm], dtype=jnp.float32),                                    # 1
    ])
    # Total: 2+4+13+12+5+6+6+6+13+12+6+3+6+3+3+16+1 = 117

    return obs.astype(jnp.float32)


def compute_reward(state, action, next_state):
    """
    Reward design focused on fixing D2 and D4:

    D2 FIX: The potential-based shaping was causing NEGATIVE reward on pickups
    because phase transition from "approaching pyramid" to "holding green ball"
    can go either direction depending on distances. Remove potential shaping entirely.
    Use only milestone rewards + small directional shaping.

    D4 FIX: Remove all per-step rewards except tiny time penalty.
    The success reward (100) must dominate all other signals combined.

    Key insight: The agent does 45 pickups/drops per episode = farming.
    To stop farming:
    1. Drop-far penalty must exceed pickup bonus
    2. No "while holding" per-step bonuses
    3. Small directional shaping only (cannot be farmed by oscillating if scaled correctly)

    Structure:
    - SUCCESS (place green ball near hex): +100
    - Blue pyramid consumed (irreversible, one-time): +20
    - Wrong pickup: -30 (strong deterrent)
    - Drop far from hex: -15 (stop farming)
    - Phase 0 shaping (approaching pyramid, pocket empty): small, ~0.3/step max
    - Phase 1 shaping (approaching hex, holding green ball): small, ~0.5/step max
    - Time penalty: -0.01/step
    """
    H, W = next_state.grid.shape[:2]
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)

    tile_ids = next_state.grid[:, :, 0]
    color_ids = next_state.grid[:, :, 1]
    prev_tile_ids = state.grid[:, :, 0]
    prev_color_ids = state.grid[:, :, 1]

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    # Yellow hex position — use both states to be robust
    yh_mask_next = (tile_ids == HEX) & (color_ids == YELLOW)
    yh_count_next = jnp.sum(yh_mask_next).astype(jnp.float32)
    yh_y_next = jnp.sum(yy * yh_mask_next).astype(jnp.float32) / jnp.maximum(yh_count_next, 1.0)
    yh_x_next = jnp.sum(xx * yh_mask_next).astype(jnp.float32) / jnp.maximum(yh_count_next, 1.0)

    yh_mask_prev = (prev_tile_ids == HEX) & (prev_color_ids == YELLOW)
    yh_count_prev = jnp.sum(yh_mask_prev).astype(jnp.float32)
    yh_y_prev = jnp.sum(yy * yh_mask_prev).astype(jnp.float32) / jnp.maximum(yh_count_prev, 1.0)
    yh_x_prev = jnp.sum(xx * yh_mask_prev).astype(jnp.float32) / jnp.maximum(yh_count_prev, 1.0)

    # Use whichever state has the hex (it should be stable)
    yh_y = jnp.where(yh_count_next > 0.5, yh_y_next, yh_y_prev)
    yh_x = jnp.where(yh_count_next > 0.5, yh_x_next, yh_x_prev)

    # Pocket states
    prev_holding_gb = ((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    prev_pocket_empty = (state.agent.pocket[0] == 0).astype(jnp.float32)

    next_holding_gb = ((next_state.agent.pocket[0] == BALL) & (next_state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    next_pocket_empty = (next_state.agent.pocket[0] == 0).astype(jnp.float32)
    next_holding_something = (next_state.agent.pocket[0] != 0).astype(jnp.float32)

    # Green ball on grid
    gb_mask_next = (tile_ids == BALL) & (color_ids == GREEN)
    gb_count_next = jnp.sum(gb_mask_next).astype(jnp.float32)
    gb_y_next = jnp.sum(yy * gb_mask_next).astype(jnp.float32) / jnp.maximum(gb_count_next, 1.0)
    gb_x_next = jnp.sum(xx * gb_mask_next).astype(jnp.float32) / jnp.maximum(gb_count_next, 1.0)

    # Blue pyramid counts
    bp_mask_prev = (prev_tile_ids == PYRAMID) & (prev_color_ids == BLUE)
    bp_mask_next = (tile_ids == PYRAMID) & (color_ids == BLUE)
    bp_count_prev = jnp.sum(bp_mask_prev).astype(jnp.float32)
    bp_count_next = jnp.sum(bp_mask_next).astype(jnp.float32)
    bp_y_prev = jnp.sum(yy * bp_mask_prev).astype(jnp.float32) / jnp.maximum(bp_count_prev, 1.0)
    bp_x_prev = jnp.sum(xx * bp_mask_prev).astype(jnp.float32) / jnp.maximum(bp_count_prev, 1.0)

    # Agent positions
    agent_y_prev = state.agent.position[0].astype(jnp.float32)
    agent_x_prev = state.agent.position[1].astype(jnp.float32)
    agent_y_next = next_state.agent.position[0].astype(jnp.float32)
    agent_x_next = next_state.agent.position[1].astype(jnp.float32)

    # =========================================================
    # EVENT 1: SUCCESS - Placed green ball near yellow hex
    # Detection: was holding gb, now pocket empty, gb on grid near hex
    # =========================================================
    just_placed = (prev_holding_gb > 0.5) & (next_pocket_empty > 0.5) & (gb_count_next > 0.5)
    dist_gb_to_yh = jnp.abs(gb_y_next - yh_y) + jnp.abs(gb_x_next - yh_x)
    placed_near_yh = dist_gb_to_yh <= 1.5
    success_reward = jnp.where(just_placed & placed_near_yh, jnp.float32(100.0), jnp.float32(0.0))

    # =========================================================
    # EVENT 2: ONE-TIME BLUE PYRAMID CONSUMED
    # Blue pyramid disappears AND agent now holds green ball.
    # Irreversible - cannot be farmed.
    # =========================================================
    bp_consumed = (bp_count_prev > 0.5) & (bp_count_next < 0.5) & (next_holding_gb > 0.5)
    bp_consumed_bonus = jnp.where(bp_consumed, jnp.float32(20.0), jnp.float32(0.0))

    # =========================================================
    # EVENT 3: WRONG PICKUP PENALTY
    # Agent picked up something but NOT the green ball (transformed pyramid)
    # =========================================================
    just_picked_up_something = (prev_pocket_empty > 0.5) & (next_holding_something > 0.5)
    just_picked_up_wrong = just_picked_up_something & (next_holding_gb < 0.5)
    wrong_pickup_penalty = jnp.where(just_picked_up_wrong, jnp.float32(-30.0), jnp.float32(0.0))

    # =========================================================
    # EVENT 4: DROPPED GREEN BALL FAR FROM HEX
    # Penalize dropping the ball unless near hex.
    # Must be large enough to discourage farming (pickup bonus = 20, drop far = -15).
    # Since bp_consumed only fires once, subsequent pickup/drop cycles:
    #   pickup (no bonus) + drop far (-15) = net -15 per cycle → agent stops farming
    # =========================================================
    just_dropped_gb = (prev_holding_gb > 0.5) & (next_pocket_empty > 0.5) & (gb_count_next > 0.5)
    dropped_far = just_dropped_gb & (dist_gb_to_yh > 2.0)
    drop_far_penalty = jnp.where(dropped_far, jnp.float32(-15.0), jnp.float32(0.0))

    # =========================================================
    # PHASE 0 SHAPING: Approaching blue pyramid
    # Only active when pocket empty AND blue pyramid on grid
    # Small magnitude: max ~0.3 per step (1 tile / (H+W)) * scale
    # =========================================================
    prev_dist_bp = jnp.abs(agent_y_prev - bp_y_prev) + jnp.abs(agent_x_prev - bp_x_prev)
    next_dist_bp = jnp.abs(agent_y_next - bp_y_prev) + jnp.abs(agent_x_next - bp_x_prev)
    progress_to_bp = (prev_dist_bp - next_dist_bp) / (H_f + W_f)
    phase0_active = (prev_pocket_empty > 0.5) & (bp_count_prev > 0.5)
    phase0_shaping = jnp.where(phase0_active, progress_to_bp * jnp.float32(3.0), jnp.float32(0.0))

    # =========================================================
    # PHASE 1 SHAPING: Approaching yellow hex while holding green ball
    # Only active when holding green ball
    # Slightly larger to guide the harder second phase
    # =========================================================
    prev_dist_yh = jnp.abs(agent_y_prev - yh_y) + jnp.abs(agent_x_prev - yh_x)
    next_dist_yh = jnp.abs(agent_y_next - yh_y) + jnp.abs(agent_x_next - yh_x)
    progress_to_yh = (prev_dist_yh - next_dist_yh) / (H_f + W_f)
    phase1_active = prev_holding_gb > 0.5
    phase1_shaping = jnp.where(phase1_active, progress_to_yh * jnp.float32(5.0), jnp.float32(0.0))

    # =========================================================
    # TIME PENALTY: Small, encourages efficiency
    # =========================================================
    time_penalty = jnp.float32(-0.01)

    total_reward = (success_reward + bp_consumed_bonus +
                    wrong_pickup_penalty + drop_far_penalty +
                    phase0_shaping + phase1_shaping + time_penalty)

    return total_reward.astype(jnp.float32)
