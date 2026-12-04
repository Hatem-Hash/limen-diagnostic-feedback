"""
Best MDP Interface — evolved by LIMEN

Task:         Pick up the blue pyramid (transforms to green ball), place near yellow hex.
Success rate: 23%
Obs dim:      125
Generation:   6
Iteration:    30
Mode:         full
"""

import jax
import jax.numpy as jnp

# Tile IDs
FLOOR = 1
BALL = 3
PYRAMID = 5
HEX = 11

# Color IDs
GREEN = 2
BLUE = 3
YELLOW = 5

DIRECTIONS = jnp.array([[-1, 0], [0, 1], [1, 0], [0, -1]], dtype=jnp.int32)


def get_observation(state):
    grid = state.grid
    H, W = grid.shape[0], grid.shape[1]
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    agent_y_f = state.agent.position[0].astype(jnp.float32)
    agent_x_f = state.agent.position[1].astype(jnp.float32)

    # Agent position and direction (normalized)
    agent_y_norm = agent_y_f / (H_f - 1)
    agent_x_norm = agent_x_f / (W_f - 1)
    dir_oh = jax.nn.one_hot(state.agent.direction, 4)

    # Pocket info
    pocket_tile_oh = jax.nn.one_hot(state.agent.pocket[0], 13)
    pocket_color_oh = jax.nn.one_hot(state.agent.pocket[1], 12)

    # State flags
    holding_green_ball = ((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    holding_blue_pyr = ((state.agent.pocket[0] == PYRAMID) & (state.agent.pocket[1] == BLUE)).astype(jnp.float32)
    pocket_empty = (state.agent.pocket[0] == 0).astype(jnp.float32)
    holding_other = ((state.agent.pocket[0] != 0).astype(jnp.float32) - holding_green_ball - holding_blue_pyr)
    holding_other = jnp.maximum(holding_other, 0.0)

    # Phase: 0=need to pick up pyramid, 1=holding green ball (need to place near hex)
    phase = holding_green_ball

    # --- Blue pyramid location ---
    blue_pyr_mask = (grid[:, :, 0] == PYRAMID) & (grid[:, :, 1] == BLUE)
    blue_pyr_count = jnp.sum(blue_pyr_mask).astype(jnp.float32)
    blue_pyr_y = jnp.sum(yy * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)
    blue_pyr_x = jnp.sum(xx * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)
    blue_pyr_exists = jnp.clip(blue_pyr_count, 0.0, 1.0)
    blue_pyr_y_norm = blue_pyr_y / (H_f - 1)
    blue_pyr_x_norm = blue_pyr_x / (W_f - 1)

    dy_to_blue_pyr = (blue_pyr_y - agent_y_f) / (H_f - 1)
    dx_to_blue_pyr = (blue_pyr_x - agent_x_f) / (W_f - 1)
    dist_to_blue_pyr = (jnp.abs(blue_pyr_y - agent_y_f) + jnp.abs(blue_pyr_x - agent_x_f)) / (H_f + W_f - 2)

    # --- Yellow hex location ---
    yellow_hex_mask = (grid[:, :, 0] == HEX) & (grid[:, :, 1] == YELLOW)
    yellow_hex_count = jnp.sum(yellow_hex_mask).astype(jnp.float32)
    yellow_hex_y = jnp.sum(yy * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)
    yellow_hex_x = jnp.sum(xx * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)
    yellow_hex_exists = jnp.clip(yellow_hex_count, 0.0, 1.0)
    yellow_hex_y_norm = yellow_hex_y / (H_f - 1)
    yellow_hex_x_norm = yellow_hex_x / (W_f - 1)

    dy_to_yellow_hex = (yellow_hex_y - agent_y_f) / (H_f - 1)
    dx_to_yellow_hex = (yellow_hex_x - agent_x_f) / (W_f - 1)
    dist_to_yellow_hex = (jnp.abs(yellow_hex_y - agent_y_f) + jnp.abs(yellow_hex_x - agent_x_f)) / (H_f + W_f - 2)

    # --- Green ball on floor location ---
    green_ball_mask = (grid[:, :, 0] == BALL) & (grid[:, :, 1] == GREEN)
    green_ball_count = jnp.sum(green_ball_mask).astype(jnp.float32)
    green_ball_y = jnp.sum(yy * green_ball_mask).astype(jnp.float32) / jnp.maximum(green_ball_count, 1.0)
    green_ball_x = jnp.sum(xx * green_ball_mask).astype(jnp.float32) / jnp.maximum(green_ball_count, 1.0)
    green_ball_exists = jnp.clip(green_ball_count, 0.0, 1.0)
    dist_green_ball_to_hex = (jnp.abs(green_ball_y - yellow_hex_y) + jnp.abs(green_ball_x - yellow_hex_x)) / (H_f + W_f - 2)
    green_ball_near_hex = (dist_green_ball_to_hex * (H_f + W_f - 2) <= 2.0).astype(jnp.float32)

    # --- Front tile info ---
    dy_dir = DIRECTIONS[state.agent.direction][0]
    dx_dir = DIRECTIONS[state.agent.direction][1]
    front_y = jnp.clip(state.agent.position[0].astype(jnp.int32) + dy_dir, 0, H - 1)
    front_x = jnp.clip(state.agent.position[1].astype(jnp.int32) + dx_dir, 0, W - 1)
    front_tile_id = grid[front_y, front_x, 0]
    front_tile_color = grid[front_y, front_x, 1]
    front_tile_oh = jax.nn.one_hot(front_tile_id, 13)
    front_color_oh = jax.nn.one_hot(front_tile_color, 12)

    front_is_blue_pyr = ((front_tile_id == PYRAMID) & (front_tile_color == BLUE)).astype(jnp.float32)
    front_is_yellow_hex = ((front_tile_id == HEX) & (front_tile_color == YELLOW)).astype(jnp.float32)
    front_is_floor = (front_tile_id == FLOOR).astype(jnp.float32)

    # Phase-gated relative vectors
    phase_dy = phase * dy_to_yellow_hex + (1.0 - phase) * dy_to_blue_pyr
    phase_dx = phase * dx_to_yellow_hex + (1.0 - phase) * dx_to_blue_pyr
    phase_dist = phase * dist_to_yellow_hex + (1.0 - phase) * dist_to_blue_pyr

    # Adjacency flags
    dist_to_hex_raw = jnp.abs(yellow_hex_y - agent_y_f) + jnp.abs(yellow_hex_x - agent_x_f)
    adj_to_hex_1 = (dist_to_hex_raw <= 1.0).astype(jnp.float32)
    near_hex = (dist_to_hex_raw <= 2.0).astype(jnp.float32)

    dist_to_pyr_raw = jnp.abs(blue_pyr_y - agent_y_f) + jnp.abs(blue_pyr_x - agent_x_f)
    adj_to_pyr = (dist_to_pyr_raw <= 1.0).astype(jnp.float32)

    # Front tile distance to hex (for putdown guidance)
    front_y_f = front_y.astype(jnp.float32)
    front_x_f = front_x.astype(jnp.float32)
    front_dist_to_hex = (jnp.abs(front_y_f - yellow_hex_y) + jnp.abs(front_x_f - yellow_hex_x)) / (H_f + W_f - 2)
    front_adj_to_hex = (front_is_floor * ((jnp.abs(front_y_f - yellow_hex_y) + jnp.abs(front_x_f - yellow_hex_x)) <= 1.5)).astype(jnp.float32)

    # Ready to putdown: holding green ball + near hex + front is floor
    ready_to_putdown = holding_green_ball * near_hex * front_is_floor
    perfect_putdown_pos = holding_green_ball * front_adj_to_hex

    # Step number (normalized)
    step_norm = state.step_num.astype(jnp.float32) / 255.0

    # --- Adjacent tiles to hex (where agent can putdown) ---
    hex_y_int = yellow_hex_y.astype(jnp.int32)
    hex_x_int = yellow_hex_x.astype(jnp.int32)
    adj_offsets = jnp.array([[-1, 0], [0, 1], [1, 0], [0, -1]], dtype=jnp.int32)

    def get_adj_hex_info(offset):
        ny = jnp.clip(hex_y_int + offset[0], 0, H - 1)
        nx = jnp.clip(hex_x_int + offset[1], 0, W - 1)
        tid = grid[ny, nx, 0]
        is_floor = (tid == FLOOR).astype(jnp.float32)
        ny_f = ny.astype(jnp.float32)
        nx_f = nx.astype(jnp.float32)
        dist_to_adj = (jnp.abs(ny_f - agent_y_f) + jnp.abs(nx_f - agent_x_f)) / (H_f + W_f - 2)
        dy_to_adj = (ny_f - agent_y_f) / (H_f - 1)
        dx_to_adj = (nx_f - agent_x_f) / (W_f - 1)
        return jnp.array([is_floor, dist_to_adj, dy_to_adj, dx_to_adj])

    adj_hex_features = jax.vmap(get_adj_hex_info)(adj_offsets)  # (4, 4)

    adj_is_floor = adj_hex_features[:, 0]
    adj_dists = adj_hex_features[:, 1]
    masked_dists = jnp.where(adj_is_floor > 0.5, adj_dists, 999.0)
    best_adj_dist = jnp.min(masked_dists)
    best_adj_dist_norm = jnp.minimum(best_adj_dist, 1.0)

    best_mask = (masked_dists == best_adj_dist).astype(jnp.float32)
    best_mask_sum = jnp.maximum(jnp.sum(best_mask), 1.0)
    best_adj_dy = jnp.sum(adj_hex_features[:, 2] * best_mask) / best_mask_sum
    best_adj_dx = jnp.sum(adj_hex_features[:, 3] * best_mask) / best_mask_sum

    # Phase-gated putdown target: when holding, guide toward best adj-hex floor tile
    putdown_target_dy = phase * best_adj_dy + (1.0 - phase) * dy_to_blue_pyr
    putdown_target_dx = phase * best_adj_dx + (1.0 - phase) * dx_to_blue_pyr
    putdown_target_dist = phase * best_adj_dist_norm + (1.0 - phase) * dist_to_blue_pyr

    # Local neighborhood scan (3x3 around agent)
    neighbor_offsets = jnp.array([[-1,-1],[-1,0],[-1,1],[0,-1],[0,1],[1,-1],[1,0],[1,1]], dtype=jnp.int32)

    def get_neighbor_features(offset):
        ny = jnp.clip(state.agent.position[0].astype(jnp.int32) + offset[0], 0, H - 1)
        nx = jnp.clip(state.agent.position[1].astype(jnp.int32) + offset[1], 0, W - 1)
        tid = grid[ny, nx, 0]
        cid = grid[ny, nx, 1]
        is_blue_pyr = ((tid == PYRAMID) & (cid == BLUE)).astype(jnp.float32)
        is_yellow_hex = ((tid == HEX) & (cid == YELLOW)).astype(jnp.float32)
        is_floor = (tid == FLOOR).astype(jnp.float32)
        ny_f = ny.astype(jnp.float32)
        nx_f = nx.astype(jnp.float32)
        dist_to_hex_n = (jnp.abs(ny_f - yellow_hex_y) + jnp.abs(nx_f - yellow_hex_x)) / (H_f + W_f - 2)
        return jnp.array([is_blue_pyr, is_yellow_hex, is_floor, dist_to_hex_n])

    neighbor_features = jax.vmap(get_neighbor_features)(neighbor_offsets)  # (8, 4)
    neighbor_flat = neighbor_features.reshape(-1)  # 32

    obs = jnp.concatenate([
        jnp.array([agent_y_norm, agent_x_norm]),                           # 2
        dir_oh,                                                             # 4
        pocket_tile_oh,                                                     # 13
        pocket_color_oh,                                                    # 12
        jnp.array([holding_green_ball, holding_blue_pyr, pocket_empty, holding_other]),  # 4
        jnp.array([phase]),                                                 # 1
        # Blue pyramid info
        jnp.array([blue_pyr_exists, blue_pyr_y_norm, blue_pyr_x_norm,
                   dy_to_blue_pyr, dx_to_blue_pyr, dist_to_blue_pyr]),    # 6
        # Yellow hex info
        jnp.array([yellow_hex_exists, yellow_hex_y_norm, yellow_hex_x_norm,
                   dy_to_yellow_hex, dx_to_yellow_hex, dist_to_yellow_hex]),  # 6
        # Green ball on floor info
        jnp.array([green_ball_exists, dist_green_ball_to_hex, green_ball_near_hex]),  # 3
        # Phase-gated guidance (toward current goal)
        jnp.array([phase_dy, phase_dx, phase_dist]),                       # 3
        # Putdown target (best floor tile adjacent to hex)
        jnp.array([putdown_target_dy, putdown_target_dx, putdown_target_dist]),  # 3
        # Putdown readiness
        jnp.array([ready_to_putdown, perfect_putdown_pos, front_adj_to_hex]),  # 3
        # Front tile
        front_tile_oh,                                                      # 13
        front_color_oh,                                                     # 12
        jnp.array([front_is_blue_pyr, front_is_yellow_hex, front_is_floor, front_dist_to_hex]),  # 4
        jnp.array([adj_to_hex_1, near_hex, adj_to_pyr]),                   # 3
        jnp.array([step_norm]),                                             # 1
        neighbor_flat,                                                      # 32
    ], axis=0).astype(jnp.float32)

    return obs  # total: 2+4+13+12+4+1+6+6+3+3+3+3+13+12+4+3+1+32 = 125


def compute_reward(state, action, next_state):
    grid = state.grid
    next_grid = next_state.grid
    H, W = grid.shape[0], grid.shape[1]
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    # --- State flags ---
    was_holding_green_ball = ((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    now_holding_green_ball = ((next_state.agent.pocket[0] == BALL) & (next_state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    pocket_was_empty = (state.agent.pocket[0] == 0).astype(jnp.float32)
    pocket_is_empty_after = (next_state.agent.pocket[0] == 0).astype(jnp.float32)
    was_holding_wrong = ((state.agent.pocket[0] != 0) & ~((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN))).astype(jnp.float32)
    now_holding_wrong = ((next_state.agent.pocket[0] != 0) & ~((next_state.agent.pocket[0] == BALL) & (next_state.agent.pocket[1] == GREEN))).astype(jnp.float32)

    # Key events
    just_picked_up_green_ball = pocket_was_empty * now_holding_green_ball
    placed_green_ball = was_holding_green_ball * pocket_is_empty_after
    just_picked_up_wrong = pocket_was_empty * now_holding_wrong

    # --- Blue pyramid location (current state) ---
    blue_pyr_mask = (grid[:, :, 0] == PYRAMID) & (grid[:, :, 1] == BLUE)
    blue_pyr_count = jnp.sum(blue_pyr_mask).astype(jnp.float32)
    blue_pyr_y = jnp.sum(yy * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)
    blue_pyr_x = jnp.sum(xx * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)
    blue_pyr_exists = jnp.clip(blue_pyr_count, 0.0, 1.0)

    # --- Yellow hex location (current state) ---
    yellow_hex_mask = (grid[:, :, 0] == HEX) & (grid[:, :, 1] == YELLOW)
    yellow_hex_count = jnp.sum(yellow_hex_mask).astype(jnp.float32)
    yellow_hex_y = jnp.sum(yy * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)
    yellow_hex_x = jnp.sum(xx * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)

    # --- Yellow hex location (next state) ---
    next_yellow_hex_mask = (next_grid[:, :, 0] == HEX) & (next_grid[:, :, 1] == YELLOW)
    next_yellow_hex_count = jnp.sum(next_yellow_hex_mask).astype(jnp.float32)
    next_yellow_hex_y = jnp.sum(yy * next_yellow_hex_mask).astype(jnp.float32) / jnp.maximum(next_yellow_hex_count, 1.0)
    next_yellow_hex_x = jnp.sum(xx * next_yellow_hex_mask).astype(jnp.float32) / jnp.maximum(next_yellow_hex_count, 1.0)

    # --- Green ball on floor in next state ---
    next_green_ball_mask = (next_grid[:, :, 0] == BALL) & (next_grid[:, :, 1] == GREEN)
    next_green_ball_count = jnp.sum(next_green_ball_mask).astype(jnp.float32)
    next_green_ball_y = jnp.sum(yy * next_green_ball_mask).astype(jnp.float32) / jnp.maximum(next_green_ball_count, 1.0)
    next_green_ball_x = jnp.sum(xx * next_green_ball_mask).astype(jnp.float32) / jnp.maximum(next_green_ball_count, 1.0)
    ball_on_floor_after = jnp.clip(next_green_ball_count, 0.0, 1.0)

    max_dist = H_f + W_f

    # Agent positions
    agent_y = state.agent.position[0].astype(jnp.float32)
    agent_x = state.agent.position[1].astype(jnp.float32)
    next_agent_y = next_state.agent.position[0].astype(jnp.float32)
    next_agent_x = next_state.agent.position[1].astype(jnp.float32)

    # Distances
    dist_to_pyr = jnp.abs(blue_pyr_y - agent_y) + jnp.abs(blue_pyr_x - agent_x)
    dist_to_hex = jnp.abs(yellow_hex_y - agent_y) + jnp.abs(yellow_hex_x - agent_x)
    dist_to_pyr_next = jnp.abs(blue_pyr_y - next_agent_y) + jnp.abs(blue_pyr_x - next_agent_x)
    dist_to_hex_next = jnp.abs(yellow_hex_y - next_agent_y) + jnp.abs(yellow_hex_x - next_agent_x)

    # =========================================================
    # STRUCTURALLY DIFFERENT REWARD DESIGN
    #
    # Root problem: all previous designs have farmable rewards because:
    # 1. Potential shaping creates a jump at pickup that can be exploited
    # 2. Per-step or holding bonuses accumulate without task completion
    #
    # NEW DESIGN: Pure phase-separated distance shaping with NO cross-phase jumps
    # + Large sparse success reward
    # + Pickup only rewarded when near hex (not farmable from far away)
    #
    # Key anti-farming mechanism:
    # - Phase 0 shaping: ONLY fires when still in phase 0 (empty pocket)
    # - Phase 1 shaping: ONLY fires when still in phase 1 (holding green ball)
    # - Pickup gives NO bonus unless agent is already near hex
    # - Drop gives large penalty unless near hex
    # - Net of pickup-then-drop-far: strongly negative
    # - Net of pickup-then-drop-near: small (but this is progress!)
    # =========================================================

    # Phase 0: approach pyramid (only when staying in phase 0)
    still_in_phase0 = pocket_was_empty * pocket_is_empty_after * blue_pyr_exists
    pyr_dist_improvement = (dist_to_pyr - dist_to_pyr_next) / max_dist
    phase0_shaping = still_in_phase0 * pyr_dist_improvement * 3.0

    # Phase 1: approach hex (only when staying in phase 1)
    still_in_phase1 = was_holding_green_ball * now_holding_green_ball
    hex_dist_improvement = (dist_to_hex - dist_to_hex_next) / max_dist
    phase1_shaping = still_in_phase1 * hex_dist_improvement * 3.0

    # =========================================================
    # SUCCESS REWARD
    # =========================================================
    dist_ball_to_hex = (jnp.abs(next_green_ball_y - next_yellow_hex_y) +
                        jnp.abs(next_green_ball_x - next_yellow_hex_x))
    near_hex_ball = (dist_ball_to_hex <= 2.0).astype(jnp.float32)

    # Very large success reward
    success_reward = 50.0 * placed_green_ball * near_hex_ball * ball_on_floor_after

    # =========================================================
    # ANTI-FARMING: Conditional pickup bonus
    # Only reward pickup when agent is near the hex!
    # This makes farming impossible: to get the bonus, agent must be near hex,
    # which means they're already in a good position to place.
    # Farming (pickup far from hex, drop, repeat) gives ZERO bonus.
    # =========================================================
    agent_near_hex_now = (dist_to_hex <= 3.0).astype(jnp.float32)
    # Pickup bonus only when near hex - this is NOT farmable from far away
    conditional_pickup_bonus = 3.0 * just_picked_up_green_ball * agent_near_hex_now

    # =========================================================
    # BAD DROP PENALTY: Dropping far from hex
    # Must be large enough to discourage farming
    # =========================================================
    not_near_hex_ball = 1.0 - near_hex_ball
    dist_ball_to_hex_norm = jnp.minimum(dist_ball_to_hex / max_dist, 1.0)
    # Flat penalty + graded penalty
    bad_drop_penalty = placed_green_ball * not_near_hex_ball * ball_on_floor_after * (
        -5.0 - 5.0 * dist_ball_to_hex_norm
    )

    # =========================================================
    # WRONG PICKUP PENALTY
    # =========================================================
    wrong_pickup_penalty = -2.0 * just_picked_up_wrong

    # =========================================================
    # PROXIMITY BONUS: Small reward for being near hex while holding
    # This is NOT per-step, only fires when agent MOVES closer
    # (already captured by phase1_shaping, but add adjacency milestone)
    # =========================================================
    # Milestone: first time agent with green ball gets within 2 of hex
    # We can't track "first time" without state, so use a proximity bonus
    # that's only worth collecting once (approaching hex gives reward,
    # moving away gives penalty via shaping)
    agent_adj_to_hex_now = (dist_to_hex <= 2.0).astype(jnp.float32)
    agent_adj_to_hex_next = (dist_to_hex_next <= 2.0).astype(jnp.float32)
    # Bonus for entering hex adjacency while holding green ball
    entered_hex_adj = still_in_phase1 * (1.0 - agent_adj_to_hex_now) * agent_adj_to_hex_next
    hex_adjacency_bonus = 2.0 * entered_hex_adj

    total_reward = (phase0_shaping +
                    phase1_shaping +
                    conditional_pickup_bonus +
                    success_reward +
                    bad_drop_penalty +
                    wrong_pickup_penalty +
                    hex_adjacency_bonus)

    return total_reward.astype(jnp.float32)
