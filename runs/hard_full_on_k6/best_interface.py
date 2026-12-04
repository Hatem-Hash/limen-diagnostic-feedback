"""
Best MDP Interface — evolved by LIMEN

Task:         Pick up the blue pyramid (transforms to green ball), place near yellow hex.
Success rate: 17%
Obs dim:      110
Generation:   3
Iteration:    30
Mode:         full
"""

import jax
import jax.numpy as jnp

# Tile and color constants
FLOOR = 1
WALL = 2
BALL = 3
PYRAMID = 5
HEX = 11

GREEN = 2
BLUE = 3
YELLOW = 5

DIRECTIONS = jnp.array([(-1, 0), (0, 1), (1, 0), (0, -1)], dtype=jnp.int32)


def get_observation(state):
    H, W = state.grid.shape[:2]
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)
    max_d = H_f + W_f - 2.0

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    # Agent position and direction
    agent_y = state.agent.position[0].astype(jnp.float32)
    agent_x = state.agent.position[1].astype(jnp.float32)
    agent_y_norm = agent_y / (H_f - 1)
    agent_x_norm = agent_x / (W_f - 1)
    dir_oh = jax.nn.one_hot(state.agent.direction, 4)

    # Pocket state
    pocket_tile_oh = jax.nn.one_hot(state.agent.pocket[0].astype(jnp.int32), 13)
    pocket_color_oh = jax.nn.one_hot(state.agent.pocket[1].astype(jnp.int32), 12)
    pocket_empty = (state.agent.pocket[0] == 0).astype(jnp.float32)
    holding_green_ball = (
        (state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)
    ).astype(jnp.float32)
    holding_wrong = ((state.agent.pocket[0] != 0).astype(jnp.float32) * (1.0 - holding_green_ball))

    # Blue pyramid location
    bp_mask = (state.grid[:, :, 0] == PYRAMID) & (state.grid[:, :, 1] == BLUE)
    bp_count = jnp.sum(bp_mask).astype(jnp.float32)
    bp_y = jnp.sum(yy * bp_mask).astype(jnp.float32) / jnp.maximum(bp_count, 1.0)
    bp_x = jnp.sum(xx * bp_mask).astype(jnp.float32) / jnp.maximum(bp_count, 1.0)
    bp_exists = jnp.clip(bp_count, 0.0, 1.0)
    bp_y_norm = bp_y / (H_f - 1)
    bp_x_norm = bp_x / (W_f - 1)

    # Yellow hex location
    yh_mask = (state.grid[:, :, 0] == HEX) & (state.grid[:, :, 1] == YELLOW)
    yh_count = jnp.sum(yh_mask).astype(jnp.float32)
    yh_y = jnp.sum(yy * yh_mask).astype(jnp.float32) / jnp.maximum(yh_count, 1.0)
    yh_x = jnp.sum(xx * yh_mask).astype(jnp.float32) / jnp.maximum(yh_count, 1.0)
    yh_exists = jnp.clip(yh_count, 0.0, 1.0)
    yh_y_norm = yh_y / (H_f - 1)
    yh_x_norm = yh_x / (W_f - 1)

    # Green ball on ground (after being dropped)
    gb_mask = (state.grid[:, :, 0] == BALL) & (state.grid[:, :, 1] == GREEN)
    gb_count = jnp.sum(gb_mask).astype(jnp.float32)
    gb_y = jnp.sum(yy * gb_mask).astype(jnp.float32) / jnp.maximum(gb_count, 1.0)
    gb_x = jnp.sum(xx * gb_mask).astype(jnp.float32) / jnp.maximum(gb_count, 1.0)
    gb_exists = jnp.clip(gb_count, 0.0, 1.0)
    gb_y_norm = gb_y / (H_f - 1)
    gb_x_norm = gb_x / (W_f - 1)

    # Distances (normalized)
    dist_to_bp = (jnp.abs(agent_y - bp_y) + jnp.abs(agent_x - bp_x)) / max_d
    dist_to_yh = (jnp.abs(agent_y - yh_y) + jnp.abs(agent_x - yh_x)) / max_d
    dist_gb_to_yh = (jnp.abs(gb_y - yh_y) + jnp.abs(gb_x - yh_x)) / max_d
    dist_to_gb = (jnp.abs(agent_y - gb_y) + jnp.abs(agent_x - gb_x)) / max_d

    # Relative vectors
    rel_bp_y = (bp_y - agent_y) / max_d
    rel_bp_x = (bp_x - agent_x) / max_d
    rel_yh_y = (yh_y - agent_y) / max_d
    rel_yh_x = (yh_x - agent_x) / max_d
    rel_gb_yh_y = (yh_y - gb_y) / max_d
    rel_gb_yh_x = (yh_x - gb_x) / max_d

    # Front tile
    dy = DIRECTIONS[state.agent.direction][0]
    dx = DIRECTIONS[state.agent.direction][1]
    front_y = jnp.clip(state.agent.position[0].astype(jnp.int32) + dy, 0, H - 1)
    front_x = jnp.clip(state.agent.position[1].astype(jnp.int32) + dx, 0, W - 1)
    front_tile_id = state.grid[front_y, front_x, 0]
    front_tile_color = state.grid[front_y, front_x, 1]

    front_is_bp = ((front_tile_id == PYRAMID) & (front_tile_color == BLUE)).astype(jnp.float32)
    front_is_yh = ((front_tile_id == HEX) & (front_tile_color == YELLOW)).astype(jnp.float32)
    front_is_floor = (front_tile_id == FLOOR).astype(jnp.float32)
    front_is_gb = ((front_tile_id == BALL) & (front_tile_color == GREEN)).astype(jnp.float32)
    front_tile_oh = jax.nn.one_hot(front_tile_id.astype(jnp.int32), 13)
    front_color_oh = jax.nn.one_hot(front_tile_color.astype(jnp.int32), 12)

    # Phase indicators
    phase0 = bp_exists * (1.0 - holding_green_ball)
    phase1 = holding_green_ball
    gb_near_yh_bool = (jnp.abs(gb_y - yh_y) + jnp.abs(gb_x - yh_x)) <= 2.0
    phase2 = gb_exists * (1.0 - holding_green_ball) * gb_near_yh_bool.astype(jnp.float32)

    # Adjacency
    adj_to_bp = ((jnp.abs(agent_y - bp_y) + jnp.abs(agent_x - bp_x)) <= 1.0).astype(jnp.float32)
    adj_to_yh = ((jnp.abs(agent_y - yh_y) + jnp.abs(agent_x - yh_x)) <= 1.0).astype(jnp.float32)
    near_yh_to_place = ((jnp.abs(agent_y - yh_y) + jnp.abs(agent_x - yh_x)) <= 2.0).astype(jnp.float32)
    can_place_near_yh = front_is_floor * holding_green_ball * near_yh_to_place

    # Action readiness signals
    should_pickup_now = front_is_bp * phase0
    should_putdown_now = can_place_near_yh

    # Progress indicators
    phase0_progress = (1.0 - dist_to_bp) * phase0
    phase1_progress = (1.0 - dist_to_yh) * phase1

    # Step progress
    step_norm = state.step_num.astype(jnp.float32) / 255.0

    # Neighbor features (4 directions)
    neighbor_features = []
    for d in range(4):
        ny = jnp.clip(state.agent.position[0].astype(jnp.int32) + DIRECTIONS[d][0], 0, H - 1)
        nx = jnp.clip(state.agent.position[1].astype(jnp.int32) + DIRECTIONS[d][1], 0, W - 1)
        n_tile = state.grid[ny, nx, 0]
        n_color = state.grid[ny, nx, 1]
        is_bp = ((n_tile == PYRAMID) & (n_color == BLUE)).astype(jnp.float32)
        is_yh = ((n_tile == HEX) & (n_color == YELLOW)).astype(jnp.float32)
        is_floor = (n_tile == FLOOR).astype(jnp.float32)
        is_gb = ((n_tile == BALL) & (n_color == GREEN)).astype(jnp.float32)
        neighbor_features.extend([is_bp, is_yh, is_floor, is_gb])
    neighbor_arr = jnp.array(neighbor_features, dtype=jnp.float32)  # 16

    obs = jnp.concatenate([
        # Agent position and direction (6)
        jnp.array([agent_y_norm, agent_x_norm], dtype=jnp.float32),
        dir_oh.astype(jnp.float32),
        # Pocket state (13+12+3=28)
        pocket_tile_oh.astype(jnp.float32),
        pocket_color_oh.astype(jnp.float32),
        jnp.array([holding_green_ball, pocket_empty, holding_wrong], dtype=jnp.float32),
        # Blue pyramid info (6)
        jnp.array([bp_y_norm, bp_x_norm, bp_exists, rel_bp_y, rel_bp_x, dist_to_bp], dtype=jnp.float32),
        # Yellow hex info (6)
        jnp.array([yh_y_norm, yh_x_norm, yh_exists, rel_yh_y, rel_yh_x, dist_to_yh], dtype=jnp.float32),
        # Green ball on ground info (7)
        jnp.array([gb_y_norm, gb_x_norm, gb_exists, rel_gb_yh_y, rel_gb_yh_x, dist_gb_to_yh, dist_to_gb], dtype=jnp.float32),
        # Front tile (13+12+4=29)
        front_tile_oh.astype(jnp.float32),
        front_color_oh.astype(jnp.float32),
        jnp.array([front_is_bp, front_is_yh, front_is_floor, front_is_gb], dtype=jnp.float32),
        # Phase and adjacency (10)
        jnp.array([phase0, phase1, phase2, adj_to_bp, adj_to_yh, can_place_near_yh,
                   near_yh_to_place, should_pickup_now, should_putdown_now, step_norm], dtype=jnp.float32),
        # Progress signals (2)
        jnp.array([phase0_progress, phase1_progress], dtype=jnp.float32),
        # Neighbor features (16)
        neighbor_arr,
    ])
    # Total: 6+28+6+6+7+29+10+2+16 = 110
    return obs.astype(jnp.float32)


def compute_reward(state, action, next_state):
    H, W = state.grid.shape[:2]
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)
    max_dist = H_f + W_f - 2.0

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    def find_tile(grid, tile_id, color_id):
        mask = (grid[:, :, 0] == tile_id) & (grid[:, :, 1] == color_id)
        count = jnp.sum(mask).astype(jnp.float32)
        y = jnp.sum(yy * mask).astype(jnp.float32) / jnp.maximum(count, 1.0)
        x = jnp.sum(xx * mask).astype(jnp.float32) / jnp.maximum(count, 1.0)
        return y, x, count

    # Current state
    bp_y_s, bp_x_s, bp_count_s = find_tile(state.grid, PYRAMID, BLUE)
    yh_y_s, yh_x_s, yh_count_s = find_tile(state.grid, HEX, YELLOW)
    gb_y_s, gb_x_s, gb_count_s = find_tile(state.grid, BALL, GREEN)

    ay_s = state.agent.position[0].astype(jnp.float32)
    ax_s = state.agent.position[1].astype(jnp.float32)

    holding_gb_s = (
        (state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)
    ).astype(jnp.float32)
    pocket_empty_s = (state.agent.pocket[0] == 0).astype(jnp.float32)

    # Next state
    bp_y_ns, bp_x_ns, bp_count_ns = find_tile(next_state.grid, PYRAMID, BLUE)
    yh_y_ns, yh_x_ns, yh_count_ns = find_tile(next_state.grid, HEX, YELLOW)
    gb_y_ns, gb_x_ns, gb_count_ns = find_tile(next_state.grid, BALL, GREEN)

    ay_ns = next_state.agent.position[0].astype(jnp.float32)
    ax_ns = next_state.agent.position[1].astype(jnp.float32)

    holding_gb_ns = (
        (next_state.agent.pocket[0] == BALL) & (next_state.agent.pocket[1] == GREEN)
    ).astype(jnp.float32)

    bp_on_grid_s = jnp.minimum(bp_count_s, 1.0)
    bp_on_grid_ns = jnp.minimum(bp_count_ns, 1.0)
    gb_on_grid_s = jnp.minimum(gb_count_s, 1.0)
    gb_on_grid_ns = jnp.minimum(gb_count_ns, 1.0)

    # Phase flags
    phase0_s = bp_on_grid_s * (1.0 - holding_gb_s)
    phase0_ns = bp_on_grid_ns * (1.0 - holding_gb_ns)
    phase1_s = holding_gb_s
    phase1_ns = holding_gb_ns

    # =========================================================
    # EVENT DETECTION
    # =========================================================

    # Transformation pickup: blue pyramid disappears AND now holding green ball
    # ONE-TIME per episode (bp permanently gone after pickup)
    bp_disappeared = bp_on_grid_s * (1.0 - bp_on_grid_ns)
    just_transformed = bp_disappeared * holding_gb_ns

    # Re-pickup from ground: green ball was on ground, now picked up, but NOT transformation
    gb_was_on_ground = gb_on_grid_s
    gb_now_in_pocket = holding_gb_ns * (1.0 - holding_gb_s)
    repickup_from_ground = gb_was_on_ground * gb_now_in_pocket * (1.0 - just_transformed)

    # Placement event: was holding green ball, now not holding it
    just_placed = holding_gb_s * (1.0 - holding_gb_ns)
    dist_gb_to_yh_ns = jnp.abs(gb_y_ns - yh_y_ns) + jnp.abs(gb_x_ns - yh_x_ns)
    near_yh_ns = (dist_gb_to_yh_ns <= 2.0).astype(jnp.float32)

    # Wrong pickup: was empty, now holding something that's not green ball
    now_holding_wrong = (next_state.agent.pocket[0] != 0).astype(jnp.float32) * (1.0 - holding_gb_ns)
    wrong_pickup = pocket_empty_s * now_holding_wrong

    # =========================================================
    # SUCCESS REWARD - must dominate everything else
    # The total farmable reward from shaping is bounded by ~2.0 per phase
    # So success at 50.0 completely dominates
    # =========================================================
    success_reward = just_placed * gb_on_grid_ns * near_yh_ns * 50.0

    # =========================================================
    # TRANSFORMATION PICKUP MILESTONE
    # Fires ONCE per episode (bp permanently disappears)
    # Cannot be farmed - bp is gone forever
    # =========================================================
    pickup_milestone = just_transformed * 5.0

    # =========================================================
    # ANTI-FARMING PENALTIES
    # These must make farming loops net-negative
    # =========================================================

    # CRITICAL: Heavy penalty for re-picking up green ball from ground
    # This kills the pickup/drop loop completely
    # Must exceed max shaping benefit from a single pickup event
    # Max shaping per step ~= 1/max_dist ~= 0.1, so 20.0 >> any shaping gain
    repickup_penalty = repickup_from_ground * (-20.0)

    # Penalty for dropping green ball far from yellow hex
    # Makes random dropping unprofitable
    drop_far_penalty = just_placed * gb_on_grid_ns * (1.0 - near_yh_ns) * (-5.0)

    # Penalty for picking up wrong objects (distractors)
    wrong_pickup_penalty = wrong_pickup * (-5.0)

    # =========================================================
    # POTENTIAL-BASED SHAPING
    # Pure potential differences - bounded, anti-farmable by construction
    # Total shaping per phase bounded by scale * 1.0 (max distance normalized)
    # =========================================================

    # Phase 0: approach blue pyramid
    dist_to_bp_s = jnp.abs(ay_s - bp_y_s) + jnp.abs(ax_s - bp_x_s)
    dist_to_bp_ns = jnp.abs(ay_ns - bp_y_ns) + jnp.abs(ax_ns - bp_x_ns)
    phi0_s = -dist_to_bp_s / max_dist
    phi0_ns = -dist_to_bp_ns / max_dist
    # Only apply when BOTH states are in phase0 (not crossing boundary)
    shaping0 = phase0_s * phase0_ns * (phi0_ns - phi0_s) * 2.0

    # Phase 1: approach yellow hex while holding green ball
    dist_to_yh_s = jnp.abs(ay_s - yh_y_s) + jnp.abs(ax_s - yh_x_s)
    dist_to_yh_ns = jnp.abs(ay_ns - yh_y_ns) + jnp.abs(ax_ns - yh_x_ns)
    phi1_s = -dist_to_yh_s / max_dist
    phi1_ns = -dist_to_yh_ns / max_dist
    # Only apply when BOTH states are in phase1
    shaping1 = phase1_s * phase1_ns * (phi1_ns - phi1_s) * 2.0

    # =========================================================
    # TOTAL REWARD
    # No per-step bonuses - these cause reward flooding (D4)
    # No holding bonuses - these are farmable
    # =========================================================
    total_reward = (
        shaping0 +
        shaping1 +
        pickup_milestone +
        repickup_penalty +
        drop_far_penalty +
        wrong_pickup_penalty +
        success_reward
    )

    return total_reward.astype(jnp.float32)
