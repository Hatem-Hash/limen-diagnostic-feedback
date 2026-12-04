"""
Best MDP Interface — evolved by LIMEN

Task:         Pick up the blue pyramid (transforms to green ball), place near yellow hex.
Success rate: 92%
Obs dim:      106
Generation:   3
Iteration:    30
Mode:         full
"""

import jax
import jax.numpy as jnp

# Tile and color constants
EMPTY = 0
FLOOR = 1
WALL = 2
BALL = 3
SQUARE = 4
PYRAMID = 5
GOAL = 6
KEY = 7
DOOR_LOCKED = 8
DOOR_CLOSED = 9
DOOR_OPEN = 10
HEX = 11
STAR = 12

RED = 1
GREEN = 2
BLUE = 3
PURPLE = 4
YELLOW = 5
GREY = 6
BLACK = 7
ORANGE = 8
WHITE = 9
BROWN = 10
PINK = 11

DIRECTIONS = jnp.array([(-1, 0), (0, 1), (1, 0), (0, -1)], dtype=jnp.int32)


def get_observation(state):
    H, W = state.grid.shape[:2]
    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    agent_y = state.agent.position[0].astype(jnp.float32)
    agent_x = state.agent.position[1].astype(jnp.float32)
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)
    norm_agent_y = agent_y / jnp.maximum(H_f - 1, 1)
    norm_agent_x = agent_x / jnp.maximum(W_f - 1, 1)
    dir_oh = jax.nn.one_hot(state.agent.direction, 4)

    max_d = jnp.maximum(H_f + W_f - 2, 1)

    # Pocket info
    pocket_empty = (state.agent.pocket[0] == 0).astype(jnp.float32)
    holding_green_ball = ((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    pocket_tile_oh = jax.nn.one_hot(state.agent.pocket[0].astype(jnp.int32), 13)
    pocket_color_oh = jax.nn.one_hot(state.agent.pocket[1].astype(jnp.int32), 12)

    # Blue pyramid location
    blue_pyramid_mask = (state.grid[:, :, 0] == PYRAMID) & (state.grid[:, :, 1] == BLUE)
    bp_count = jnp.sum(blue_pyramid_mask).astype(jnp.float32)
    bp_mean_y = jnp.sum(yy * blue_pyramid_mask) / jnp.maximum(bp_count, 1.0)
    bp_mean_x = jnp.sum(xx * blue_pyramid_mask) / jnp.maximum(bp_count, 1.0)
    norm_bp_y = bp_mean_y / jnp.maximum(H_f - 1, 1)
    norm_bp_x = bp_mean_x / jnp.maximum(W_f - 1, 1)
    bp_exists = jnp.minimum(bp_count, 1.0)

    # Yellow hex location
    yellow_hex_mask = (state.grid[:, :, 0] == HEX) & (state.grid[:, :, 1] == YELLOW)
    yh_count = jnp.sum(yellow_hex_mask).astype(jnp.float32)
    yh_mean_y = jnp.sum(yy * yellow_hex_mask) / jnp.maximum(yh_count, 1.0)
    yh_mean_x = jnp.sum(xx * yellow_hex_mask) / jnp.maximum(yh_count, 1.0)
    norm_yh_y = yh_mean_y / jnp.maximum(H_f - 1, 1)
    norm_yh_x = yh_mean_x / jnp.maximum(W_f - 1, 1)
    yh_exists = jnp.minimum(yh_count, 1.0)

    # Green ball in world (placed)
    green_ball_mask = (state.grid[:, :, 0] == BALL) & (state.grid[:, :, 1] == GREEN)
    gb_count = jnp.sum(green_ball_mask).astype(jnp.float32)
    gb_mean_y = jnp.sum(yy * green_ball_mask) / jnp.maximum(gb_count, 1.0)
    gb_mean_x = jnp.sum(xx * green_ball_mask) / jnp.maximum(gb_count, 1.0)
    norm_gb_y = gb_mean_y / jnp.maximum(H_f - 1, 1)
    norm_gb_x = gb_mean_x / jnp.maximum(W_f - 1, 1)
    gb_exists = jnp.minimum(gb_count, 1.0)

    # Raw distances
    dist_to_bp_raw = jnp.abs(agent_y - bp_mean_y) + jnp.abs(agent_x - bp_mean_x)
    dist_to_yh_raw = jnp.abs(agent_y - yh_mean_y) + jnp.abs(agent_x - yh_mean_x)
    dist_gb_to_yh_raw = jnp.abs(gb_mean_y - yh_mean_y) + jnp.abs(gb_mean_x - yh_mean_x)

    # Relative positions (signed, normalized)
    rel_bp_dy = (bp_mean_y - agent_y) / jnp.maximum(H_f - 1, 1)
    rel_bp_dx = (bp_mean_x - agent_x) / jnp.maximum(W_f - 1, 1)
    rel_yh_dy = (yh_mean_y - agent_y) / jnp.maximum(H_f - 1, 1)
    rel_yh_dx = (yh_mean_x - agent_x) / jnp.maximum(W_f - 1, 1)
    rel_gb_dy = (gb_mean_y - agent_y) / jnp.maximum(H_f - 1, 1)
    rel_gb_dx = (gb_mean_x - agent_x) / jnp.maximum(W_f - 1, 1)

    # Normalized distances
    dist_to_bp = dist_to_bp_raw / max_d * bp_exists
    dist_to_yh = dist_to_yh_raw / max_d
    dist_gb_to_yh = dist_gb_to_yh_raw / max_d

    # Front tile
    dy = DIRECTIONS[state.agent.direction][0]
    dx = DIRECTIONS[state.agent.direction][1]
    front_y = jnp.clip(state.agent.position[0].astype(jnp.int32) + dy, 0, H - 1)
    front_x = jnp.clip(state.agent.position[1].astype(jnp.int32) + dx, 0, W - 1)
    front_tile_id = state.grid[front_y, front_x, 0].astype(jnp.int32)
    front_tile_color = state.grid[front_y, front_x, 1].astype(jnp.int32)
    front_is_bp = ((front_tile_id == PYRAMID) & (state.grid[front_y, front_x, 1] == BLUE)).astype(jnp.float32)
    front_is_yh = ((front_tile_id == HEX) & (state.grid[front_y, front_x, 1] == YELLOW)).astype(jnp.float32)
    front_is_floor = (front_tile_id == FLOOR).astype(jnp.float32)
    front_tile_oh = jax.nn.one_hot(front_tile_id, 13)
    front_color_oh = jax.nn.one_hot(front_tile_color, 12)

    # Phase indicators
    phase_pickup = pocket_empty * bp_exists
    phase_carry = holding_green_ball
    phase_done = gb_exists * (1.0 - holding_green_ball)

    step_norm = state.step_num.astype(jnp.float32) / 255.0

    # Adjacency signals
    adj_to_yh_1 = (dist_to_yh_raw <= 1.0).astype(jnp.float32)
    adj_to_yh_2 = (dist_to_yh_raw <= 2.0).astype(jnp.float32)
    adj_to_yh_3 = (dist_to_yh_raw <= 3.0).astype(jnp.float32)
    adj_to_bp_1 = (dist_to_bp_raw <= 1.0).astype(jnp.float32)
    adj_to_bp_2 = (dist_to_bp_raw <= 2.0).astype(jnp.float32)

    # Placed green ball near yellow hex
    gb_near_yh_1 = (dist_gb_to_yh_raw <= 1.0).astype(jnp.float32) * gb_exists
    gb_near_yh_2 = (dist_gb_to_yh_raw <= 2.0).astype(jnp.float32) * gb_exists

    # Layout: relative position between yh and bp
    rel_yh_to_bp_dy = (yh_mean_y - bp_mean_y) / jnp.maximum(H_f - 1, 1)
    rel_yh_to_bp_dx = (yh_mean_x - bp_mean_x) / jnp.maximum(W_f - 1, 1)

    # Facing signals
    face_dy = DIRECTIONS[state.agent.direction][0].astype(jnp.float32)
    face_dx = DIRECTIONS[state.agent.direction][1].astype(jnp.float32)
    dot_bp = face_dy * (bp_mean_y - agent_y) + face_dx * (bp_mean_x - agent_x)
    facing_bp = (dot_bp > 0).astype(jnp.float32) * bp_exists
    dot_yh = face_dy * (yh_mean_y - agent_y) + face_dx * (yh_mean_x - agent_x)
    facing_yh = (dot_yh > 0).astype(jnp.float32)

    # Effective target navigation signal
    target_y = jax.lax.select(holding_green_ball > 0.5, yh_mean_y, bp_mean_y)
    target_x = jax.lax.select(holding_green_ball > 0.5, yh_mean_x, bp_mean_x)
    rel_target_dy = (target_y - agent_y) / jnp.maximum(H_f - 1, 1)
    rel_target_dx = (target_x - agent_x) / jnp.maximum(W_f - 1, 1)
    dist_to_target = (jnp.abs(agent_y - target_y) + jnp.abs(agent_x - target_x)) / max_d
    inv_dist_to_target = 1.0 - jnp.minimum(dist_to_target, 1.0)

    # Can pickup / can place signals
    can_pickup = front_is_bp * pocket_empty
    can_place_near_hex = holding_green_ball * adj_to_yh_2

    # Front tile distance to yellow hex (for placement guidance)
    front_to_yh_dist = jnp.abs(jnp.float32(front_y) - yh_mean_y) + jnp.abs(jnp.float32(front_x) - yh_mean_x)
    front_adj_to_yh = (front_to_yh_dist <= 1.0).astype(jnp.float32)
    ready_to_place = front_is_floor * front_adj_to_yh * holding_green_ball

    # Inverse distance signals
    inv_dist_to_bp = jax.lax.select(bp_exists > 0.5, 1.0 - jnp.minimum(dist_to_bp_raw / max_d, 1.0), jnp.float32(0.0))
    inv_dist_to_yh = 1.0 - jnp.minimum(dist_to_yh_raw / max_d, 1.0)

    # Normalized target direction (unit vector toward target)
    target_dy = target_y - agent_y
    target_dx = target_x - agent_x
    target_dist_raw = jnp.abs(target_dy) + jnp.abs(target_dx)
    norm_target_dy = target_dy / jnp.maximum(target_dist_raw, 1.0)
    norm_target_dx = target_dx / jnp.maximum(target_dist_raw, 1.0)

    obs = jnp.concatenate([
        jnp.array([norm_agent_y, norm_agent_x], dtype=jnp.float32),               # 2
        dir_oh.astype(jnp.float32),                                                 # 4
        jnp.array([pocket_empty, holding_green_ball], dtype=jnp.float32),          # 2
        pocket_tile_oh.astype(jnp.float32),                                         # 13
        pocket_color_oh.astype(jnp.float32),                                        # 12
        jnp.array([norm_bp_y, norm_bp_x, bp_exists], dtype=jnp.float32),           # 3
        jnp.array([norm_yh_y, norm_yh_x, yh_exists], dtype=jnp.float32),           # 3
        jnp.array([norm_gb_y, norm_gb_x, gb_exists], dtype=jnp.float32),           # 3
        jnp.array([rel_bp_dy, rel_bp_dx], dtype=jnp.float32),                      # 2
        jnp.array([rel_yh_dy, rel_yh_dx], dtype=jnp.float32),                      # 2
        jnp.array([rel_gb_dy, rel_gb_dx], dtype=jnp.float32),                      # 2
        jnp.array([dist_to_bp, dist_to_yh, dist_gb_to_yh], dtype=jnp.float32),    # 3
        jnp.array([inv_dist_to_bp, inv_dist_to_yh], dtype=jnp.float32),            # 2
        front_tile_oh.astype(jnp.float32),                                          # 13
        front_color_oh.astype(jnp.float32),                                         # 12
        jnp.array([front_is_bp, front_is_yh, front_is_floor], dtype=jnp.float32),  # 3
        jnp.array([phase_pickup, phase_carry, phase_done], dtype=jnp.float32),     # 3
        jnp.array([adj_to_yh_1, adj_to_yh_2, adj_to_yh_3], dtype=jnp.float32),   # 3
        jnp.array([adj_to_bp_1, adj_to_bp_2], dtype=jnp.float32),                 # 2
        jnp.array([gb_near_yh_1, gb_near_yh_2], dtype=jnp.float32),               # 2
        jnp.array([rel_yh_to_bp_dy, rel_yh_to_bp_dx], dtype=jnp.float32),         # 2
        jnp.array([facing_bp, facing_yh], dtype=jnp.float32),                      # 2
        jnp.array([rel_target_dy, rel_target_dx, dist_to_target, inv_dist_to_target], dtype=jnp.float32),  # 4
        jnp.array([can_pickup, can_place_near_hex], dtype=jnp.float32),            # 2
        jnp.array([ready_to_place, front_adj_to_yh], dtype=jnp.float32),           # 2
        jnp.array([norm_target_dy, norm_target_dx], dtype=jnp.float32),            # 2
        jnp.array([step_norm], dtype=jnp.float32),                                  # 1
    ])
    return obs.astype(jnp.float32)


def compute_reward(state, action, next_state):
    H, W = state.grid.shape[:2]
    max_dist = jnp.maximum(jnp.float32(H + W - 2), 1.0)

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    agent_y = state.agent.position[0].astype(jnp.float32)
    agent_x = state.agent.position[1].astype(jnp.float32)
    next_agent_y = next_state.agent.position[0].astype(jnp.float32)
    next_agent_x = next_state.agent.position[1].astype(jnp.float32)

    # Yellow hex — stable landmark (use whichever state has it)
    yellow_hex_mask_s = (state.grid[:, :, 0] == HEX) & (state.grid[:, :, 1] == YELLOW)
    yellow_hex_mask_ns = (next_state.grid[:, :, 0] == HEX) & (next_state.grid[:, :, 1] == YELLOW)
    yh_count_s = jnp.sum(yellow_hex_mask_s).astype(jnp.float32)
    yh_count_ns = jnp.sum(yellow_hex_mask_ns).astype(jnp.float32)
    yh_mask = jax.lax.select(yh_count_s >= yh_count_ns, yellow_hex_mask_s, yellow_hex_mask_ns)
    yh_count = jnp.sum(yh_mask).astype(jnp.float32)
    yh_mean_y = jnp.sum(yy * yh_mask) / jnp.maximum(yh_count, 1.0)
    yh_mean_x = jnp.sum(xx * yh_mask) / jnp.maximum(yh_count, 1.0)

    # Blue pyramid in current state
    blue_pyramid_mask = (state.grid[:, :, 0] == PYRAMID) & (state.grid[:, :, 1] == BLUE)
    bp_count = jnp.sum(blue_pyramid_mask).astype(jnp.float32)
    bp_mean_y = jnp.sum(yy * blue_pyramid_mask) / jnp.maximum(bp_count, 1.0)
    bp_mean_x = jnp.sum(xx * blue_pyramid_mask) / jnp.maximum(bp_count, 1.0)

    # State transitions
    was_empty = (state.agent.pocket[0] == 0)
    was_holding_gb = (state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)
    now_holding_gb = (next_state.agent.pocket[0] == BALL) & (next_state.agent.pocket[1] == GREEN)
    now_empty = (next_state.agent.pocket[0] == 0)

    just_picked_up = (was_empty & now_holding_gb).astype(jnp.float32)
    just_placed = (was_holding_gb & now_empty).astype(jnp.float32)

    # Green ball placed in next state
    next_gb_mask = (next_state.grid[:, :, 0] == BALL) & (next_state.grid[:, :, 1] == GREEN)
    next_gb_count = jnp.sum(next_gb_mask).astype(jnp.float32)
    next_gb_mean_y = jnp.sum(yy * next_gb_mask) / jnp.maximum(next_gb_count, 1.0)
    next_gb_mean_x = jnp.sum(xx * next_gb_mask) / jnp.maximum(next_gb_count, 1.0)

    # Distance from placed green ball to yellow hex
    dist_gb_to_yh = jnp.abs(next_gb_mean_y - yh_mean_y) + jnp.abs(next_gb_mean_x - yh_mean_x)

    # Success condition: placed green ball adjacent to yellow hex (Manhattan distance <= 1)
    success = (just_placed * (dist_gb_to_yh <= 1.0)).astype(jnp.float32)

    # ---- Phase 1: approach blue pyramid (when not holding anything and bp exists) ----
    not_holding = was_empty.astype(jnp.float32)
    prev_dist_to_bp = jnp.abs(agent_y - bp_mean_y) + jnp.abs(agent_x - bp_mean_x)
    next_dist_to_bp = jnp.abs(next_agent_y - bp_mean_y) + jnp.abs(next_agent_x - bp_mean_x)
    approach_bp = not_holding * bp_count * (prev_dist_to_bp - next_dist_to_bp) / max_dist

    # ---- Phase 2: approach yellow hex (when holding green ball) ----
    holding_gb = was_holding_gb.astype(jnp.float32)
    prev_dist_to_yh = jnp.abs(agent_y - yh_mean_y) + jnp.abs(agent_x - yh_mean_x)
    next_dist_to_yh = jnp.abs(next_agent_y - yh_mean_y) + jnp.abs(next_agent_x - yh_mean_x)
    approach_yh = holding_gb * (prev_dist_to_yh - next_dist_to_yh) / max_dist

    # ---- Milestone bonuses ----
    pickup_bonus = just_picked_up * 2.0
    success_bonus = success * 10.0

    # ---- Penalty for placing far from yellow hex ----
    bad_place = just_placed * (1.0 - success) * (-3.0)

    # ---- Continuous proximity bonus when holding green ball near yellow hex ----
    proximity_bonus = holding_gb * jnp.maximum(0.0, 1.0 - prev_dist_to_yh / max_dist) * 0.05

    # ---- Extra bonus for being adjacent to hex while holding ----
    adj_holding_bonus = holding_gb * (prev_dist_to_yh <= 2.0).astype(jnp.float32) * 0.02

    # ---- Stronger bonus for being right next to hex while holding ----
    very_adj_holding_bonus = holding_gb * (prev_dist_to_yh <= 1.0).astype(jnp.float32) * 0.05

    # ---- Potential-based shaping: unified target approach ----
    prev_dist_to_target = jax.lax.select(was_empty, prev_dist_to_bp, prev_dist_to_yh)
    next_dist_to_target = jax.lax.select(was_empty, next_dist_to_bp, next_dist_to_yh)
    potential_shaping = (prev_dist_to_target - next_dist_to_target) / max_dist * 0.1

    # ---- Graduated placement quality reward ----
    place_quality = just_placed * jnp.maximum(0.0, 3.0 - dist_gb_to_yh) * 0.5

    # ---- Penalty for putdown action when far from hex (discourage random drops) ----
    action_putdown = (action == 4).astype(jnp.float32)
    far_from_yh = (prev_dist_to_yh > 3.0).astype(jnp.float32)
    bad_putdown_penalty = action_putdown * holding_gb * far_from_yh * (-0.5)

    # ---- Bonus for being in position to place (adjacent to hex, holding ball) ----
    placement_ready_bonus = holding_gb * (prev_dist_to_yh <= 1.5).astype(jnp.float32) * 0.03

    # ---- Extra incentive: reward improvement in distance when holding and close ----
    # When very close to hex while holding, amplify the approach reward
    close_approach_amplifier = holding_gb * (prev_dist_to_yh <= 3.0).astype(jnp.float32) * approach_yh * 1.0

    reward = (
        approach_bp * 0.15 +
        approach_yh * 0.35 +
        pickup_bonus +
        success_bonus +
        bad_place +
        proximity_bonus +
        adj_holding_bonus +
        very_adj_holding_bonus +
        potential_shaping +
        place_quality +
        bad_putdown_penalty +
        placement_ready_bonus +
        close_approach_amplifier
    )

    return reward.astype(jnp.float32)
