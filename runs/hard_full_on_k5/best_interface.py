"""
Best MDP Interface — evolved by LIMEN

Task:         Pick up the blue pyramid (transforms to green ball), place near yellow hex.
Success rate: 93%
Obs dim:      63
Generation:   2
Iteration:    30
Mode:         full
"""

import jax
import jax.numpy as jnp

# Tile IDs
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

# Color IDs
COLOR_EMPTY = 0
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
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    # Agent position and direction
    agent_y = state.agent.position[0].astype(jnp.float32)
    agent_x = state.agent.position[1].astype(jnp.float32)
    agent_y_norm = agent_y / (H_f - 1)
    agent_x_norm = agent_x / (W_f - 1)
    dir_oh = jax.nn.one_hot(state.agent.direction, 4)  # (4,)

    # Pocket info
    pocket_empty = (state.agent.pocket[0] == 0).astype(jnp.float32)
    holding_green_ball = ((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    holding_something = (state.agent.pocket[0] != 0).astype(jnp.float32)
    holding_wrong_object = holding_something * (1.0 - holding_green_ball)
    pocket_tile_norm = state.agent.pocket[0].astype(jnp.float32) / 12.0
    pocket_color_norm = state.agent.pocket[1].astype(jnp.float32) / 11.0

    # Blue pyramid location
    blue_pyramid_mask = (state.grid[:, :, 0] == PYRAMID) & (state.grid[:, :, 1] == BLUE)
    bp_count = jnp.sum(blue_pyramid_mask).astype(jnp.float32)
    bp_y = jnp.sum(yy * blue_pyramid_mask).astype(jnp.float32) / jnp.maximum(bp_count, 1.0)
    bp_x = jnp.sum(xx * blue_pyramid_mask).astype(jnp.float32) / jnp.maximum(bp_count, 1.0)
    bp_y_norm = bp_y / (H_f - 1)
    bp_x_norm = bp_x / (W_f - 1)
    bp_exists = jnp.clip(bp_count, 0.0, 1.0)
    bp_rel_y = (bp_y - agent_y) / (H_f - 1)
    bp_rel_x = (bp_x - agent_x) / (W_f - 1)
    bp_dist = (jnp.abs(bp_y - agent_y) + jnp.abs(bp_x - agent_x)) / (H_f + W_f - 2)

    # Yellow hex location
    yellow_hex_mask = (state.grid[:, :, 0] == HEX) & (state.grid[:, :, 1] == YELLOW)
    yh_count = jnp.sum(yellow_hex_mask).astype(jnp.float32)
    yh_y = jnp.sum(yy * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yh_count, 1.0)
    yh_x = jnp.sum(xx * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yh_count, 1.0)
    yh_y_norm = yh_y / (H_f - 1)
    yh_x_norm = yh_x / (W_f - 1)
    yh_exists = jnp.clip(yh_count, 0.0, 1.0)
    yh_rel_y = (yh_y - agent_y) / (H_f - 1)
    yh_rel_x = (yh_x - agent_x) / (W_f - 1)
    yh_dist = (jnp.abs(yh_y - agent_y) + jnp.abs(yh_x - agent_x)) / (H_f + W_f - 2)

    # Front tile info
    dy = DIRECTIONS[state.agent.direction][0]
    dx = DIRECTIONS[state.agent.direction][1]
    front_y = jnp.clip(state.agent.position[0].astype(jnp.int32) + dy, 0, H - 1)
    front_x = jnp.clip(state.agent.position[1].astype(jnp.int32) + dx, 0, W - 1)
    front_tile_id = state.grid[front_y, front_x, 0].astype(jnp.float32) / 12.0
    front_tile_color = state.grid[front_y, front_x, 1].astype(jnp.float32) / 11.0
    front_is_blue_pyramid = ((state.grid[front_y, front_x, 0] == PYRAMID) &
                              (state.grid[front_y, front_x, 1] == BLUE)).astype(jnp.float32)
    front_is_yellow_hex = ((state.grid[front_y, front_x, 0] == HEX) &
                            (state.grid[front_y, front_x, 1] == YELLOW)).astype(jnp.float32)
    front_is_floor = (state.grid[front_y, front_x, 0] == FLOOR).astype(jnp.float32)
    front_is_walkable = (front_is_floor + front_is_blue_pyramid + front_is_yellow_hex +
                         (state.grid[front_y, front_x, 0] == GOAL).astype(jnp.float32) +
                         (state.grid[front_y, front_x, 0] == DOOR_OPEN).astype(jnp.float32))
    front_is_walkable = jnp.clip(front_is_walkable, 0.0, 1.0)

    # All 4 neighboring tiles (up, right, down, left)
    # This gives the agent local context for navigation
    neighbor_info = []
    for d_idx in range(4):
        ny = jnp.clip(state.agent.position[0].astype(jnp.int32) + DIRECTIONS[d_idx][0], 0, H - 1)
        nx = jnp.clip(state.agent.position[1].astype(jnp.int32) + DIRECTIONS[d_idx][1], 0, W - 1)
        n_tile = state.grid[ny, nx, 0]
        n_color = state.grid[ny, nx, 1]
        n_tile_norm = n_tile.astype(jnp.float32) / 12.0
        n_color_norm = n_color.astype(jnp.float32) / 11.0
        n_is_bp = ((n_tile == PYRAMID) & (n_color == BLUE)).astype(jnp.float32)
        n_is_yh = ((n_tile == HEX) & (n_color == YELLOW)).astype(jnp.float32)
        n_is_wall = (n_tile == WALL).astype(jnp.float32)
        neighbor_info.extend([n_tile_norm, n_color_norm, n_is_bp, n_is_yh, n_is_wall])

    neighbor_obs = jnp.array(neighbor_info)  # 4*5 = 20

    # Green ball on ground (after placing)
    green_ball_mask = (state.grid[:, :, 0] == BALL) & (state.grid[:, :, 1] == GREEN)
    gb_count = jnp.sum(green_ball_mask).astype(jnp.float32)
    gb_y = jnp.sum(yy * green_ball_mask).astype(jnp.float32) / jnp.maximum(gb_count, 1.0)
    gb_x = jnp.sum(xx * green_ball_mask).astype(jnp.float32) / jnp.maximum(gb_count, 1.0)
    gb_y_norm = gb_y / (H_f - 1)
    gb_x_norm = gb_x / (W_f - 1)
    gb_exists = jnp.clip(gb_count, 0.0, 1.0)
    gb_to_yh_dist = (jnp.abs(gb_y - yh_y) + jnp.abs(gb_x - yh_x)) / (H_f + W_f - 2)

    # Phase indicators
    phase_need_pickup = pocket_empty * bp_exists
    phase_need_place = holding_green_ball

    # Adjacency features
    adj_to_yh = (jnp.abs(agent_y - yh_y) + jnp.abs(agent_x - yh_x) <= 1.5).astype(jnp.float32)
    adj_to_bp = (jnp.abs(agent_y - bp_y) + jnp.abs(agent_x - bp_x) <= 1.5).astype(jnp.float32)

    # Distance signals gated by phase
    bp_dist_phase1 = bp_dist * phase_need_pickup
    yh_dist_phase2 = yh_dist * phase_need_place

    # Can place: holding green ball AND adjacent to yellow hex
    can_place_near_hex = holding_green_ball * adj_to_yh

    # Directional signal: signed component of agent-to-target vector in agent's facing direction
    # This tells the agent if the target is "ahead" or "behind"
    # Target direction relative to agent (normalized)
    bp_dir_y = jnp.sign(bp_y - agent_y)
    bp_dir_x = jnp.sign(bp_x - agent_x)
    yh_dir_y = jnp.sign(yh_y - agent_y)
    yh_dir_x = jnp.sign(yh_x - agent_x)

    # Agent's facing direction vector
    face_dy = DIRECTIONS[state.agent.direction][0].astype(jnp.float32)
    face_dx = DIRECTIONS[state.agent.direction][1].astype(jnp.float32)

    # Dot product: positive means target is ahead
    bp_ahead = (bp_dir_y * face_dy + bp_dir_x * face_dx)
    yh_ahead = (yh_dir_y * face_dy + yh_dir_x * face_dx)

    # Step progress
    step_norm = state.step_num.astype(jnp.float32) / 255.0

    obs = jnp.concatenate([
        jnp.array([agent_y_norm, agent_x_norm]),               # 2
        dir_oh,                                                   # 4
        jnp.array([pocket_empty, holding_green_ball,
                   holding_wrong_object,
                   pocket_tile_norm, pocket_color_norm]),        # 5
        jnp.array([bp_y_norm, bp_x_norm,
                   bp_rel_y, bp_rel_x,
                   bp_dist, bp_exists]),                         # 6
        jnp.array([yh_y_norm, yh_x_norm,
                   yh_rel_y, yh_rel_x,
                   yh_dist, yh_exists]),                         # 6
        jnp.array([front_tile_id, front_tile_color,
                   front_is_blue_pyramid,
                   front_is_yellow_hex,
                   front_is_floor,
                   front_is_walkable]),                          # 6
        neighbor_obs,                                             # 20
        jnp.array([gb_y_norm, gb_x_norm,
                   gb_exists, gb_to_yh_dist]),                   # 4
        jnp.array([phase_need_pickup, phase_need_place,
                   adj_to_yh, adj_to_bp,
                   bp_dist_phase1, yh_dist_phase2,
                   can_place_near_hex,
                   bp_ahead, yh_ahead,
                   step_norm]),                                  # 10
    ], dtype=jnp.float32)

    return obs  # total: 63 elements


def compute_reward(state, action, next_state):
    H, W = state.grid.shape[:2]
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)
    max_dist = H_f + W_f - 2.0

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    def find_tile_pos(tile_id, color_id, grid):
        mask = (grid[:, :, 0] == tile_id) & (grid[:, :, 1] == color_id)
        count = jnp.sum(mask).astype(jnp.float32)
        mean_y = jnp.sum(yy * mask).astype(jnp.float32) / jnp.maximum(count, 1.0)
        mean_x = jnp.sum(xx * mask).astype(jnp.float32) / jnp.maximum(count, 1.0)
        exists = jnp.clip(count, 0.0, 1.0)
        return mean_y, mean_x, exists

    # Agent positions
    agent_y = state.agent.position[0].astype(jnp.float32)
    agent_x = state.agent.position[1].astype(jnp.float32)
    next_agent_y = next_state.agent.position[0].astype(jnp.float32)
    next_agent_x = next_state.agent.position[1].astype(jnp.float32)

    # Blue pyramid location
    bp_y, bp_x, bp_exists = find_tile_pos(PYRAMID, BLUE, state.grid)

    # Yellow hex location
    yh_y, yh_x, yh_exists = find_tile_pos(HEX, YELLOW, state.grid)
    next_yh_y, next_yh_x, next_yh_exists = find_tile_pos(HEX, YELLOW, next_state.grid)

    # Pocket states
    was_holding_green_ball = ((state.agent.pocket[0] == BALL) &
                               (state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    now_holding_green_ball = ((next_state.agent.pocket[0] == BALL) &
                               (next_state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    was_pocket_empty = (state.agent.pocket[0] == 0).astype(jnp.float32)
    pocket_now_empty = (next_state.agent.pocket[0] == 0).astype(jnp.float32)

    # Wrong pickup detection
    now_holding_something = (next_state.agent.pocket[0] != 0).astype(jnp.float32)
    now_holding_wrong = now_holding_something * (1.0 - now_holding_green_ball)
    just_picked_wrong = was_pocket_empty * now_holding_wrong

    # Just picked up green ball
    just_picked_up_green = (1.0 - was_holding_green_ball) * now_holding_green_ball

    # Just placed (was holding green ball, now pocket empty)
    just_placed = was_holding_green_ball * pocket_now_empty

    # ---- DISTANCES ----
    dist_to_bp = jnp.abs(agent_y - bp_y) + jnp.abs(agent_x - bp_x)
    next_dist_to_bp = jnp.abs(next_agent_y - bp_y) + jnp.abs(next_agent_x - bp_x)

    dist_to_yh = jnp.abs(agent_y - yh_y) + jnp.abs(agent_x - yh_x)
    next_dist_to_yh = jnp.abs(next_agent_y - yh_y) + jnp.abs(next_agent_x - yh_x)

    # ---- POTENTIAL-BASED SHAPING ----
    # Phase 1: not holding green ball -> minimize distance to blue pyramid
    # Phase 2: holding green ball -> minimize distance to yellow hex
    # PICKUP_BONUS_POTENTIAL = max_dist ensures picking up is always beneficial
    # and dropping (not near hex) is always penalized by the potential
    PICKUP_BONUS_POTENTIAL = max_dist

    phi_current = jax.lax.select(
        was_holding_green_ball > 0.5,
        PICKUP_BONUS_POTENTIAL - dist_to_yh,
        -dist_to_bp
    )

    phi_next = jax.lax.select(
        now_holding_green_ball > 0.5,
        PICKUP_BONUS_POTENTIAL - next_dist_to_yh,
        -next_dist_to_bp
    )

    # Scale shaping to be meaningful but not dominating
    shaping_reward = (phi_next - phi_current) / max_dist * 1.0

    # ---- PICKUP BONUS for green ball ----
    pickup_bonus = just_picked_up_green * 3.0

    # ---- PENALTY for picking up wrong object ----
    wrong_pickup_penalty = just_picked_wrong * (-3.0)

    # ---- SUCCESS REWARD ----
    green_ball_mask_next = (next_state.grid[:, :, 0] == BALL) & (next_state.grid[:, :, 1] == GREEN)
    gb_count_next = jnp.sum(green_ball_mask_next).astype(jnp.float32)
    gb_y_next = jnp.sum(yy * green_ball_mask_next).astype(jnp.float32) / jnp.maximum(gb_count_next, 1.0)
    gb_x_next = jnp.sum(xx * green_ball_mask_next).astype(jnp.float32) / jnp.maximum(gb_count_next, 1.0)

    gb_to_yh_dist_next = jnp.abs(gb_y_next - next_yh_y) + jnp.abs(gb_x_next - next_yh_x)

    placed_near_yh = ((gb_count_next > 0.5) & (gb_to_yh_dist_next <= 1.5) & (next_yh_exists > 0.5)).astype(jnp.float32)
    success_reward = just_placed * placed_near_yh * 10.0

    # ---- PENALTY FOR DROPPING AWAY FROM TARGET ----
    dropped_not_near_yh = just_placed * (1.0 - placed_near_yh)
    drop_penalty = dropped_not_near_yh * (-3.0)

    # ---- DENSE PROGRESS when holding green ball ----
    moving_to_yh = (dist_to_yh - next_dist_to_yh) / max_dist * was_holding_green_ball * 0.5

    # ---- DENSE PROGRESS when NOT holding (approach to pyramid) ----
    moving_to_bp = (dist_to_bp - next_dist_to_bp) / max_dist * (1.0 - was_holding_green_ball) * bp_exists * 0.3

    # Small time penalty
    time_penalty = -0.001

    total_reward = (shaping_reward + pickup_bonus + wrong_pickup_penalty +
                    success_reward + drop_penalty + moving_to_yh + moving_to_bp + time_penalty)

    return total_reward.astype(jnp.float32)
