"""
Best MDP Interface — evolved by LIMEN

Task:         Pick up the blue pyramid (transforms to green ball), place near yellow hex.
Success rate: 39%
Obs dim:      253
Generation:   5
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


def _find_tile(grid, tile_id, color_id, yy, xx):
    mask = (grid[:, :, 0] == tile_id) & (grid[:, :, 1] == color_id)
    count = jnp.sum(mask).astype(jnp.float32)
    y = jnp.sum(yy * mask).astype(jnp.float32) / jnp.maximum(count, 1.0)
    x = jnp.sum(xx * mask).astype(jnp.float32) / jnp.maximum(count, 1.0)
    exists = jnp.minimum(count, 1.0)
    return y, x, exists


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
    agent_y_int = state.agent.position[0].astype(jnp.int32)
    agent_x_int = state.agent.position[1].astype(jnp.int32)
    agent_y_norm = agent_y / (H_f - 1)
    agent_x_norm = agent_x / (W_f - 1)
    dir_oh = jax.nn.one_hot(state.agent.direction, 4)

    # Pocket state
    pocket_tile_oh = jax.nn.one_hot(state.agent.pocket[0].astype(jnp.int32), 13)
    pocket_color_oh = jax.nn.one_hot(state.agent.pocket[1].astype(jnp.int32), 12)
    pocket_empty = (state.agent.pocket[0] == 0).astype(jnp.float32)
    holding_green_ball = ((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)).astype(jnp.float32)

    # Blue pyramid location
    blue_pyr_y, blue_pyr_x, blue_pyr_exists = _find_tile(state.grid, PYRAMID, BLUE, yy, xx)
    blue_pyr_y_norm = blue_pyr_y / (H_f - 1)
    blue_pyr_x_norm = blue_pyr_x / (W_f - 1)
    rel_y_to_pyr = (blue_pyr_y - agent_y) / H_f
    rel_x_to_pyr = (blue_pyr_x - agent_x) / W_f
    dist_to_pyr = (jnp.abs(agent_y - blue_pyr_y) + jnp.abs(agent_x - blue_pyr_x)) / (H_f + W_f)

    # Yellow hex location
    yellow_hex_y, yellow_hex_x, yellow_hex_exists = _find_tile(state.grid, HEX, YELLOW, yy, xx)
    yellow_hex_y_norm = yellow_hex_y / (H_f - 1)
    yellow_hex_x_norm = yellow_hex_x / (W_f - 1)
    rel_y_to_hex = (yellow_hex_y - agent_y) / H_f
    rel_x_to_hex = (yellow_hex_x - agent_x) / W_f
    dist_to_hex = (jnp.abs(agent_y - yellow_hex_y) + jnp.abs(agent_x - yellow_hex_x)) / (H_f + W_f)

    # Green ball on ground (after placement)
    green_ball_y, green_ball_x, green_ball_exists = _find_tile(state.grid, BALL, GREEN, yy, xx)
    green_ball_y_norm = green_ball_y / (H_f - 1)
    green_ball_x_norm = green_ball_x / (W_f - 1)
    dist_ball_to_hex = (jnp.abs(green_ball_y - yellow_hex_y) + jnp.abs(green_ball_x - yellow_hex_x)) / (H_f + W_f)

    # Front tile details
    dy = DIRECTIONS[state.agent.direction][0]
    dx = DIRECTIONS[state.agent.direction][1]
    front_y = jnp.clip(agent_y_int + dy, 0, H - 1)
    front_x = jnp.clip(agent_x_int + dx, 0, W - 1)
    front_tile_id = state.grid[front_y, front_x, 0]
    front_tile_color = state.grid[front_y, front_x, 1]
    front_is_blue_pyr = ((front_tile_id == PYRAMID) & (front_tile_color == BLUE)).astype(jnp.float32)
    front_is_yellow_hex = ((front_tile_id == HEX) & (front_tile_color == YELLOW)).astype(jnp.float32)
    front_is_floor = (front_tile_id == FLOOR).astype(jnp.float32)
    front_tile_id_norm = front_tile_id.astype(jnp.float32) / 12.0
    front_tile_color_norm = front_tile_color.astype(jnp.float32) / 11.0

    # Distance from front tile to hex (for placement decisions)
    front_y_f = front_y.astype(jnp.float32)
    front_x_f = front_x.astype(jnp.float32)
    dist_front_to_hex_raw = jnp.abs(front_y_f - yellow_hex_y) + jnp.abs(front_x_f - yellow_hex_x)
    dist_front_to_hex = dist_front_to_hex_raw / (H_f + W_f)
    front_adj_to_hex = (dist_front_to_hex_raw <= 1.5).astype(jnp.float32)

    # 4-directional adjacency
    up_y = jnp.clip(agent_y_int - 1, 0, H - 1)
    down_y = jnp.clip(agent_y_int + 1, 0, H - 1)
    left_x = jnp.clip(agent_x_int - 1, 0, W - 1)
    right_x = jnp.clip(agent_x_int + 1, 0, W - 1)

    up_is_hex = ((state.grid[up_y, agent_x_int, 0] == HEX) & (state.grid[up_y, agent_x_int, 1] == YELLOW)).astype(jnp.float32)
    down_is_hex = ((state.grid[down_y, agent_x_int, 0] == HEX) & (state.grid[down_y, agent_x_int, 1] == YELLOW)).astype(jnp.float32)
    left_is_hex = ((state.grid[agent_y_int, left_x, 0] == HEX) & (state.grid[agent_y_int, left_x, 1] == YELLOW)).astype(jnp.float32)
    right_is_hex = ((state.grid[agent_y_int, right_x, 0] == HEX) & (state.grid[agent_y_int, right_x, 1] == YELLOW)).astype(jnp.float32)
    adj_to_hex = jnp.minimum(up_is_hex + down_is_hex + left_is_hex + right_is_hex, 1.0)

    up_is_pyr = ((state.grid[up_y, agent_x_int, 0] == PYRAMID) & (state.grid[up_y, agent_x_int, 1] == BLUE)).astype(jnp.float32)
    down_is_pyr = ((state.grid[down_y, agent_x_int, 0] == PYRAMID) & (state.grid[down_y, agent_x_int, 1] == BLUE)).astype(jnp.float32)
    left_is_pyr = ((state.grid[agent_y_int, left_x, 0] == PYRAMID) & (state.grid[agent_y_int, left_x, 1] == BLUE)).astype(jnp.float32)
    right_is_pyr = ((state.grid[agent_y_int, right_x, 0] == PYRAMID) & (state.grid[agent_y_int, right_x, 1] == BLUE)).astype(jnp.float32)
    adj_to_pyr = jnp.minimum(up_is_pyr + down_is_pyr + left_is_pyr + right_is_pyr, 1.0)

    # Task phase indicators
    phase_need_pickup = (blue_pyr_exists * pocket_empty).astype(jnp.float32)
    phase_carry_ball = holding_green_ball
    phase_ball_placed = green_ball_exists * (1.0 - holding_green_ball)

    # Composite action signals
    can_pickup_now = (pocket_empty * front_is_blue_pyr).astype(jnp.float32)
    ready_to_place = (holding_green_ball * adj_to_hex).astype(jnp.float32)
    good_place_position = (holding_green_ball * front_is_floor * front_adj_to_hex).astype(jnp.float32)

    # Directional guidance
    hex_is_up = (yellow_hex_y < agent_y).astype(jnp.float32)
    hex_is_down = (yellow_hex_y > agent_y).astype(jnp.float32)
    hex_is_left = (yellow_hex_x < agent_x).astype(jnp.float32)
    hex_is_right = (yellow_hex_x > agent_x).astype(jnp.float32)

    pyr_is_up = (blue_pyr_y < agent_y).astype(jnp.float32)
    pyr_is_down = (blue_pyr_y > agent_y).astype(jnp.float32)
    pyr_is_left = (blue_pyr_x < agent_x).astype(jnp.float32)
    pyr_is_right = (blue_pyr_x > agent_x).astype(jnp.float32)

    # Facing direction
    facing_up = (state.agent.direction == 0).astype(jnp.float32)
    facing_right = (state.agent.direction == 1).astype(jnp.float32)
    facing_down = (state.agent.direction == 2).astype(jnp.float32)
    facing_left = (state.agent.direction == 3).astype(jnp.float32)

    facing_toward_pyr = jnp.minimum(
        facing_up * pyr_is_up + facing_down * pyr_is_down +
        facing_left * pyr_is_left + facing_right * pyr_is_right, 1.0
    ) * phase_need_pickup

    facing_toward_hex = jnp.minimum(
        facing_up * hex_is_up + facing_down * hex_is_down +
        facing_left * hex_is_left + facing_right * hex_is_right, 1.0
    ) * phase_carry_ball

    # Facing hex from adjacent position
    facing_hex_from_adj = jnp.minimum(
        facing_up * up_is_hex + facing_down * down_is_hex +
        facing_left * left_is_hex + facing_right * right_is_hex, 1.0
    ) * holding_green_ball

    # Hex neighborhood info
    hex_y_int = yellow_hex_y.astype(jnp.int32)
    hex_x_int = yellow_hex_x.astype(jnp.int32)
    hex_up_y = jnp.clip(hex_y_int - 1, 0, H - 1)
    hex_down_y = jnp.clip(hex_y_int + 1, 0, H - 1)
    hex_left_x = jnp.clip(hex_x_int - 1, 0, W - 1)
    hex_right_x = jnp.clip(hex_x_int + 1, 0, W - 1)

    hex_up_floor = (state.grid[hex_up_y, hex_x_int, 0] == FLOOR).astype(jnp.float32)
    hex_down_floor = (state.grid[hex_down_y, hex_x_int, 0] == FLOOR).astype(jnp.float32)
    hex_left_floor = (state.grid[hex_y_int, hex_left_x, 0] == FLOOR).astype(jnp.float32)
    hex_right_floor = (state.grid[hex_y_int, hex_right_x, 0] == FLOOR).astype(jnp.float32)

    # Distance from agent to each adjacent hex position
    dist_to_hex_up = (jnp.abs(agent_y - hex_up_y.astype(jnp.float32)) + jnp.abs(agent_x - hex_x_int.astype(jnp.float32))) / (H_f + W_f)
    dist_to_hex_down = (jnp.abs(agent_y - hex_down_y.astype(jnp.float32)) + jnp.abs(agent_x - hex_x_int.astype(jnp.float32))) / (H_f + W_f)
    dist_to_hex_left = (jnp.abs(agent_y - hex_y_int.astype(jnp.float32)) + jnp.abs(agent_x - hex_left_x.astype(jnp.float32))) / (H_f + W_f)
    dist_to_hex_right = (jnp.abs(agent_y - hex_y_int.astype(jnp.float32)) + jnp.abs(agent_x - hex_right_x.astype(jnp.float32))) / (H_f + W_f)

    # Nearest accessible side of hex
    min_dist_to_hex_adj = jnp.minimum(
        jnp.minimum(dist_to_hex_up * hex_up_floor + (1.0 - hex_up_floor),
                    dist_to_hex_down * hex_down_floor + (1.0 - hex_down_floor)),
        jnp.minimum(dist_to_hex_left * hex_left_floor + (1.0 - hex_left_floor),
                    dist_to_hex_right * hex_right_floor + (1.0 - hex_right_floor))
    )

    # Agent is at a specific placement position
    at_hex_up = ((agent_y_int == hex_up_y) & (agent_x_int == hex_x_int)).astype(jnp.float32)
    at_hex_down = ((agent_y_int == hex_down_y) & (agent_x_int == hex_x_int)).astype(jnp.float32)
    at_hex_left = ((agent_y_int == hex_y_int) & (agent_x_int == hex_left_x)).astype(jnp.float32)
    at_hex_right = ((agent_y_int == hex_y_int) & (agent_x_int == hex_right_x)).astype(jnp.float32)
    at_hex_adj = jnp.minimum(at_hex_up + at_hex_down + at_hex_left + at_hex_right, 1.0)

    # Ideal placement state
    ideal_placement = (holding_green_ball * at_hex_adj * facing_hex_from_adj).astype(jnp.float32)

    # Phase-conditioned target vector
    target_rel_y = jax.lax.select(holding_green_ball > 0.5,
                                   (yellow_hex_y - agent_y) / H_f,
                                   (blue_pyr_y - agent_y) / H_f)
    target_rel_x = jax.lax.select(holding_green_ball > 0.5,
                                   (yellow_hex_x - agent_x) / W_f,
                                   (blue_pyr_x - agent_x) / W_f)
    target_dist = jax.lax.select(holding_green_ball > 0.5, dist_to_hex, dist_to_pyr)
    target_adj = jax.lax.select(holding_green_ball > 0.5, adj_to_hex, adj_to_pyr)

    step_norm = state.step_num.astype(jnp.float32) / 255.0

    # 9x9 local view
    view_radius = 4
    offsets = jnp.arange(-view_radius, view_radius + 1)
    dy_view, dx_view = jnp.meshgrid(offsets, offsets, indexing='ij')
    view_ys = jnp.clip(agent_y_int + dy_view, 0, H - 1)
    view_xs = jnp.clip(agent_x_int + dx_view, 0, W - 1)
    view_tile_ids = state.grid[view_ys, view_xs, 0].astype(jnp.float32) / 12.0
    view_tile_colors = state.grid[view_ys, view_xs, 1].astype(jnp.float32) / 11.0
    view_flat = jnp.concatenate([view_tile_ids.reshape(-1), view_tile_colors.reshape(-1)])  # 162

    obs = jnp.concatenate([
        # Agent: 6
        jnp.array([agent_y_norm, agent_x_norm], dtype=jnp.float32),
        dir_oh.astype(jnp.float32),
        # Pocket one-hot: 25
        pocket_tile_oh.astype(jnp.float32),
        pocket_color_oh.astype(jnp.float32),
        # Pocket summary: 2
        jnp.array([pocket_empty, holding_green_ball], dtype=jnp.float32),
        # Blue pyramid: 6
        jnp.array([blue_pyr_exists, blue_pyr_y_norm, blue_pyr_x_norm,
                   rel_y_to_pyr, rel_x_to_pyr, dist_to_pyr], dtype=jnp.float32),
        # Yellow hex: 6
        jnp.array([yellow_hex_exists, yellow_hex_y_norm, yellow_hex_x_norm,
                   rel_y_to_hex, rel_x_to_hex, dist_to_hex], dtype=jnp.float32),
        # Green ball on ground: 4
        jnp.array([green_ball_exists, green_ball_y_norm, green_ball_x_norm, dist_ball_to_hex], dtype=jnp.float32),
        # Front tile: 7
        jnp.array([front_tile_id_norm, front_tile_color_norm, front_is_blue_pyr,
                   front_is_yellow_hex, front_is_floor, dist_front_to_hex, front_adj_to_hex], dtype=jnp.float32),
        # Adjacency: 6
        jnp.array([adj_to_hex, adj_to_pyr, up_is_hex, down_is_hex, left_is_hex, right_is_hex], dtype=jnp.float32),
        # Task phase and action hints: 9
        jnp.array([phase_need_pickup, phase_carry_ball, phase_ball_placed,
                   can_pickup_now, ready_to_place, good_place_position,
                   facing_toward_pyr, facing_toward_hex, facing_hex_from_adj], dtype=jnp.float32),
        # Directional guidance: 8
        jnp.array([hex_is_up, hex_is_down, hex_is_left, hex_is_right,
                   pyr_is_up, pyr_is_down, pyr_is_left, pyr_is_right], dtype=jnp.float32),
        # Hex adjacency info: 6
        jnp.array([hex_up_floor, hex_down_floor, hex_left_floor, hex_right_floor,
                   min_dist_to_hex_adj, at_hex_adj], dtype=jnp.float32),
        # Phase-conditioned target: 4
        jnp.array([target_rel_y, target_rel_x, target_dist, target_adj], dtype=jnp.float32),
        # Ideal placement + step: 2
        jnp.array([ideal_placement, step_norm], dtype=jnp.float32),
        # Local view: 162
        view_flat.astype(jnp.float32),
    ])
    # Total: 6+25+2+6+6+4+7+6+9+8+6+4+2+162 = 253
    return obs.astype(jnp.float32)


def compute_reward(state, action, next_state):
    H, W = state.grid.shape[:2]
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    # Pocket states
    prev_holding_green_ball = (state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)
    next_holding_green_ball = (next_state.agent.pocket[0] == BALL) & (next_state.agent.pocket[1] == GREEN)
    prev_pocket_empty = (state.agent.pocket[0] == 0)
    next_pocket_empty = (next_state.agent.pocket[0] == 0)

    # Agent positions
    agent_y_prev = state.agent.position[0].astype(jnp.float32)
    agent_x_prev = state.agent.position[1].astype(jnp.float32)
    agent_y_next = next_state.agent.position[0].astype(jnp.float32)
    agent_x_next = next_state.agent.position[1].astype(jnp.float32)

    # Yellow hex position (stable)
    yellow_hex_mask = (state.grid[:, :, 0] == HEX) & (state.grid[:, :, 1] == YELLOW)
    yellow_hex_count = jnp.sum(yellow_hex_mask).astype(jnp.float32)
    yellow_hex_y = jnp.sum(yy * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)
    yellow_hex_x = jnp.sum(xx * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)

    # Blue pyramid prev state
    blue_pyr_mask_prev = (state.grid[:, :, 0] == PYRAMID) & (state.grid[:, :, 1] == BLUE)
    blue_pyr_count_prev = jnp.sum(blue_pyr_mask_prev).astype(jnp.float32)
    blue_pyr_y_prev = jnp.sum(yy * blue_pyr_mask_prev).astype(jnp.float32) / jnp.maximum(blue_pyr_count_prev, 1.0)
    blue_pyr_x_prev = jnp.sum(xx * blue_pyr_mask_prev).astype(jnp.float32) / jnp.maximum(blue_pyr_count_prev, 1.0)

    # Green ball in next state
    green_ball_mask_next = (next_state.grid[:, :, 0] == BALL) & (next_state.grid[:, :, 1] == GREEN)
    green_ball_count_next = jnp.sum(green_ball_mask_next).astype(jnp.float32)
    green_ball_y_next = jnp.sum(yy * green_ball_mask_next).astype(jnp.float32) / jnp.maximum(green_ball_count_next, 1.0)
    green_ball_x_next = jnp.sum(xx * green_ball_mask_next).astype(jnp.float32) / jnp.maximum(green_ball_count_next, 1.0)

    max_dist = H_f + W_f

    # === MILESTONE 1: Pick up the blue pyramid ===
    just_picked_up = (~prev_holding_green_ball & next_holding_green_ball).astype(jnp.float32)
    pickup_reward = just_picked_up * 15.0

    # === MILESTONE 2: Place ball near yellow hex ===
    just_placed = (prev_holding_green_ball & next_pocket_empty).astype(jnp.float32)
    dist_placed_to_hex = jnp.abs(green_ball_y_next - yellow_hex_y) + jnp.abs(green_ball_x_next - yellow_hex_x)

    placed_d1 = (dist_placed_to_hex <= 1.0).astype(jnp.float32)
    placed_d2 = (dist_placed_to_hex <= 2.0).astype(jnp.float32)
    placed_d3 = (dist_placed_to_hex <= 3.0).astype(jnp.float32)

    success_reward = just_placed * (
        placed_d1 * 200.0 +
        (placed_d2 - placed_d1) * 80.0 +
        (placed_d3 - placed_d2) * 30.0
    )
    bad_place = just_placed * (1.0 - placed_d3) * (-25.0)

    # === POTENTIAL-BASED SHAPING ===
    # Phase 0 (no ball): approach pyramid using min distance to adj tiles
    # Phase 1 (holding ball): approach hex adj positions
    # C > max_dist ensures pickup is always beneficial
    C = max_dist + 20.0

    dist_to_pyr_prev = jnp.abs(agent_y_prev - blue_pyr_y_prev) + jnp.abs(agent_x_prev - blue_pyr_x_prev)
    dist_to_pyr_next = jnp.abs(agent_y_next - blue_pyr_y_prev) + jnp.abs(agent_x_next - blue_pyr_x_prev)

    # Min distance to any adjacent tile of hex (prev and next)
    hex_y_f = yellow_hex_y
    hex_x_f = yellow_hex_x

    dist_prev_hex_up = jnp.abs(agent_y_prev - (hex_y_f - 1.0)) + jnp.abs(agent_x_prev - hex_x_f)
    dist_prev_hex_down = jnp.abs(agent_y_prev - (hex_y_f + 1.0)) + jnp.abs(agent_x_prev - hex_x_f)
    dist_prev_hex_left = jnp.abs(agent_y_prev - hex_y_f) + jnp.abs(agent_x_prev - (hex_x_f - 1.0))
    dist_prev_hex_right = jnp.abs(agent_y_prev - hex_y_f) + jnp.abs(agent_x_prev - (hex_x_f + 1.0))
    min_dist_hex_adj_prev = jnp.minimum(
        jnp.minimum(dist_prev_hex_up, dist_prev_hex_down),
        jnp.minimum(dist_prev_hex_left, dist_prev_hex_right)
    )

    dist_next_hex_up = jnp.abs(agent_y_next - (hex_y_f - 1.0)) + jnp.abs(agent_x_next - hex_x_f)
    dist_next_hex_down = jnp.abs(agent_y_next - (hex_y_f + 1.0)) + jnp.abs(agent_x_next - hex_x_f)
    dist_next_hex_left = jnp.abs(agent_y_next - hex_y_f) + jnp.abs(agent_x_next - (hex_x_f - 1.0))
    dist_next_hex_right = jnp.abs(agent_y_next - hex_y_f) + jnp.abs(agent_x_next - (hex_x_f + 1.0))
    min_dist_hex_adj_next = jnp.minimum(
        jnp.minimum(dist_next_hex_up, dist_next_hex_down),
        jnp.minimum(dist_next_hex_left, dist_next_hex_right)
    )

    phi0_prev = -dist_to_pyr_prev
    phi1_prev = C - min_dist_hex_adj_prev
    phi0_next = -dist_to_pyr_next
    phi1_next = C - min_dist_hex_adj_next

    phi_prev = jax.lax.select(prev_holding_green_ball, phi1_prev, phi0_prev)
    phi_next = jax.lax.select(next_holding_green_ball, phi1_next, phi0_next)

    shaping = phi_next - phi_prev

    # === ONE-TIME BONUS: Reached adjacency to hex while holding ball ===
    dist_to_hex_prev_raw = jnp.abs(agent_y_prev - yellow_hex_y) + jnp.abs(agent_x_prev - yellow_hex_x)
    dist_to_hex_next_raw = jnp.abs(agent_y_next - yellow_hex_y) + jnp.abs(agent_x_next - yellow_hex_x)

    just_reached_hex_adj = (prev_holding_green_ball & next_holding_green_ball &
                             (dist_to_hex_prev_raw > 1.5) & (dist_to_hex_next_raw <= 1.5)).astype(jnp.float32)
    reach_hex_bonus = just_reached_hex_adj * 10.0

    # === CONTINUOUS PROXIMITY BONUS: holding ball near hex ===
    holding_adj_to_hex = (prev_holding_green_ball & (dist_to_hex_prev_raw <= 1.5)).astype(jnp.float32)
    proximity_bonus = holding_adj_to_hex * 0.5

    # === ONE-TIME BONUS: Reached adjacency to pyramid (pre-pickup) ===
    just_reached_pyr_adj = (prev_pocket_empty & next_pocket_empty &
                             (blue_pyr_count_prev > 0) &
                             (dist_to_pyr_prev > 1.5) & (dist_to_pyr_next <= 1.5)).astype(jnp.float32)
    reach_pyr_bonus = just_reached_pyr_adj * 3.0

    # === BONUS: Ideal placement state (adjacent to hex, facing hex, holding ball) ===
    agent_y_next_int = agent_y_next.astype(jnp.int32)
    agent_x_next_int = agent_x_next.astype(jnp.int32)
    H_int = H - 1
    W_int = W - 1

    next_up_y = jnp.clip(agent_y_next_int - 1, 0, H_int)
    next_down_y = jnp.clip(agent_y_next_int + 1, 0, H_int)
    next_left_x = jnp.clip(agent_x_next_int - 1, 0, W_int)
    next_right_x = jnp.clip(agent_x_next_int + 1, 0, W_int)

    next_up_is_hex = ((next_state.grid[next_up_y, agent_x_next_int, 0] == HEX) &
                      (next_state.grid[next_up_y, agent_x_next_int, 1] == YELLOW)).astype(jnp.float32)
    next_down_is_hex = ((next_state.grid[next_down_y, agent_x_next_int, 0] == HEX) &
                        (next_state.grid[next_down_y, agent_x_next_int, 1] == YELLOW)).astype(jnp.float32)
    next_left_is_hex = ((next_state.grid[agent_y_next_int, next_left_x, 0] == HEX) &
                        (next_state.grid[agent_y_next_int, next_left_x, 1] == YELLOW)).astype(jnp.float32)
    next_right_is_hex = ((next_state.grid[agent_y_next_int, next_right_x, 0] == HEX) &
                         (next_state.grid[agent_y_next_int, next_right_x, 1] == YELLOW)).astype(jnp.float32)
    next_adj_to_hex = jnp.minimum(next_up_is_hex + next_down_is_hex + next_left_is_hex + next_right_is_hex, 1.0)

    next_dir = next_state.agent.direction
    next_facing_up = (next_dir == 0).astype(jnp.float32)
    next_facing_right = (next_dir == 1).astype(jnp.float32)
    next_facing_down = (next_dir == 2).astype(jnp.float32)
    next_facing_left = (next_dir == 3).astype(jnp.float32)

    next_facing_hex = jnp.minimum(
        next_facing_up * next_up_is_hex + next_facing_down * next_down_is_hex +
        next_facing_left * next_left_is_hex + next_facing_right * next_right_is_hex, 1.0
    )

    next_ideal = (next_holding_green_ball & (next_adj_to_hex > 0.5) & (next_facing_hex > 0.5)).astype(jnp.float32)

    # Check prev ideal state
    agent_y_prev_int = agent_y_prev.astype(jnp.int32)
    agent_x_prev_int = agent_x_prev.astype(jnp.int32)
    prev_up_y = jnp.clip(agent_y_prev_int - 1, 0, H_int)
    prev_down_y = jnp.clip(agent_y_prev_int + 1, 0, H_int)
    prev_left_x = jnp.clip(agent_x_prev_int - 1, 0, W_int)
    prev_right_x = jnp.clip(agent_x_prev_int + 1, 0, W_int)

    prev_up_is_hex = ((state.grid[prev_up_y, agent_x_prev_int, 0] == HEX) &
                      (state.grid[prev_up_y, agent_x_prev_int, 1] == YELLOW)).astype(jnp.float32)
    prev_down_is_hex = ((state.grid[prev_down_y, agent_x_prev_int, 0] == HEX) &
                        (state.grid[prev_down_y, agent_x_prev_int, 1] == YELLOW)).astype(jnp.float32)
    prev_left_is_hex = ((state.grid[agent_y_prev_int, prev_left_x, 0] == HEX) &
                        (state.grid[agent_y_prev_int, prev_left_x, 1] == YELLOW)).astype(jnp.float32)
    prev_right_is_hex = ((state.grid[agent_y_prev_int, prev_right_x, 0] == HEX) &
                         (state.grid[agent_y_prev_int, prev_right_x, 1] == YELLOW)).astype(jnp.float32)
    prev_adj_to_hex = jnp.minimum(prev_up_is_hex + prev_down_is_hex + prev_left_is_hex + prev_right_is_hex, 1.0)

    prev_dir = state.agent.direction
    prev_facing_up = (prev_dir == 0).astype(jnp.float32)
    prev_facing_right = (prev_dir == 1).astype(jnp.float32)
    prev_facing_down = (prev_dir == 2).astype(jnp.float32)
    prev_facing_left = (prev_dir == 3).astype(jnp.float32)

    prev_facing_hex = jnp.minimum(
        prev_facing_up * prev_up_is_hex + prev_facing_down * prev_down_is_hex +
        prev_facing_left * prev_left_is_hex + prev_facing_right * prev_right_is_hex, 1.0
    )

    prev_ideal = (prev_holding_green_ball & (prev_adj_to_hex > 0.5) & (prev_facing_hex > 0.5)).astype(jnp.float32)

    just_reached_ideal = (next_ideal * (1.0 - prev_ideal)).astype(jnp.float32)
    ideal_bonus = just_reached_ideal * 8.0

    # === CONTINUOUS BONUS: being in ideal placement state ===
    # Small continuous reward for staying in ideal position (encourages placing quickly)
    in_ideal_state = (prev_holding_green_ball & (prev_adj_to_hex > 0.5) & (prev_facing_hex > 0.5)).astype(jnp.float32)
    ideal_continuous_bonus = in_ideal_state * 0.5

    # Step penalty
    step_penalty = jnp.float32(-0.02)

    total = (pickup_reward + success_reward + bad_place + shaping +
             reach_hex_bonus + proximity_bonus + reach_pyr_bonus +
             ideal_bonus + ideal_continuous_bonus + step_penalty)
    return total.astype(jnp.float32)
