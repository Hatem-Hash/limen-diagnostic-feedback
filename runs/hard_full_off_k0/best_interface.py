"""
Best MDP Interface — evolved by LIMEN

Task:         Pick up the blue pyramid (transforms to green ball), place near yellow hex.
Success rate: 80%
Obs dim:      251
Generation:   4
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

# Direction vectors: Up, Right, Down, Left
DIRECTIONS = jnp.array([(-1, 0), (0, 1), (1, 0), (0, -1)], dtype=jnp.int32)


def get_observation(state):
    H, W = state.grid.shape[0], state.grid.shape[1]
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)

    tile_grid = state.grid[:, :, 0]
    color_grid = state.grid[:, :, 1]

    agent_y = state.agent.position[0].astype(jnp.int32)
    agent_x = state.agent.position[1].astype(jnp.int32)
    agent_y_f = agent_y.astype(jnp.float32)
    agent_x_f = agent_x.astype(jnp.float32)

    ys = jnp.arange(H, dtype=jnp.float32)
    xs = jnp.arange(W, dtype=jnp.float32)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    # ===== TASK PHASE =====
    holding_green_ball = ((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    pocket_empty = (state.agent.pocket[0] == EMPTY).astype(jnp.float32)
    phase = holding_green_ball

    # ===== FIND KEY OBJECTS =====
    blue_pyr_mask = (tile_grid == PYRAMID) & (color_grid == BLUE)
    blue_pyr_count = jnp.sum(blue_pyr_mask).astype(jnp.float32)
    blue_pyr_y = jnp.sum(yy * blue_pyr_mask) / jnp.maximum(blue_pyr_count, 1.0)
    blue_pyr_x = jnp.sum(xx * blue_pyr_mask) / jnp.maximum(blue_pyr_count, 1.0)
    blue_pyr_present = jnp.clip(blue_pyr_count, 0.0, 1.0)

    yellow_hex_mask = (tile_grid == HEX) & (color_grid == YELLOW)
    yellow_hex_count = jnp.sum(yellow_hex_mask).astype(jnp.float32)
    yellow_hex_y = jnp.sum(yy * yellow_hex_mask) / jnp.maximum(yellow_hex_count, 1.0)
    yellow_hex_x = jnp.sum(xx * yellow_hex_mask) / jnp.maximum(yellow_hex_count, 1.0)
    yellow_hex_present = jnp.clip(yellow_hex_count, 0.0, 1.0)

    green_ball_mask = (tile_grid == BALL) & (color_grid == GREEN)
    green_ball_count = jnp.sum(green_ball_mask).astype(jnp.float32)
    green_ball_y = jnp.sum(yy * green_ball_mask) / jnp.maximum(green_ball_count, 1.0)
    green_ball_x = jnp.sum(xx * green_ball_mask) / jnp.maximum(green_ball_count, 1.0)
    green_ball_present = jnp.clip(green_ball_count, 0.0, 1.0)

    # ===== DIRECTION =====
    dir_oh = jax.nn.one_hot(state.agent.direction, 4, dtype=jnp.float32)

    # ===== POCKET CONTENTS =====
    pocket_tile_oh = jax.nn.one_hot(state.agent.pocket[0], 13, dtype=jnp.float32)
    pocket_color_oh = jax.nn.one_hot(state.agent.pocket[1], 12, dtype=jnp.float32)

    # ===== FRONT TILE =====
    dy_dir = DIRECTIONS[state.agent.direction, 0]
    dx_dir = DIRECTIONS[state.agent.direction, 1]
    front_y = jnp.clip(agent_y + dy_dir, 0, H - 1)
    front_x = jnp.clip(agent_x + dx_dir, 0, W - 1)
    front_tile_id = tile_grid[front_y, front_x]
    front_color_id = color_grid[front_y, front_x]
    front_tile_oh = jax.nn.one_hot(front_tile_id, 13, dtype=jnp.float32)
    front_color_oh = jax.nn.one_hot(front_color_id, 12, dtype=jnp.float32)

    front_is_blue_pyr = ((front_tile_id == PYRAMID) & (front_color_id == BLUE)).astype(jnp.float32)
    front_is_yellow_hex = ((front_tile_id == HEX) & (front_color_id == YELLOW)).astype(jnp.float32)
    front_is_floor = (front_tile_id == FLOOR).astype(jnp.float32)
    front_is_wall = (front_tile_id == WALL).astype(jnp.float32)

    # ===== RELATIVE VECTORS TO OBJECTS =====
    rel_pyr_dy = (blue_pyr_y - agent_y_f) / H_f
    rel_pyr_dx = (blue_pyr_x - agent_x_f) / W_f
    dist_to_pyr = (jnp.abs(blue_pyr_y - agent_y_f) + jnp.abs(blue_pyr_x - agent_x_f)) / (H_f + W_f)

    rel_hex_dy = (yellow_hex_y - agent_y_f) / H_f
    rel_hex_dx = (yellow_hex_x - agent_x_f) / W_f
    dist_to_hex = (jnp.abs(yellow_hex_y - agent_y_f) + jnp.abs(yellow_hex_x - agent_x_f)) / (H_f + W_f)

    # ===== 4 NEIGHBORS =====
    n_up_y = jnp.clip(agent_y - 1, 0, H - 1)
    n_down_y = jnp.clip(agent_y + 1, 0, H - 1)
    n_left_x = jnp.clip(agent_x - 1, 0, W - 1)
    n_right_x = jnp.clip(agent_x + 1, 0, W - 1)

    tile_up = tile_grid[n_up_y, agent_x]
    tile_down = tile_grid[n_down_y, agent_x]
    tile_left = tile_grid[agent_y, n_left_x]
    tile_right = tile_grid[agent_y, n_right_x]
    color_up = color_grid[n_up_y, agent_x]
    color_down = color_grid[n_down_y, agent_x]
    color_left = color_grid[agent_y, n_left_x]
    color_right = color_grid[agent_y, n_right_x]

    pyr_up = ((tile_up == PYRAMID) & (color_up == BLUE)).astype(jnp.float32)
    pyr_down = ((tile_down == PYRAMID) & (color_down == BLUE)).astype(jnp.float32)
    pyr_left_f = ((tile_left == PYRAMID) & (color_left == BLUE)).astype(jnp.float32)
    pyr_right_f = ((tile_right == PYRAMID) & (color_right == BLUE)).astype(jnp.float32)
    pyr_adj_any = jnp.clip(pyr_up + pyr_down + pyr_left_f + pyr_right_f, 0.0, 1.0)

    hex_up = ((tile_up == HEX) & (color_up == YELLOW)).astype(jnp.float32)
    hex_down = ((tile_down == HEX) & (color_down == YELLOW)).astype(jnp.float32)
    hex_left_f = ((tile_left == HEX) & (color_left == YELLOW)).astype(jnp.float32)
    hex_right_f = ((tile_right == HEX) & (color_right == YELLOW)).astype(jnp.float32)
    hex_adj_any = jnp.clip(hex_up + hex_down + hex_left_f + hex_right_f, 0.0, 1.0)

    # ===== PLACEMENT ANALYSIS =====
    front_y_f = front_y.astype(jnp.float32)
    front_x_f = front_x.astype(jnp.float32)
    front_to_hex_dist = jnp.abs(front_y_f - yellow_hex_y) + jnp.abs(front_x_f - yellow_hex_x)
    front_floor_adj_hex = (front_is_floor * (front_to_hex_dist <= 1.5)).astype(jnp.float32)

    ready_to_place = holding_green_ball * front_floor_adj_hex
    ready_to_pickup = pocket_empty * front_is_blue_pyr

    # ===== PHASE-SPECIFIC TARGET VECTOR =====
    target_y = (1.0 - phase) * blue_pyr_y + phase * yellow_hex_y
    target_x = (1.0 - phase) * blue_pyr_x + phase * yellow_hex_x
    rel_target_dy = (target_y - agent_y_f) / H_f
    rel_target_dx = (target_x - agent_x_f) / W_f
    dist_to_target = (jnp.abs(target_y - agent_y_f) + jnp.abs(target_x - agent_x_f)) / (H_f + W_f)

    # ===== FACING DIRECTION ANALYSIS =====
    facing_dy = DIRECTIONS[state.agent.direction, 0].astype(jnp.float32)
    facing_dx = DIRECTIONS[state.agent.direction, 1].astype(jnp.float32)
    target_dy_sign = jnp.sign(target_y - agent_y_f)
    target_dx_sign = jnp.sign(target_x - agent_x_f)
    facing_toward_target = facing_dy * target_dy_sign + facing_dx * target_dx_sign

    # ===== AGENT POSITION =====
    agent_y_norm = agent_y_f / jnp.maximum(H_f - 1.0, 1.0)
    agent_x_norm = agent_x_f / jnp.maximum(W_f - 1.0, 1.0)

    # ===== OBJECT ABSOLUTE POSITIONS =====
    pyr_y_norm = blue_pyr_y / jnp.maximum(H_f - 1.0, 1.0)
    pyr_x_norm = blue_pyr_x / jnp.maximum(W_f - 1.0, 1.0)
    hex_y_norm = yellow_hex_y / jnp.maximum(H_f - 1.0, 1.0)
    hex_x_norm = yellow_hex_x / jnp.maximum(W_f - 1.0, 1.0)

    # ===== DIST FROM BALL TO HEX (if placed) =====
    dist_ball_to_hex_raw = jnp.abs(green_ball_y - yellow_hex_y) + jnp.abs(green_ball_x - yellow_hex_x)
    dist_ball_to_hex = dist_ball_to_hex_raw / (H_f + W_f) * green_ball_present
    ball_near_hex = (dist_ball_to_hex_raw <= 1.5).astype(jnp.float32) * green_ball_present

    # ===== STEP =====
    step_norm = state.step_num.astype(jnp.float32) / 255.0

    # ===== 7x7 LOCAL GRID VIEW =====
    VIEW_R = 3
    row_offsets = jnp.arange(-VIEW_R, VIEW_R + 1, dtype=jnp.int32)
    col_offsets = jnp.arange(-VIEW_R, VIEW_R + 1, dtype=jnp.int32)
    row_off_2d, col_off_2d = jnp.meshgrid(row_offsets, col_offsets, indexing='ij')
    row_off_flat = row_off_2d.reshape(-1)
    col_off_flat = col_off_2d.reshape(-1)

    cell_ys = jnp.clip(agent_y + row_off_flat, 0, H - 1)
    cell_xs = jnp.clip(agent_x + col_off_flat, 0, W - 1)

    in_bounds_y = (agent_y + row_off_flat >= 0) & (agent_y + row_off_flat < H)
    in_bounds_x = (agent_x + col_off_flat >= 0) & (agent_x + col_off_flat < W)
    in_bounds = (in_bounds_y & in_bounds_x).astype(jnp.float32)

    cell_tiles = tile_grid[cell_ys, cell_xs]
    cell_colors = color_grid[cell_ys, cell_xs]

    local_blue_pyr = ((cell_tiles == PYRAMID) & (cell_colors == BLUE)).astype(jnp.float32) * in_bounds
    local_yellow_hex = ((cell_tiles == HEX) & (cell_colors == YELLOW)).astype(jnp.float32) * in_bounds

    # ===== ADDITIONAL: ADJACENCY CELLS TO HEX (for placement) =====
    # For each cell in local view, is it a floor tile adjacent to the hex?
    cell_ys_f = cell_ys.astype(jnp.float32)
    cell_xs_f = cell_xs.astype(jnp.float32)
    cell_to_hex_dist = jnp.abs(cell_ys_f - yellow_hex_y) + jnp.abs(cell_xs_f - yellow_hex_x)
    local_floor_adj_hex = ((cell_tiles == FLOOR) & (cell_to_hex_dist <= 1.5)).astype(jnp.float32) * in_bounds

    # ===== EXPLICIT PLACEMENT DIRECTION HINTS =====
    # From current position, which direction should agent face to place ball near hex?
    # For each of the 4 facing directions, compute if the front cell would be floor adj to hex
    place_hints = jnp.zeros(4, dtype=jnp.float32)
    for d in range(4):
        d_dy = DIRECTIONS[d, 0]
        d_dx = DIRECTIONS[d, 1]
        d_front_y = jnp.clip(agent_y + d_dy, 0, H - 1).astype(jnp.float32)
        d_front_x = jnp.clip(agent_x + d_dx, 0, W - 1).astype(jnp.float32)
        d_front_y_int = jnp.clip(agent_y + d_dy, 0, H - 1)
        d_front_x_int = jnp.clip(agent_x + d_dx, 0, W - 1)
        d_front_tile = tile_grid[d_front_y_int, d_front_x_int]
        d_front_to_hex = jnp.abs(d_front_y - yellow_hex_y) + jnp.abs(d_front_x - yellow_hex_x)
        d_is_place_dir = ((d_front_tile == FLOOR) & (d_front_to_hex <= 1.5)).astype(jnp.float32)
        place_hints = place_hints.at[d].set(d_is_place_dir)

    # Which direction to face to pick up pyramid?
    pickup_hints = jnp.zeros(4, dtype=jnp.float32)
    for d in range(4):
        d_dy = DIRECTIONS[d, 0]
        d_dx = DIRECTIONS[d, 1]
        d_front_y_int = jnp.clip(agent_y + d_dy, 0, H - 1)
        d_front_x_int = jnp.clip(agent_x + d_dx, 0, W - 1)
        d_front_tile = tile_grid[d_front_y_int, d_front_x_int]
        d_front_color = color_grid[d_front_y_int, d_front_x_int]
        d_is_pickup_dir = ((d_front_tile == PYRAMID) & (d_front_color == BLUE)).astype(jnp.float32)
        pickup_hints = pickup_hints.at[d].set(d_is_pickup_dir)

    # ===== ASSEMBLE SCALAR FEATURES =====
    scalar_feats = jnp.array([
        # Agent state (6)
        agent_y_norm, agent_x_norm,
        step_norm,
        phase,
        pocket_empty,
        holding_green_ball,

        # Blue pyramid (12)
        blue_pyr_present,
        pyr_y_norm * blue_pyr_present,
        pyr_x_norm * blue_pyr_present,
        rel_pyr_dy * blue_pyr_present,
        rel_pyr_dx * blue_pyr_present,
        dist_to_pyr * blue_pyr_present,
        pyr_adj_any,
        pyr_up, pyr_down, pyr_left_f, pyr_right_f,

        # Yellow hex (12)
        yellow_hex_present,
        hex_y_norm,
        hex_x_norm,
        rel_hex_dy,
        rel_hex_dx,
        dist_to_hex,
        hex_adj_any,
        hex_up, hex_down, hex_left_f, hex_right_f,

        # Green ball on ground (3)
        green_ball_present,
        dist_ball_to_hex,
        ball_near_hex,

        # Active target (phase-weighted) (4)
        rel_target_dy,
        rel_target_dx,
        dist_to_target,
        facing_toward_target,

        # Front tile key features (4)
        front_is_blue_pyr,
        front_is_yellow_hex,
        front_is_floor,
        front_is_wall,

        # Placement analysis (3)
        front_floor_adj_hex,
        ready_to_pickup,
        ready_to_place,
    ], dtype=jnp.float32)  # 44

    obs = jnp.concatenate([
        scalar_feats,           # 44
        dir_oh,                 # 4
        pocket_tile_oh,         # 13
        pocket_color_oh,        # 12
        front_tile_oh,          # 13
        front_color_oh,         # 12
        local_blue_pyr,         # 49
        local_yellow_hex,       # 49
        local_floor_adj_hex,    # 49
        place_hints,            # 4
        pickup_hints,           # 4
    ])
    # Total: 44 + 4 + 13 + 12 + 13 + 12 + 49 + 49 + 49 + 4 + 4 = 253

    return obs.astype(jnp.float32)


def compute_reward(state, action, next_state):
    """
    Structurally different reward design to break the 78% plateau.
    
    Key changes:
    1. Add a CONTINUOUS reward for being adjacent to hex while holding ball
       (not just transition bonus) - this helps agent learn to STAY near hex
    2. Add explicit reward for facing pyramid (continuous, not just transition)
    3. Use a 3-level hierarchical potential that distinguishes:
       - Phase 0a: pocket empty, pyramid present -> go to pyramid
       - Phase 0b: pocket empty, pyramid absent (already placed) -> done
       - Phase 1: holding green ball -> go to hex
    4. Stronger shaping multiplier
    5. Add reward for reducing distance to hex while holding ball (dense)
    """
    H = next_state.grid.shape[0]
    W = next_state.grid.shape[1]
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)

    tile_grid_cur = state.grid[:, :, 0]
    color_grid_cur = state.grid[:, :, 1]
    tile_grid_next = next_state.grid[:, :, 0]
    color_grid_next = next_state.grid[:, :, 1]

    ys = jnp.arange(H, dtype=jnp.float32)
    xs = jnp.arange(W, dtype=jnp.float32)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    # ===== LOCATE OBJECTS =====
    blue_pyr_mask_cur = (tile_grid_cur == PYRAMID) & (color_grid_cur == BLUE)
    blue_pyr_count_cur = jnp.sum(blue_pyr_mask_cur).astype(jnp.float32)
    blue_pyr_y = jnp.sum(yy * blue_pyr_mask_cur) / jnp.maximum(blue_pyr_count_cur, 1.0)
    blue_pyr_x = jnp.sum(xx * blue_pyr_mask_cur) / jnp.maximum(blue_pyr_count_cur, 1.0)

    yellow_hex_mask_cur = (tile_grid_cur == HEX) & (color_grid_cur == YELLOW)
    yellow_hex_count_cur = jnp.sum(yellow_hex_mask_cur).astype(jnp.float32)
    yellow_hex_y_cur = jnp.sum(yy * yellow_hex_mask_cur) / jnp.maximum(yellow_hex_count_cur, 1.0)
    yellow_hex_x_cur = jnp.sum(xx * yellow_hex_mask_cur) / jnp.maximum(yellow_hex_count_cur, 1.0)

    yellow_hex_mask_next = (tile_grid_next == HEX) & (color_grid_next == YELLOW)
    yellow_hex_count_next = jnp.sum(yellow_hex_mask_next).astype(jnp.float32)
    yellow_hex_y_next = jnp.sum(yy * yellow_hex_mask_next) / jnp.maximum(yellow_hex_count_next, 1.0)
    yellow_hex_x_next = jnp.sum(xx * yellow_hex_mask_next) / jnp.maximum(yellow_hex_count_next, 1.0)

    hex_y = jax.lax.select(yellow_hex_count_next > 0.5, yellow_hex_y_next, yellow_hex_y_cur)
    hex_x = jax.lax.select(yellow_hex_count_next > 0.5, yellow_hex_x_next, yellow_hex_x_cur)

    green_ball_mask_next = (tile_grid_next == BALL) & (color_grid_next == GREEN)
    green_ball_count_next = jnp.sum(green_ball_mask_next).astype(jnp.float32)
    green_ball_y_next = jnp.sum(yy * green_ball_mask_next) / jnp.maximum(green_ball_count_next, 1.0)
    green_ball_x_next = jnp.sum(xx * green_ball_mask_next) / jnp.maximum(green_ball_count_next, 1.0)

    # ===== AGENT POSITIONS =====
    agent_y_cur = state.agent.position[0].astype(jnp.float32)
    agent_x_cur = state.agent.position[1].astype(jnp.float32)
    agent_y_next = next_state.agent.position[0].astype(jnp.float32)
    agent_x_next = next_state.agent.position[1].astype(jnp.float32)

    # ===== POCKET STATES =====
    holding_green_ball_cur = ((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    holding_green_ball_next = ((next_state.agent.pocket[0] == BALL) & (next_state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    pocket_empty_cur = (state.agent.pocket[0] == EMPTY).astype(jnp.float32)
    pocket_empty_next = (next_state.agent.pocket[0] == EMPTY).astype(jnp.float32)

    # ===== MILESTONE 1: PICK UP BLUE PYRAMID =====
    just_picked_up = (holding_green_ball_cur < 0.5) & (holding_green_ball_next > 0.5)
    pickup_bonus = jax.lax.select(just_picked_up, jnp.float32(10.0), jnp.float32(0.0))

    # ===== MILESTONE 2: PLACE GREEN BALL NEAR HEX (SUCCESS) =====
    just_placed = (holding_green_ball_cur > 0.5) & (pocket_empty_next > 0.5)
    ball_to_hex_dist_raw = jnp.abs(green_ball_y_next - hex_y) + jnp.abs(green_ball_x_next - hex_x)
    placed_near_hex = just_placed & (ball_to_hex_dist_raw <= 1.5)
    placed_far = just_placed & (ball_to_hex_dist_raw > 1.5)

    success_bonus = jax.lax.select(placed_near_hex, jnp.float32(100.0), jnp.float32(0.0))
    wrong_place_penalty = jax.lax.select(placed_far, jnp.float32(-15.0), jnp.float32(0.0))

    # ===== PHASE-BASED POTENTIAL SHAPING =====
    def phi(ay, ax, holding_ball, pyr_count):
        dist_pyr = (jnp.abs(ay - blue_pyr_y) + jnp.abs(ax - blue_pyr_x)) / (H_f + W_f)
        dist_hex = (jnp.abs(ay - hex_y) + jnp.abs(ax - hex_x)) / (H_f + W_f)
        phi0 = -dist_pyr * pyr_count
        phi1 = -dist_hex
        return jax.lax.select(holding_ball > 0.5, phi1, phi0)

    phi_cur = phi(agent_y_cur, agent_x_cur, holding_green_ball_cur, blue_pyr_count_cur)
    phi_next = phi(agent_y_next, agent_x_next, holding_green_ball_next, blue_pyr_count_cur)

    gamma = 0.99
    shaping = (gamma * phi_next - phi_cur) * 3.0

    # ===== FRONT TILE ANALYSIS =====
    agent_y_cur_int = state.agent.position[0].astype(jnp.int32)
    agent_x_cur_int = state.agent.position[1].astype(jnp.int32)
    dy_cur = DIRECTIONS[state.agent.direction, 0]
    dx_cur = DIRECTIONS[state.agent.direction, 1]
    front_y_cur = jnp.clip(agent_y_cur_int + dy_cur, 0, H - 1)
    front_x_cur = jnp.clip(agent_x_cur_int + dx_cur, 0, W - 1)
    front_tile_cur = tile_grid_cur[front_y_cur, front_x_cur]
    front_color_cur = color_grid_cur[front_y_cur, front_x_cur]
    facing_blue_pyr_cur = ((front_tile_cur == PYRAMID) & (front_color_cur == BLUE)).astype(jnp.float32)

    agent_y_next_int = next_state.agent.position[0].astype(jnp.int32)
    agent_x_next_int = next_state.agent.position[1].astype(jnp.int32)
    dy_next = DIRECTIONS[next_state.agent.direction, 0]
    dx_next = DIRECTIONS[next_state.agent.direction, 1]
    front_y_next = jnp.clip(agent_y_next_int + dy_next, 0, H - 1)
    front_x_next = jnp.clip(agent_x_next_int + dx_next, 0, W - 1)
    front_tile_next = tile_grid_next[front_y_next, front_x_next]
    front_color_next = color_grid_next[front_y_next, front_x_next]
    facing_blue_pyr_next = ((front_tile_next == PYRAMID) & (front_color_next == BLUE)).astype(jnp.float32)

    # Transition bonus for facing pyramid
    just_faced_pyr = (facing_blue_pyr_cur < 0.5) & (facing_blue_pyr_next > 0.5) & (pocket_empty_cur > 0.5)
    face_pyr_bonus = jax.lax.select(just_faced_pyr, jnp.float32(1.0), jnp.float32(0.0))

    # CONTINUOUS reward for facing pyramid (helps agent learn to orient correctly)
    # Small reward for each step where agent faces pyramid while pocket empty
    continuous_face_pyr = facing_blue_pyr_next * pocket_empty_cur * 0.2

    # ===== READY TO PLACE ANALYSIS =====
    front_y_next_f = front_y_next.astype(jnp.float32)
    front_x_next_f = front_x_next.astype(jnp.float32)
    front_to_hex_dist_next = jnp.abs(front_y_next_f - hex_y) + jnp.abs(front_x_next_f - hex_x)
    front_floor_next = (front_tile_next == FLOOR).astype(jnp.float32)
    front_floor_adj_hex_next = front_floor_next * (front_to_hex_dist_next <= 1.5).astype(jnp.float32)

    front_y_cur_f = front_y_cur.astype(jnp.float32)
    front_x_cur_f = front_x_cur.astype(jnp.float32)
    front_to_hex_dist_cur = jnp.abs(front_y_cur_f - hex_y) + jnp.abs(front_x_cur_f - hex_x)
    front_floor_cur = (front_tile_cur == FLOOR).astype(jnp.float32)
    front_floor_adj_hex_cur = front_floor_cur * (front_to_hex_dist_cur <= 1.5).astype(jnp.float32)

    # Transition bonus for ready-to-place
    just_ready_to_place = (front_floor_adj_hex_cur < 0.5) & (front_floor_adj_hex_next > 0.5) & (holding_green_ball_cur > 0.5)
    ready_place_bonus = jax.lax.select(just_ready_to_place, jnp.float32(5.0), jnp.float32(0.0))

    # CONTINUOUS reward for being in ready-to-place state
    continuous_ready_place = front_floor_adj_hex_next * holding_green_ball_next * 1.0

    # ===== ADJACENCY TO HEX WHILE HOLDING BALL =====
    dist_to_hex_next = jnp.abs(agent_y_next - hex_y) + jnp.abs(agent_x_next - hex_x)
    adj_to_hex_next = (dist_to_hex_next <= 1.0).astype(jnp.float32)
    dist_to_hex_cur = jnp.abs(agent_y_cur - hex_y) + jnp.abs(agent_x_cur - hex_x)
    adj_to_hex_cur = (dist_to_hex_cur <= 1.0).astype(jnp.float32)

    # Transition bonus for reaching hex adjacency
    just_reached_hex_adj = (adj_to_hex_cur < 0.5) & (adj_to_hex_next > 0.5) & (holding_green_ball_cur > 0.5)
    hex_adj_bonus = jax.lax.select(just_reached_hex_adj, jnp.float32(5.0), jnp.float32(0.0))

    # CONTINUOUS reward for being adjacent to hex while holding ball
    # This is key: agent should STAY near hex and learn to place
    continuous_hex_adj = adj_to_hex_next * holding_green_ball_next * 0.3

    # ===== DENSE DISTANCE SHAPING (additional, phase-specific) =====
    # Phase 0: reward getting closer to pyramid
    dist_to_pyr_cur = (jnp.abs(agent_y_cur - blue_pyr_y) + jnp.abs(agent_x_cur - blue_pyr_x)) / (H_f + W_f)
    dist_to_pyr_next = (jnp.abs(agent_y_next - blue_pyr_y) + jnp.abs(agent_x_next - blue_pyr_x)) / (H_f + W_f)
    delta_dist_pyr = (dist_to_pyr_cur - dist_to_pyr_next) * pocket_empty_cur * blue_pyr_count_cur * 1.0

    # Phase 1: reward getting closer to hex
    dist_to_hex_cur_f = (jnp.abs(agent_y_cur - hex_y) + jnp.abs(agent_x_cur - hex_x)) / (H_f + W_f)
    dist_to_hex_next_f = (jnp.abs(agent_y_next - hex_y) + jnp.abs(agent_x_next - hex_x)) / (H_f + W_f)
    delta_dist_hex = (dist_to_hex_cur_f - dist_to_hex_next_f) * holding_green_ball_cur * 1.5

    # ===== STEP PENALTY =====
    step_penalty = jnp.float32(-0.01)

    total_reward = (
        pickup_bonus
        + success_bonus
        + wrong_place_penalty
        + shaping
        + face_pyr_bonus
        + continuous_face_pyr
        + ready_place_bonus
        + continuous_ready_place
        + hex_adj_bonus
        + continuous_hex_adj
        + delta_dist_pyr
        + delta_dist_hex
        + step_penalty
    )

    return total_reward.astype(jnp.float32)
