"""
Best MDP Interface — evolved by LIMEN

Task:         Pick up the blue pyramid (transforms to green ball), place near yellow hex.
Success rate: 11%
Obs dim:      247
Generation:   2
Iteration:    30
Mode:         full
"""

import jax
import jax.numpy as jnp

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
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    agent_y_int = state.agent.position[0].astype(jnp.int32)
    agent_x_int = state.agent.position[1].astype(jnp.int32)
    agent_y = state.agent.position[0].astype(jnp.float32)
    agent_x = state.agent.position[1].astype(jnp.float32)

    agent_y_norm = agent_y / (H_f - 1)
    agent_x_norm = agent_x / (W_f - 1)
    dir_oh = jax.nn.one_hot(state.agent.direction, 4)

    pocket_empty = (state.agent.pocket[0] == EMPTY).astype(jnp.float32)
    holding_green_ball = ((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    pocket_tile_norm = state.agent.pocket[0].astype(jnp.float32) / 12.0
    pocket_color_norm = state.agent.pocket[1].astype(jnp.float32) / 11.0

    # Blue pyramid
    blue_pyr_mask = (state.grid[:, :, 0] == PYRAMID) & (state.grid[:, :, 1] == BLUE)
    blue_pyr_count = jnp.sum(blue_pyr_mask).astype(jnp.float32)
    blue_pyr_y = jnp.sum(yy * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)
    blue_pyr_x = jnp.sum(xx * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)
    blue_pyr_exists = jnp.minimum(blue_pyr_count, 1.0)

    dist_to_pyr = (jnp.abs(agent_y - blue_pyr_y) + jnp.abs(agent_x - blue_pyr_x)) / (H_f + W_f)
    rel_y_to_pyr = (blue_pyr_y - agent_y) / (H_f - 1)
    rel_x_to_pyr = (blue_pyr_x - agent_x) / (W_f - 1)

    # Yellow hex
    yellow_hex_mask = (state.grid[:, :, 0] == HEX) & (state.grid[:, :, 1] == YELLOW)
    yellow_hex_count = jnp.sum(yellow_hex_mask).astype(jnp.float32)
    yellow_hex_y = jnp.sum(yy * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)
    yellow_hex_x = jnp.sum(xx * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)
    yellow_hex_exists = jnp.minimum(yellow_hex_count, 1.0)

    dist_to_hex = (jnp.abs(agent_y - yellow_hex_y) + jnp.abs(agent_x - yellow_hex_x)) / (H_f + W_f)
    rel_y_to_hex = (yellow_hex_y - agent_y) / (H_f - 1)
    rel_x_to_hex = (yellow_hex_x - agent_x) / (W_f - 1)

    # Front tile
    dy = DIRECTIONS[state.agent.direction][0]
    dx = DIRECTIONS[state.agent.direction][1]
    front_y = jnp.clip(agent_y_int + dy, 0, H - 1)
    front_x = jnp.clip(agent_x_int + dx, 0, W - 1)
    front_tile_id = state.grid[front_y, front_x, 0]
    front_tile_color = state.grid[front_y, front_x, 1]

    front_is_blue_pyr = ((front_tile_id == PYRAMID) & (front_tile_color == BLUE)).astype(jnp.float32)
    front_is_yellow_hex = ((front_tile_id == HEX) & (front_tile_color == YELLOW)).astype(jnp.float32)
    front_is_floor = (front_tile_id == FLOOR).astype(jnp.float32)
    front_tile_norm = front_tile_id.astype(jnp.float32) / 12.0
    front_color_norm = front_tile_color.astype(jnp.float32) / 11.0

    front_y_f = front_y.astype(jnp.float32)
    front_x_f = front_x.astype(jnp.float32)
    dist_front_to_hex_raw = jnp.abs(front_y_f - yellow_hex_y) + jnp.abs(front_x_f - yellow_hex_x)
    front_adj_hex = (dist_front_to_hex_raw <= 1.0).astype(jnp.float32)

    # KEY: Can act right now?
    can_pickup_now = front_is_blue_pyr * pocket_empty
    # Ready to place: holding ball, front is floor, front is adjacent to hex
    ready_to_place = holding_green_ball * front_is_floor * front_adj_hex

    # === PLACEMENT GEOMETRY ===
    # Find floor tiles adjacent to hex (valid placement targets)
    hex_y_int = yellow_hex_y.astype(jnp.int32)
    hex_x_int = yellow_hex_x.astype(jnp.int32)

    def get_hex_adj_info(offset):
        # Floor tile adjacent to hex
        ny = jnp.clip(hex_y_int + offset[0], 0, H - 1)
        nx = jnp.clip(hex_x_int + offset[1], 0, W - 1)
        tile = state.grid[ny, nx, 0]
        is_floor = (tile == FLOOR).astype(jnp.float32)
        ny_f = ny.astype(jnp.float32)
        nx_f = nx.astype(jnp.float32)

        # Distance from agent to this floor tile (placement target)
        dist_to_floor = (jnp.abs(agent_y - ny_f) + jnp.abs(agent_x - nx_f)) / (H_f + W_f)
        rel_y_floor = (ny_f - agent_y) / (H_f - 1)
        rel_x_floor = (nx_f - agent_x) / (W_f - 1)

        # The agent needs to stand on a tile ADJACENT to this floor tile (not the hex side)
        # i.e., agent at ny + offset[0], nx + offset[1] (one more step away from hex)
        agent_spot_y = jnp.clip(ny + offset[0], 0, H - 1)
        agent_spot_x = jnp.clip(nx + offset[1], 0, W - 1)
        agent_spot_tile = state.grid[agent_spot_y, agent_spot_x, 0]
        agent_spot_floor = (agent_spot_tile == FLOOR).astype(jnp.float32)

        agent_spot_y_f = agent_spot_y.astype(jnp.float32)
        agent_spot_x_f = agent_spot_x.astype(jnp.float32)

        dist_to_spot = (jnp.abs(agent_y - agent_spot_y_f) + jnp.abs(agent_x - agent_spot_x_f)) / (H_f + W_f)
        rel_y_spot = (agent_spot_y_f - agent_y) / (H_f - 1)
        rel_x_spot = (agent_spot_x_f - agent_x) / (W_f - 1)

        valid_setup = is_floor * agent_spot_floor

        return jnp.array([
            is_floor, dist_to_floor, rel_y_floor, rel_x_floor,
            valid_setup, dist_to_spot, rel_y_spot, rel_x_spot,
            agent_spot_y_f / (H_f - 1), agent_spot_x_f / (W_f - 1)
        ])

    hex_adj_info = jax.vmap(get_hex_adj_info)(DIRECTIONS)  # (4, 10)
    hex_adj_flat = hex_adj_info.reshape(-1)  # 40

    # Best floor tile adjacent to hex (placement target)
    floor_eff_dist = hex_adj_info[:, 1] + (1.0 - hex_adj_info[:, 0]) * 1000.0
    best_floor_idx = jnp.argmin(floor_eff_dist)
    best_floor_rel_y = hex_adj_info[best_floor_idx, 2]
    best_floor_rel_x = hex_adj_info[best_floor_idx, 3]
    best_floor_dist = hex_adj_info[best_floor_idx, 1]
    any_floor_adj_hex = jnp.any(hex_adj_info[:, 0] > 0.5).astype(jnp.float32)

    # Best valid agent spot (where to stand to place)
    spot_eff_dist = hex_adj_info[:, 5] + (1.0 - hex_adj_info[:, 4]) * 1000.0
    best_spot_idx = jnp.argmin(spot_eff_dist)
    best_spot_rel_y = hex_adj_info[best_spot_idx, 6]
    best_spot_rel_x = hex_adj_info[best_spot_idx, 7]
    best_spot_dist = hex_adj_info[best_spot_idx, 5]
    best_spot_abs_y = hex_adj_info[best_spot_idx, 8]
    best_spot_abs_x = hex_adj_info[best_spot_idx, 9]
    any_valid_spot = jnp.any(hex_adj_info[:, 4] > 0.5).astype(jnp.float32)

    # Is agent currently at a valid spot?
    agent_at_valid_spot = (best_spot_dist * (H_f + W_f) < 0.5).astype(jnp.float32) * any_valid_spot

    # Per-direction: can agent place in that direction right now?
    def check_place_dir(offset):
        ny = jnp.clip(agent_y_int + offset[0], 0, H - 1)
        nx = jnp.clip(agent_x_int + offset[1], 0, W - 1)
        tid = state.grid[ny, nx, 0]
        ny_f = ny.astype(jnp.float32)
        nx_f = nx.astype(jnp.float32)
        is_floor = (tid == FLOOR).astype(jnp.float32)
        d_hex = jnp.abs(ny_f - yellow_hex_y) + jnp.abs(nx_f - yellow_hex_x)
        adj_hex = (d_hex <= 1.0).astype(jnp.float32)
        return is_floor * adj_hex

    can_place_dirs = jax.vmap(check_place_dir)(DIRECTIONS)  # (4,)
    can_place_any_dir = jnp.any(can_place_dirs > 0.5).astype(jnp.float32)
    can_place_current_dir = can_place_dirs[state.agent.direction]

    # In-position: holding ball AND can place in current direction
    in_position = holding_green_ball * can_place_current_dir

    # Green ball placed state
    green_ball_mask = (state.grid[:, :, 0] == BALL) & (state.grid[:, :, 1] == GREEN)
    green_ball_count = jnp.sum(green_ball_mask).astype(jnp.float32)
    green_ball_y = jnp.sum(yy * green_ball_mask).astype(jnp.float32) / jnp.maximum(green_ball_count, 1.0)
    green_ball_x = jnp.sum(xx * green_ball_mask).astype(jnp.float32) / jnp.maximum(green_ball_count, 1.0)
    green_ball_exists = jnp.minimum(green_ball_count, 1.0)
    dist_gb_to_hex = (jnp.abs(green_ball_y - yellow_hex_y) + jnp.abs(green_ball_x - yellow_hex_x)) / (H_f + W_f)
    green_ball_adj_hex = green_ball_exists * ((dist_gb_to_hex * (H_f + W_f)) <= 1.0).astype(jnp.float32)

    # Task phases
    phase_pickup = blue_pyr_exists * (1.0 - holding_green_ball)
    phase_place = holding_green_ball
    task_done = green_ball_adj_hex

    step_norm = state.step_num.astype(jnp.float32) / 255.0

    # Phase-conditional target for navigation
    # Phase 1: go to pyramid
    # Phase 2: go to best floor tile adjacent to hex (placement target)
    target_y_norm = jnp.where(holding_green_ball > 0.5,
                               best_spot_abs_y,
                               blue_pyr_y / (H_f - 1))
    target_x_norm = jnp.where(holding_green_ball > 0.5,
                               best_spot_abs_x,
                               blue_pyr_x / (W_f - 1))
    rel_y_to_target = target_y_norm - agent_y_norm
    rel_x_to_target = target_x_norm - agent_x_norm
    dist_to_target = jnp.abs(rel_y_to_target) + jnp.abs(rel_x_to_target)

    # 5x5 local view
    VIEW_RADIUS = 2

    def get_local_cell(offset_y, offset_x):
        ny = jnp.clip(agent_y_int + offset_y, 0, H - 1)
        nx = jnp.clip(agent_x_int + offset_x, 0, W - 1)
        in_bounds = (
            ((agent_y_int + offset_y) >= 0) &
            ((agent_y_int + offset_y) < H) &
            ((agent_x_int + offset_x) >= 0) &
            ((agent_x_int + offset_x) < W)
        ).astype(jnp.float32)
        tid = state.grid[ny, nx, 0]
        tcol = state.grid[ny, nx, 1]
        is_blue_pyr = ((tid == PYRAMID) & (tcol == BLUE)).astype(jnp.float32) * in_bounds
        is_yellow_hex = ((tid == HEX) & (tcol == YELLOW)).astype(jnp.float32) * in_bounds
        is_floor = (tid == FLOOR).astype(jnp.float32) * in_bounds
        is_wall = (tid == WALL).astype(jnp.float32) * in_bounds
        ny_f = ny.astype(jnp.float32)
        nx_f = nx.astype(jnp.float32)
        adj_to_hex = ((jnp.abs(ny_f - yellow_hex_y) + jnp.abs(nx_f - yellow_hex_x)) <= 1.0).astype(jnp.float32) * in_bounds
        floor_adj_hex = is_floor * adj_to_hex
        return jnp.array([is_blue_pyr, is_yellow_hex, is_floor, is_wall, adj_to_hex, floor_adj_hex])

    offsets_y = jnp.arange(-VIEW_RADIUS, VIEW_RADIUS + 1)
    offsets_x = jnp.arange(-VIEW_RADIUS, VIEW_RADIUS + 1)
    oy_grid, ox_grid = jnp.meshgrid(offsets_y, offsets_x, indexing='ij')
    oy_flat = oy_grid.reshape(-1)
    ox_flat = ox_grid.reshape(-1)
    local_cells = jax.vmap(get_local_cell)(oy_flat, ox_flat)  # (25, 6)
    local_view_flat = local_cells.reshape(-1)  # 150

    obs = jnp.concatenate([
        # Agent state (10)
        jnp.array([agent_y_norm, agent_x_norm]),
        dir_oh,
        jnp.array([pocket_tile_norm, pocket_color_norm, pocket_empty, holding_green_ball]),

        # Blue pyramid (6)
        jnp.array([blue_pyr_exists, blue_pyr_y / (H_f - 1), blue_pyr_x / (W_f - 1),
                   dist_to_pyr, rel_y_to_pyr, rel_x_to_pyr]),

        # Yellow hex (6)
        jnp.array([yellow_hex_exists, yellow_hex_y / (H_f - 1), yellow_hex_x / (W_f - 1),
                   dist_to_hex, rel_y_to_hex, rel_x_to_hex]),

        # Front tile (6)
        jnp.array([front_tile_norm, front_color_norm,
                   front_is_blue_pyr, front_is_yellow_hex,
                   front_is_floor, front_adj_hex]),

        # Immediate action signals (4)
        jnp.array([can_pickup_now, ready_to_place, in_position, can_place_any_dir]),

        # Per-direction placement (4)
        can_place_dirs,

        # Best floor tile adjacent to hex (4)
        jnp.array([best_floor_rel_y, best_floor_rel_x, best_floor_dist, any_floor_adj_hex]),

        # Best agent spot for placing (6)
        jnp.array([best_spot_rel_y, best_spot_rel_x, best_spot_dist,
                   best_spot_abs_y, best_spot_abs_x, any_valid_spot]),

        # Agent at valid spot (1)
        jnp.array([agent_at_valid_spot]),

        # Full hex adj info (40)
        hex_adj_flat,

        # Phase-conditional navigation target (3)
        jnp.array([rel_y_to_target, rel_x_to_target, dist_to_target]),

        # Green ball placed state (3)
        jnp.array([green_ball_exists, dist_gb_to_hex, green_ball_adj_hex]),

        # Task phase (3)
        jnp.array([phase_pickup, phase_place, task_done]),

        jnp.array([step_norm]),

        # Local 5x5 view (150)
        local_view_flat,
    ], dtype=jnp.float32)
    # Total: 10+6+6+6+4+4+4+6+1+40+3+3+3+1+150 = 247

    return obs


def compute_reward(state, action, next_state):
    H, W = state.grid.shape[:2]
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    agent_y = state.agent.position[0].astype(jnp.float32)
    agent_x = state.agent.position[1].astype(jnp.float32)
    next_agent_y = next_state.agent.position[0].astype(jnp.float32)
    next_agent_x = next_state.agent.position[1].astype(jnp.float32)

    # Blue pyramid
    blue_pyr_mask = (state.grid[:, :, 0] == PYRAMID) & (state.grid[:, :, 1] == BLUE)
    blue_pyr_count = jnp.sum(blue_pyr_mask).astype(jnp.float32)
    blue_pyr_y = jnp.sum(yy * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)
    blue_pyr_x = jnp.sum(xx * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)
    blue_pyr_exists = jnp.minimum(blue_pyr_count, 1.0)

    # Yellow hex
    yellow_hex_mask = (state.grid[:, :, 0] == HEX) & (state.grid[:, :, 1] == YELLOW)
    yellow_hex_count = jnp.sum(yellow_hex_mask).astype(jnp.float32)
    yellow_hex_y = jnp.sum(yy * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)
    yellow_hex_x = jnp.sum(xx * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)

    next_yellow_hex_mask = (next_state.grid[:, :, 0] == HEX) & (next_state.grid[:, :, 1] == YELLOW)
    next_yellow_hex_count = jnp.sum(next_yellow_hex_mask).astype(jnp.float32)
    next_yellow_hex_y = jnp.sum(yy * next_yellow_hex_mask).astype(jnp.float32) / jnp.maximum(next_yellow_hex_count, 1.0)
    next_yellow_hex_x = jnp.sum(xx * next_yellow_hex_mask).astype(jnp.float32) / jnp.maximum(next_yellow_hex_count, 1.0)

    # Pocket transitions
    was_holding_green_ball = ((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    now_holding_green_ball = ((next_state.agent.pocket[0] == BALL) & (next_state.agent.pocket[1] == GREEN)).astype(jnp.float32)

    just_picked_up = (1.0 - was_holding_green_ball) * now_holding_green_ball
    just_placed = was_holding_green_ball * (1.0 - now_holding_green_ball)

    # Green ball in next state
    next_green_ball_mask = (next_state.grid[:, :, 0] == BALL) & (next_state.grid[:, :, 1] == GREEN)
    next_green_ball_count = jnp.sum(next_green_ball_mask).astype(jnp.float32)
    next_green_ball_y = jnp.sum(yy * next_green_ball_mask).astype(jnp.float32) / jnp.maximum(next_green_ball_count, 1.0)
    next_green_ball_x = jnp.sum(xx * next_green_ball_mask).astype(jnp.float32) / jnp.maximum(next_green_ball_count, 1.0)

    dist_placed_to_hex = (
        jnp.abs(next_green_ball_y - next_yellow_hex_y) + jnp.abs(next_green_ball_x - next_yellow_hex_x)
    )
    ball_adj_hex = (dist_placed_to_hex <= 1.0).astype(jnp.float32)
    ball_near_hex = (dist_placed_to_hex <= 2.0).astype(jnp.float32)
    success = just_placed * ball_adj_hex

    max_dist = H_f + W_f

    # ================================================================
    # STRUCTURALLY DIFFERENT REWARD DESIGN
    #
    # The key insight: we need to target the CORRECT sub-goal in phase 2.
    # The agent needs to be at position P such that P + direction = floor tile adj hex.
    # So target = floor tiles adjacent to hex (the agent stands on them and faces hex).
    # Wait - actually: agent stands at P, faces direction d, front tile = P+d.
    # For PUTDOWN to work: P+d must be floor AND adj to hex.
    # So the agent should navigate to a tile P where some direction d gives P+d = floor adj hex.
    #
    # Simplest correct target for phase 2: minimize distance to nearest floor tile adj to hex.
    # When agent is ON that floor tile, they can face the hex and PUTDOWN on the hex-adj tile.
    # Wait - if agent is ON the floor tile adj to hex, then front = hex (if facing hex).
    # That's not floor, so can't putdown there.
    #
    # Correct: agent at P, front = P+d = floor tile adj hex.
    # So P = floor_adj_hex_tile - d (one step further from hex).
    # The agent should be at a tile 2 steps from hex.
    #
    # For reward: find best "agent position" = tile 2 steps from hex in each direction.
    # Use distance to that as the phase 2 target.
    # ================================================================

    hex_y_int = yellow_hex_y.astype(jnp.int32)
    hex_x_int = yellow_hex_x.astype(jnp.int32)

    # For each direction d from hex:
    # - floor_tile = hex + d (must be floor)
    # - agent_spot = hex + 2*d (must be floor, agent stands here facing -d toward floor_tile)
    def get_agent_spot(offset):
        floor_y = jnp.clip(hex_y_int + offset[0], 0, H - 1)
        floor_x = jnp.clip(hex_x_int + offset[1], 0, W - 1)
        floor_tile = state.grid[floor_y, floor_x, 0]
        is_floor = (floor_tile == FLOOR).astype(jnp.float32)

        spot_y = jnp.clip(hex_y_int + 2 * offset[0], 0, H - 1)
        spot_x = jnp.clip(hex_x_int + 2 * offset[1], 0, W - 1)
        spot_tile = state.grid[spot_y, spot_x, 0]
        spot_is_floor = (spot_tile == FLOOR).astype(jnp.float32)

        spot_y_f = spot_y.astype(jnp.float32)
        spot_x_f = spot_x.astype(jnp.float32)

        valid = is_floor * spot_is_floor

        d_cur = jnp.abs(agent_y - spot_y_f) + jnp.abs(agent_x - spot_x_f)
        d_next = jnp.abs(next_agent_y - spot_y_f) + jnp.abs(next_agent_x - spot_x_f)

        eff = d_cur + (1.0 - valid) * 10000.0
        return jnp.array([eff, d_cur, d_next, valid])

    agent_spots = jax.vmap(get_agent_spot)(DIRECTIONS)  # (4, 4)
    best_spot_idx = jnp.argmin(agent_spots[:, 0])
    best_spot_d_cur = agent_spots[best_spot_idx, 1]
    best_spot_d_next = agent_spots[best_spot_idx, 2]
    any_valid_spot = jnp.any(agent_spots[:, 3] > 0.5)

    # Also find nearest floor tile adjacent to hex (simpler target)
    def get_floor_adj_hex(offset):
        ny = jnp.clip(hex_y_int + offset[0], 0, H - 1)
        nx = jnp.clip(hex_x_int + offset[1], 0, W - 1)
        tile = state.grid[ny, nx, 0]
        is_floor = (tile == FLOOR).astype(jnp.float32)
        ny_f = ny.astype(jnp.float32)
        nx_f = nx.astype(jnp.float32)
        d_cur = jnp.abs(agent_y - ny_f) + jnp.abs(agent_x - nx_f)
        d_next = jnp.abs(next_agent_y - ny_f) + jnp.abs(next_agent_x - nx_f)
        eff = d_cur + (1.0 - is_floor) * 10000.0
        return jnp.array([eff, d_cur, d_next, is_floor])

    floor_adj_spots = jax.vmap(get_floor_adj_hex)(DIRECTIONS)  # (4, 4)
    best_floor_idx = jnp.argmin(floor_adj_spots[:, 0])
    best_floor_d_cur = floor_adj_spots[best_floor_idx, 1]
    best_floor_d_next = floor_adj_spots[best_floor_idx, 2]
    any_valid_floor = jnp.any(floor_adj_spots[:, 3] > 0.5)

    # Use agent_spot distance as primary target (correct geometry)
    # Fallback: floor adj hex distance, then hex distance
    d_hex_cur = jnp.abs(agent_y - yellow_hex_y) + jnp.abs(agent_x - yellow_hex_x)
    d_hex_next = jnp.abs(next_agent_y - next_yellow_hex_y) + jnp.abs(next_agent_x - next_yellow_hex_x)

    # Phase 2 target: agent spot (2 steps from hex through floor tile)
    # If no valid agent spot, fall back to floor adj hex, then hex
    target_d_cur = jnp.where(any_valid_spot, best_spot_d_cur,
                              jnp.where(any_valid_floor, best_floor_d_cur, d_hex_cur))
    target_d_next = jnp.where(any_valid_spot, best_spot_d_next,
                               jnp.where(any_valid_floor, best_floor_d_next, d_hex_next))

    # Phase 1 target: pyramid
    d_pyr_cur = jnp.abs(agent_y - blue_pyr_y) + jnp.abs(agent_x - blue_pyr_x)
    d_pyr_next = jnp.abs(next_agent_y - blue_pyr_y) + jnp.abs(next_agent_x - blue_pyr_x)

    # ================================================================
    # 3-STAGE POTENTIAL FUNCTION WITH LARGE GAPS
    #
    # Stage 0 (not holding, pyr exists): phi = (1 - d_pyr/max_dist) in [0, 1]
    # Stage 1 (holding, not in position): phi = 10 + (1 - d_target/max_dist) in [10, 11]
    # Stage 2 (in position: holding AND front = floor adj hex): phi = 20 in [20, 20]
    #
    # Gaps: 9 between stage 0 and 1, 9 between stage 1 and 2
    # This makes it UNAMBIGUOUS that picking up is worth it,
    # and getting in position is worth it.
    # ================================================================

    # Check "in position" in current and next state
    cur_dy = DIRECTIONS[state.agent.direction][0]
    cur_dx = DIRECTIONS[state.agent.direction][1]
    cur_front_y = jnp.clip(state.agent.position[0].astype(jnp.int32) + cur_dy, 0, H - 1)
    cur_front_x = jnp.clip(state.agent.position[1].astype(jnp.int32) + cur_dx, 0, W - 1)
    cur_front_tile = state.grid[cur_front_y, cur_front_x, 0]
    cur_front_y_f = cur_front_y.astype(jnp.float32)
    cur_front_x_f = cur_front_x.astype(jnp.float32)
    cur_front_d_hex = jnp.abs(cur_front_y_f - yellow_hex_y) + jnp.abs(cur_front_x_f - yellow_hex_x)
    cur_in_position = ((cur_front_tile == FLOOR) & (cur_front_d_hex <= 1.0)).astype(jnp.float32)

    next_dy_dir = DIRECTIONS[next_state.agent.direction][0]
    next_dx_dir = DIRECTIONS[next_state.agent.direction][1]
    next_front_y = jnp.clip(next_state.agent.position[0].astype(jnp.int32) + next_dy_dir, 0, H - 1)
    next_front_x = jnp.clip(next_state.agent.position[1].astype(jnp.int32) + next_dx_dir, 0, W - 1)
    next_front_tile = next_state.grid[next_front_y, next_front_x, 0]
    next_front_y_f = next_front_y.astype(jnp.float32)
    next_front_x_f = next_front_x.astype(jnp.float32)
    next_front_d_hex = jnp.abs(next_front_y_f - next_yellow_hex_y) + jnp.abs(next_front_x_f - next_yellow_hex_x)
    next_in_position = ((next_front_tile == FLOOR) & (next_front_d_hex <= 1.0)).astype(jnp.float32)

    # Stage 0
    phi0_cur = (1.0 - d_pyr_cur / max_dist) * (1.0 - was_holding_green_ball) * blue_pyr_exists
    phi0_next = (1.0 - d_pyr_next / max_dist) * (1.0 - now_holding_green_ball) * blue_pyr_exists

    # Stage 1: holding but NOT in position
    phi1_cur = (10.0 + (1.0 - target_d_cur / max_dist)) * was_holding_green_ball * (1.0 - cur_in_position)
    phi1_next = (10.0 + (1.0 - target_d_next / max_dist)) * now_holding_green_ball * (1.0 - next_in_position)

    # Stage 2: in position (holding AND front = floor adj hex)
    phi2_cur = 20.0 * was_holding_green_ball * cur_in_position
    phi2_next = 20.0 * now_holding_green_ball * next_in_position

    phi_cur = phi0_cur + phi1_cur + phi2_cur
    phi_next = phi0_next + phi1_next + phi2_next

    shaping = phi_next - phi_cur

    # Milestone rewards
    pickup_bonus = just_picked_up * 5.0

    # Strong in-position bonus (continuous, not just on transition)
    # This keeps the agent in position once it gets there
    in_position_hold = now_holding_green_ball * next_in_position * 2.0

    # Success bonus
    success_bonus = success * 100.0

    # Near-success bonus (placed within 2 of hex)
    near_success = just_placed * ball_near_hex * (1.0 - ball_adj_hex) * 10.0

    # Penalty for placing far from hex (discourages random putdowns)
    bad_place_penalty = just_placed * (1.0 - ball_near_hex) * (-5.0)

    total_reward = (
        shaping
        + pickup_bonus
        + in_position_hold
        + success_bonus
        + near_success
        + bad_place_penalty
    )

    return total_reward.astype(jnp.float32)
