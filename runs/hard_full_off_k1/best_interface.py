"""
Best MDP Interface — evolved by LIMEN

Task:         Pick up the blue pyramid (transforms to green ball), place near yellow hex.
Success rate: 56%
Obs dim:      144
Generation:   2
Iteration:    30
Mode:         full
"""

import jax
import jax.numpy as jnp

DIRECTIONS = jnp.array([[-1, 0], [0, 1], [1, 0], [0, -1]], dtype=jnp.int32)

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

# Actions
ACTION_FORWARD = 0
ACTION_TURN_RIGHT = 1
ACTION_TURN_LEFT = 2
ACTION_PICKUP = 3
ACTION_PUTDOWN = 4
ACTION_TOGGLE = 5


def get_observation(state):
    H, W = state.grid.shape[0], state.grid.shape[1]
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)
    max_dist = H_f + W_f

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')
    yy_f = yy.astype(jnp.float32)
    xx_f = xx.astype(jnp.float32)

    # Agent position and direction
    agent_y = state.agent.position[0].astype(jnp.float32)
    agent_x = state.agent.position[1].astype(jnp.float32)
    norm_agent_y = agent_y / jnp.maximum(H_f - 1.0, 1.0)
    norm_agent_x = agent_x / jnp.maximum(W_f - 1.0, 1.0)
    dir_oh = jax.nn.one_hot(state.agent.direction, 4)

    # Pocket - one-hot encoding for clear signal
    pocket_tile_oh = jax.nn.one_hot(state.agent.pocket[0].astype(jnp.int32), 13)
    pocket_color_oh = jax.nn.one_hot(state.agent.pocket[1].astype(jnp.int32), 12)
    pocket_empty = (state.agent.pocket[0] == 0).astype(jnp.float32)
    holding_green_ball = ((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    phase = holding_green_ball  # 0 = pickup phase, 1 = place phase

    # Blue pyramid location
    bp_mask = (state.grid[:, :, 0] == PYRAMID) & (state.grid[:, :, 1] == BLUE)
    bp_count = jnp.sum(bp_mask).astype(jnp.float32)
    bp_y = jnp.sum(yy_f * bp_mask) / jnp.maximum(bp_count, 1.0)
    bp_x = jnp.sum(xx_f * bp_mask) / jnp.maximum(bp_count, 1.0)
    norm_bp_y = bp_y / jnp.maximum(H_f - 1.0, 1.0)
    norm_bp_x = bp_x / jnp.maximum(W_f - 1.0, 1.0)
    bp_exists = jnp.minimum(bp_count, 1.0)

    # Yellow hex location
    yh_mask = (state.grid[:, :, 0] == HEX) & (state.grid[:, :, 1] == YELLOW)
    yh_count = jnp.sum(yh_mask).astype(jnp.float32)
    yh_y = jnp.sum(yy_f * yh_mask) / jnp.maximum(yh_count, 1.0)
    yh_x = jnp.sum(xx_f * yh_mask) / jnp.maximum(yh_count, 1.0)
    norm_yh_y = yh_y / jnp.maximum(H_f - 1.0, 1.0)
    norm_yh_x = yh_x / jnp.maximum(W_f - 1.0, 1.0)
    yh_exists = jnp.minimum(yh_count, 1.0)

    # Relative vectors (agent -> targets)
    rel_bp_y = (bp_y - agent_y) / jnp.maximum(H_f, 1.0)
    rel_bp_x = (bp_x - agent_x) / jnp.maximum(W_f, 1.0)
    rel_yh_y = (yh_y - agent_y) / jnp.maximum(H_f, 1.0)
    rel_yh_x = (yh_x - agent_x) / jnp.maximum(W_f, 1.0)

    # Manhattan distances
    dist_agent_bp = (jnp.abs(agent_y - bp_y) + jnp.abs(agent_x - bp_x)) / jnp.maximum(max_dist, 1.0)
    dist_agent_yh = (jnp.abs(agent_y - yh_y) + jnp.abs(agent_x - yh_x)) / jnp.maximum(max_dist, 1.0)
    dist_bp_yh = (jnp.abs(bp_y - yh_y) + jnp.abs(bp_x - yh_x)) / jnp.maximum(max_dist, 1.0)

    # Front tile info
    dy = DIRECTIONS[state.agent.direction, 0]
    dx = DIRECTIONS[state.agent.direction, 1]
    front_y = jnp.clip(state.agent.position[0].astype(jnp.int32) + dy, 0, H - 1)
    front_x = jnp.clip(state.agent.position[1].astype(jnp.int32) + dx, 0, W - 1)
    front_tile_oh = jax.nn.one_hot(state.grid[front_y, front_x, 0].astype(jnp.int32), 13)
    front_color_oh = jax.nn.one_hot(state.grid[front_y, front_x, 1].astype(jnp.int32), 12)
    front_is_bp = ((state.grid[front_y, front_x, 0] == PYRAMID) & (state.grid[front_y, front_x, 1] == BLUE)).astype(jnp.float32)
    front_is_yh = ((state.grid[front_y, front_x, 0] == HEX) & (state.grid[front_y, front_x, 1] == YELLOW)).astype(jnp.float32)
    front_is_floor = (state.grid[front_y, front_x, 0] == FLOOR).astype(jnp.float32)
    front_y_f = front_y.astype(jnp.float32)
    front_x_f = front_x.astype(jnp.float32)
    # Distance from front tile to yellow hex (unnormalized for threshold check)
    dist_front_to_yh_raw = jnp.abs(front_y_f - yh_y) + jnp.abs(front_x_f - yh_x)
    dist_front_to_yh = dist_front_to_yh_raw / jnp.maximum(max_dist, 1.0)
    # Front tile is adjacent to yellow hex (distance == 1)
    front_adj_yh = (dist_front_to_yh_raw <= 1.5).astype(jnp.float32)
    # Ideal placement: front is floor AND adjacent to yh
    front_ideal_placement = front_is_floor * front_adj_yh

    # Action readiness
    can_pickup_bp = front_is_bp * pocket_empty
    can_place_near_yh = holding_green_ball * front_ideal_placement

    # Adjacency to targets
    adj_to_bp = (dist_agent_bp * max_dist <= 1.5).astype(jnp.float32) * bp_exists
    adj_to_yh = (dist_agent_yh * max_dist <= 1.5).astype(jnp.float32) * yh_exists

    # ---- PLACEMENT SPOT ANALYSIS ----
    # For each of the 4 neighbors of yellow hex, check if it's a valid placement spot (floor)
    # AND for each, compute the "approach position" (2 tiles from hex) where agent should stand
    # to face that placement spot.
    # Valid placement: agent stands at position P, faces position F where F is adjacent to hex.
    # So P = F + direction_away_from_hex, and F = hex + direction_to_F.
    yh_y_int = yh_y.astype(jnp.int32)
    yh_x_int = yh_x.astype(jnp.int32)

    # For each direction d, consider placing at hex_neighbor[d]
    # Agent would stand at hex_neighbor[d] + (-d) = 2 steps from hex in direction d
    placement_spot_info = []  # (is_valid, dist_to_spot, rel_y, rel_x)
    for d in range(4):
        ndy = DIRECTIONS[d, 0]
        ndx = DIRECTIONS[d, 1]
        # The tile to place on (adjacent to hex)
        place_y = jnp.clip(yh_y_int + ndy, 0, H - 1)
        place_x = jnp.clip(yh_x_int + ndx, 0, W - 1)
        is_floor_place = (state.grid[place_y, place_x, 0] == FLOOR).astype(jnp.float32)
        # Agent stands 2 tiles from hex (at place_y + ndy, place_x + ndx)
        # Actually agent stands at the place tile and faces the hex neighbor
        # Wait: agent is at place_y, place_x, facing direction d (toward hex)
        # But we want agent to face the placement tile, so agent stands at:
        # stand_y = place_y + ndy (one more step away from hex)
        # stand_x = place_x + ndx
        # and faces direction opposite to d (toward place tile which is toward hex)
        # Actually: agent at stand pos, facing toward place_y,place_x
        # Opposite direction of d:
        opp_dy = -ndy
        opp_dx = -ndx
        stand_y = jnp.clip(place_y + ndy, 0, H - 1)
        stand_x = jnp.clip(place_x + ndx, 0, W - 1)
        # Is the stand position a floor tile (agent can be there)?
        is_floor_stand = (state.grid[stand_y, stand_x, 0] == FLOOR).astype(jnp.float32)
        # Valid if both place tile and stand tile are floor
        is_valid = is_floor_place * is_floor_stand
        stand_y_f = stand_y.astype(jnp.float32)
        stand_x_f = stand_x.astype(jnp.float32)
        dist_to_stand = (jnp.abs(stand_y_f - agent_y) + jnp.abs(stand_x_f - agent_x)) / jnp.maximum(max_dist, 1.0)
        dist_to_stand_valid = dist_to_stand * is_valid + (1.0 - is_valid) * 1.0
        rel_stand_y = (stand_y_f - agent_y) / jnp.maximum(H_f, 1.0) * is_valid
        rel_stand_x = (stand_x_f - agent_x) / jnp.maximum(W_f, 1.0) * is_valid
        placement_spot_info.append((is_valid, dist_to_stand_valid, rel_stand_y, rel_stand_x))

    placement_valid_arr = jnp.stack([x[0] for x in placement_spot_info])
    placement_dist_arr = jnp.stack([x[1] for x in placement_spot_info])
    placement_rel_y_arr = jnp.stack([x[2] for x in placement_spot_info])
    placement_rel_x_arr = jnp.stack([x[3] for x in placement_spot_info])
    min_placement_dist = jnp.min(placement_dist_arr)

    # Best placement approach position
    best_place_idx = jnp.argmin(placement_dist_arr)
    best_place_rel_y = placement_rel_y_arr[best_place_idx]
    best_place_rel_x = placement_rel_x_arr[best_place_idx]

    # Also compute: for each hex neighbor that is floor, distance from agent
    # (simpler version: just need to be adjacent to hex with front tile adjacent to hex)
    yh_neighbors_floor = []
    yh_neighbors_dist = []
    for d in range(4):
        ndy = DIRECTIONS[d, 0]
        ndx = DIRECTIONS[d, 1]
        ny = jnp.clip(yh_y_int + ndy, 0, H - 1)
        nx = jnp.clip(yh_x_int + ndx, 0, W - 1)
        is_floor = (state.grid[ny, nx, 0] == FLOOR).astype(jnp.float32)
        yh_neighbors_floor.append(is_floor)
        ny_f = ny.astype(jnp.float32)
        nx_f = nx.astype(jnp.float32)
        d_from_agent = (jnp.abs(ny_f - agent_y) + jnp.abs(nx_f - agent_x)) / jnp.maximum(max_dist, 1.0)
        yh_neighbors_dist.append(d_from_agent * is_floor + (1.0 - is_floor) * 1.0)

    yh_neighbors_floor_arr = jnp.stack(yh_neighbors_floor)
    yh_neighbors_dist_arr = jnp.stack(yh_neighbors_dist)
    min_dist_to_hex_neighbor = jnp.min(yh_neighbors_dist_arr)

    # 4-directional neighbor scan
    scan_bp = []
    scan_yh = []
    scan_floor = []
    scan_dist_yh = []
    for d in range(4):
        sdy = DIRECTIONS[d, 0]
        sdx = DIRECTIONS[d, 1]
        sy = jnp.clip(state.agent.position[0].astype(jnp.int32) + sdy, 0, H - 1)
        sx = jnp.clip(state.agent.position[1].astype(jnp.int32) + sdx, 0, W - 1)
        scan_bp.append(((state.grid[sy, sx, 0] == PYRAMID) & (state.grid[sy, sx, 1] == BLUE)).astype(jnp.float32))
        scan_yh.append(((state.grid[sy, sx, 0] == HEX) & (state.grid[sy, sx, 1] == YELLOW)).astype(jnp.float32))
        scan_floor.append((state.grid[sy, sx, 0] == FLOOR).astype(jnp.float32))
        sy_f = sy.astype(jnp.float32)
        sx_f = sx.astype(jnp.float32)
        scan_dist_yh.append((jnp.abs(sy_f - yh_y) + jnp.abs(sx_f - yh_x)) / jnp.maximum(max_dist, 1.0))

    scan_bp_arr = jnp.stack(scan_bp)
    scan_yh_arr = jnp.stack(scan_yh)
    scan_floor_arr = jnp.stack(scan_floor)
    scan_dist_yh_arr = jnp.stack(scan_dist_yh)
    scan_near_yh_arr = (scan_dist_yh_arr * max_dist <= 1.5).astype(jnp.float32)

    # Directional alignment to targets
    dir_rel_bp = []
    dir_rel_yh = []
    for d in range(4):
        ddy = DIRECTIONS[d, 0].astype(jnp.float32)
        ddx = DIRECTIONS[d, 1].astype(jnp.float32)
        bp_vec_norm = jnp.maximum(jnp.abs(bp_y - agent_y) + jnp.abs(bp_x - agent_x), 1.0)
        yh_vec_norm = jnp.maximum(jnp.abs(yh_y - agent_y) + jnp.abs(yh_x - agent_x), 1.0)
        dot_bp = ddy * (bp_y - agent_y) / bp_vec_norm + ddx * (bp_x - agent_x) / bp_vec_norm
        dot_yh = ddy * (yh_y - agent_y) / yh_vec_norm + ddx * (yh_x - agent_x) / yh_vec_norm
        dir_rel_bp.append(dot_bp)
        dir_rel_yh.append(dot_yh)

    dir_rel_bp_arr = jnp.stack(dir_rel_bp)
    dir_rel_yh_arr = jnp.stack(dir_rel_yh)

    # Green ball on grid (if placed)
    gb_mask = (state.grid[:, :, 0] == BALL) & (state.grid[:, :, 1] == GREEN)
    gb_count = jnp.sum(gb_mask).astype(jnp.float32)
    gb_y = jnp.sum(yy_f * gb_mask) / jnp.maximum(gb_count, 1.0)
    gb_x = jnp.sum(xx_f * gb_mask) / jnp.maximum(gb_count, 1.0)
    gb_exists = jnp.minimum(gb_count, 1.0)
    dist_gb_to_yh = (jnp.abs(gb_y - yh_y) + jnp.abs(gb_x - yh_x)) / jnp.maximum(max_dist, 1.0)

    # Phase-gated navigation:
    # Phase 0: navigate to blue pyramid
    # Phase 1: navigate to best placement approach position
    nav_rel_y = (1.0 - phase) * rel_bp_y * bp_exists + phase * best_place_rel_y
    nav_rel_x = (1.0 - phase) * rel_bp_x * bp_exists + phase * best_place_rel_x
    nav_dist = (1.0 - phase) * dist_agent_bp * bp_exists + phase * min_placement_dist

    # Whether agent is currently in ideal placement position (front tile is floor adj to hex)
    in_placement_position = holding_green_ball * front_ideal_placement

    # Step progress
    step_norm = state.step_num.astype(jnp.float32) / 255.0

    obs = jnp.concatenate([
        # Agent state (6)
        jnp.array([norm_agent_y, norm_agent_x], dtype=jnp.float32),
        dir_oh.astype(jnp.float32),

        # Pocket state (27 = 13 + 12 + 2)
        pocket_tile_oh.astype(jnp.float32),
        pocket_color_oh.astype(jnp.float32),
        jnp.array([pocket_empty, holding_green_ball], dtype=jnp.float32),

        # Phase (1)
        jnp.array([phase], dtype=jnp.float32),

        # Object locations (9)
        jnp.array([norm_bp_y, norm_bp_x, bp_exists], dtype=jnp.float32),
        jnp.array([norm_yh_y, norm_yh_x, yh_exists], dtype=jnp.float32),
        jnp.array([dist_bp_yh, dist_agent_bp, dist_agent_yh], dtype=jnp.float32),

        # Relative vectors (4)
        jnp.array([rel_bp_y, rel_bp_x, rel_yh_y, rel_yh_x], dtype=jnp.float32),

        # Phase-gated navigation target (3)
        jnp.array([nav_rel_y, nav_rel_x, nav_dist], dtype=jnp.float32),

        # Front tile (30 = 13 + 12 + 5)
        front_tile_oh.astype(jnp.float32),
        front_color_oh.astype(jnp.float32),
        jnp.array([front_is_bp, front_is_yh, front_is_floor, dist_front_to_yh, front_adj_yh], dtype=jnp.float32),

        # Action readiness (3)
        jnp.array([can_pickup_bp, can_place_near_yh, in_placement_position], dtype=jnp.float32),

        # Adjacency (2)
        jnp.array([adj_to_bp, adj_to_yh], dtype=jnp.float32),

        # 4-directional scan (20 = 4*5)
        scan_bp_arr,
        scan_yh_arr,
        scan_floor_arr,
        scan_dist_yh_arr,
        scan_near_yh_arr,

        # Directional alignment to targets (8 = 4+4)
        dir_rel_bp_arr,
        dir_rel_yh_arr,

        # Green ball info (2)
        jnp.array([gb_exists, dist_gb_to_yh], dtype=jnp.float32),

        # Placement approach spots (4*4 + 2 + 1 = 19)
        placement_valid_arr,
        placement_dist_arr,
        placement_rel_y_arr,
        placement_rel_x_arr,
        jnp.array([best_place_rel_y, best_place_rel_x], dtype=jnp.float32),
        jnp.array([min_placement_dist], dtype=jnp.float32),

        # Yellow hex neighbors (4 + 4 + 1 = 9)
        yh_neighbors_floor_arr,
        yh_neighbors_dist_arr,
        jnp.array([min_dist_to_hex_neighbor], dtype=jnp.float32),

        # Step (1)
        jnp.array([step_norm], dtype=jnp.float32),
    ])
    # total: 6+27+1+9+4+3+30+3+2+20+8+2+19+9+1 = 144
    return obs


def compute_reward(state, action, next_state):
    H = state.grid.shape[0]
    W = state.grid.shape[1]
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)
    max_dist = H_f + W_f

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')
    yy_f = yy.astype(jnp.float32)
    xx_f = xx.astype(jnp.float32)

    # ---- Current state ----
    agent_y = state.agent.position[0].astype(jnp.float32)
    agent_x = state.agent.position[1].astype(jnp.float32)

    bp_mask_cur = (state.grid[:, :, 0] == PYRAMID) & (state.grid[:, :, 1] == BLUE)
    bp_count_cur = jnp.sum(bp_mask_cur).astype(jnp.float32)
    bp_y_cur = jnp.sum(yy_f * bp_mask_cur) / jnp.maximum(bp_count_cur, 1.0)
    bp_x_cur = jnp.sum(xx_f * bp_mask_cur) / jnp.maximum(bp_count_cur, 1.0)
    cur_bp_exists = (bp_count_cur > 0.5).astype(jnp.float32)

    yh_mask_cur = (state.grid[:, :, 0] == HEX) & (state.grid[:, :, 1] == YELLOW)
    yh_count_cur = jnp.sum(yh_mask_cur).astype(jnp.float32)
    yh_y_cur = jnp.sum(yy_f * yh_mask_cur) / jnp.maximum(yh_count_cur, 1.0)
    yh_x_cur = jnp.sum(xx_f * yh_mask_cur) / jnp.maximum(yh_count_cur, 1.0)

    cur_holding_gb = ((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    cur_pocket_empty = (state.agent.pocket[0] == 0).astype(jnp.float32)

    # ---- Next state ----
    next_agent_y = next_state.agent.position[0].astype(jnp.float32)
    next_agent_x = next_state.agent.position[1].astype(jnp.float32)

    bp_mask_next = (next_state.grid[:, :, 0] == PYRAMID) & (next_state.grid[:, :, 1] == BLUE)
    bp_count_next = jnp.sum(bp_mask_next).astype(jnp.float32)

    yh_mask_next = (next_state.grid[:, :, 0] == HEX) & (next_state.grid[:, :, 1] == YELLOW)
    yh_count_next = jnp.sum(yh_mask_next).astype(jnp.float32)
    yh_y_next = jnp.sum(yy_f * yh_mask_next) / jnp.maximum(yh_count_next, 1.0)
    yh_x_next = jnp.sum(xx_f * yh_mask_next) / jnp.maximum(yh_count_next, 1.0)

    next_holding_gb = ((next_state.agent.pocket[0] == BALL) & (next_state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    next_pocket_empty = (next_state.agent.pocket[0] == 0).astype(jnp.float32)
    next_bp_exists = (bp_count_next > 0.5).astype(jnp.float32)

    gb_mask_next = (next_state.grid[:, :, 0] == BALL) & (next_state.grid[:, :, 1] == GREEN)
    gb_count_next = jnp.sum(gb_mask_next).astype(jnp.float32)
    gb_y_next = jnp.sum(yy_f * gb_mask_next) / jnp.maximum(gb_count_next, 1.0)
    gb_x_next = jnp.sum(xx_f * gb_mask_next) / jnp.maximum(gb_count_next, 1.0)

    # ---- Distances (normalized) ----
    dist_to_bp_cur = (jnp.abs(agent_y - bp_y_cur) + jnp.abs(agent_x - bp_x_cur)) / jnp.maximum(max_dist, 1.0)
    dist_to_bp_next = (jnp.abs(next_agent_y - bp_y_cur) + jnp.abs(next_agent_x - bp_x_cur)) / jnp.maximum(max_dist, 1.0)

    dist_to_yh_cur = (jnp.abs(agent_y - yh_y_cur) + jnp.abs(agent_x - yh_x_cur)) / jnp.maximum(max_dist, 1.0)
    dist_to_yh_next = (jnp.abs(next_agent_y - yh_y_next) + jnp.abs(next_agent_x - yh_x_next)) / jnp.maximum(max_dist, 1.0)

    # ---- Find nearest valid placement approach spot ----
    # Agent needs to be at a floor tile, facing a floor tile adjacent to yellow hex
    # The "approach spot" is a floor tile that is 2 tiles from hex (agent stands there, faces hex-neighbor)
    yh_y_int = yh_y_cur.astype(jnp.int32)
    yh_x_int = yh_x_cur.astype(jnp.int32)

    # Approach: stand at hex_neighbor + direction, facing hex_neighbor
    min_approach_dist_cur = jnp.float32(1.0)
    min_approach_dist_next = jnp.float32(1.0)

    for d in range(4):
        ndy = DIRECTIONS[d, 0]
        ndx = DIRECTIONS[d, 1]
        # Tile adjacent to hex in direction d (this is where ball will be placed)
        place_y = jnp.clip(yh_y_int + ndy, 0, H - 1)
        place_x = jnp.clip(yh_x_int + ndx, 0, W - 1)
        is_floor_place = (state.grid[place_y, place_x, 0] == FLOOR).astype(jnp.float32)
        # Agent stands one more step away, facing the place tile
        stand_y = jnp.clip(place_y + ndy, 0, H - 1)
        stand_x = jnp.clip(place_x + ndx, 0, W - 1)
        is_floor_stand = (state.grid[stand_y, stand_x, 0] == FLOOR).astype(jnp.float32)
        is_valid = is_floor_place * is_floor_stand
        stand_y_f = stand_y.astype(jnp.float32)
        stand_x_f = stand_x.astype(jnp.float32)
        d_cur = (jnp.abs(stand_y_f - agent_y) + jnp.abs(stand_x_f - agent_x)) / jnp.maximum(max_dist, 1.0)
        d_next = (jnp.abs(stand_y_f - next_agent_y) + jnp.abs(stand_x_f - next_agent_x)) / jnp.maximum(max_dist, 1.0)
        d_cur_valid = d_cur * is_valid + (1.0 - is_valid) * 1.0
        d_next_valid = d_next * is_valid + (1.0 - is_valid) * 1.0
        min_approach_dist_cur = jnp.minimum(min_approach_dist_cur, d_cur_valid)
        min_approach_dist_next = jnp.minimum(min_approach_dist_next, d_next_valid)

    # Also compute distance to any hex-adjacent floor tile (simpler placement guidance)
    min_hex_neighbor_dist_cur = jnp.float32(1.0)
    min_hex_neighbor_dist_next = jnp.float32(1.0)
    for d in range(4):
        ndy = DIRECTIONS[d, 0]
        ndx = DIRECTIONS[d, 1]
        ny = jnp.clip(yh_y_int + ndy, 0, H - 1)
        nx = jnp.clip(yh_x_int + ndx, 0, W - 1)
        is_floor = (state.grid[ny, nx, 0] == FLOOR).astype(jnp.float32)
        ny_f = ny.astype(jnp.float32)
        nx_f = nx.astype(jnp.float32)
        d_cur = (jnp.abs(ny_f - agent_y) + jnp.abs(nx_f - agent_x)) / jnp.maximum(max_dist, 1.0)
        d_next = (jnp.abs(ny_f - next_agent_y) + jnp.abs(nx_f - next_agent_x)) / jnp.maximum(max_dist, 1.0)
        d_cur_valid = d_cur * is_floor + (1.0 - is_floor) * 1.0
        d_next_valid = d_next * is_floor + (1.0 - is_floor) * 1.0
        min_hex_neighbor_dist_cur = jnp.minimum(min_hex_neighbor_dist_cur, d_cur_valid)
        min_hex_neighbor_dist_next = jnp.minimum(min_hex_neighbor_dist_next, d_next_valid)

    # Use the closer of the two targets for phase 1 shaping
    # (either approach spot or hex neighbor - both are useful)
    min_placement_dist_cur = jnp.minimum(min_approach_dist_cur, min_hex_neighbor_dist_cur)
    min_placement_dist_next = jnp.minimum(min_approach_dist_next, min_hex_neighbor_dist_next)

    # ---- MILESTONE 1: Pick up blue pyramid (transforms to green ball) ----
    just_picked_up = (
        (bp_count_cur > 0.5) &
        (bp_count_next < 0.5) &
        (next_holding_gb > 0.5)
    ).astype(jnp.float32)
    pickup_bonus = just_picked_up * 15.0

    # ---- MILESTONE 2: Place green ball near yellow hex (terminal goal) ----
    dist_gb_to_yh_next = jnp.abs(gb_y_next - yh_y_next) + jnp.abs(gb_x_next - yh_x_next)

    # Success: placed adjacent to yh (distance <= 1)
    placed_adj_yh = (
        (cur_holding_gb > 0.5) &
        (next_pocket_empty > 0.5) &
        (gb_count_next > 0.5) &
        (dist_gb_to_yh_next <= 1.5)
    ).astype(jnp.float32)
    placement_bonus_adj = placed_adj_yh * 100.0

    # Partial success: placed within distance 2
    placed_near_yh = (
        (cur_holding_gb > 0.5) &
        (next_pocket_empty > 0.5) &
        (gb_count_next > 0.5) &
        (dist_gb_to_yh_next <= 2.5) &
        (dist_gb_to_yh_next > 1.5)
    ).astype(jnp.float32)
    placement_bonus_near = placed_near_yh * 20.0

    # Penalty for placing far from hex
    placed_far = (
        (cur_holding_gb > 0.5) &
        (next_pocket_empty > 0.5) &
        (gb_count_next > 0.5) &
        (dist_gb_to_yh_next > 2.5)
    ).astype(jnp.float32)
    bad_placement_penalty = placed_far * (-15.0)

    # ---- POTENTIAL-BASED SHAPING ----
    # Phase 0: approach blue pyramid
    # Phase 1: approach nearest valid placement position
    phi_cur_phase0 = cur_pocket_empty * cur_bp_exists * (-dist_to_bp_cur)
    phi_cur_phase1 = cur_holding_gb * (-min_placement_dist_cur)
    phi_cur = phi_cur_phase0 + phi_cur_phase1

    phi_next_phase0 = next_pocket_empty * next_bp_exists * (-dist_to_bp_next)
    phi_next_phase1 = next_holding_gb * (-min_placement_dist_next)
    phi_next = phi_next_phase0 + phi_next_phase1

    potential_shaping = (phi_next - phi_cur) * 5.0

    # ---- DENSE APPROACH SHAPING ----
    approach_bp = cur_pocket_empty * cur_bp_exists * (dist_to_bp_cur - dist_to_bp_next) * 3.0
    approach_placement = cur_holding_gb * (min_placement_dist_cur - min_placement_dist_next) * 3.0

    # ---- FACING REWARDS ----
    dy = DIRECTIONS[state.agent.direction, 0]
    dx = DIRECTIONS[state.agent.direction, 1]
    front_y = jnp.clip(state.agent.position[0].astype(jnp.int32) + dy, 0, H - 1)
    front_x = jnp.clip(state.agent.position[1].astype(jnp.int32) + dx, 0, W - 1)

    facing_bp = ((state.grid[front_y, front_x, 0] == PYRAMID) & (state.grid[front_y, front_x, 1] == BLUE)).astype(jnp.float32)
    facing_bp_reward = facing_bp * cur_pocket_empty * 2.0

    # ---- PLACEMENT POSITIONING ----
    front_y_f = front_y.astype(jnp.float32)
    front_x_f = front_x.astype(jnp.float32)
    dist_front_to_yh_raw = jnp.abs(front_y_f - yh_y_cur) + jnp.abs(front_x_f - yh_x_cur)
    front_is_floor = (state.grid[front_y, front_x, 0] == FLOOR).astype(jnp.float32)

    # Reward for being in ideal placement position (front tile is floor adjacent to yh)
    front_adj_yh = (dist_front_to_yh_raw <= 1.5).astype(jnp.float32)
    front_ideal = front_is_floor * front_adj_yh

    # Strong reward for being in placement position (but only once per step, not accumulating)
    in_placement_pos = cur_holding_gb * front_ideal
    placement_position_bonus = in_placement_pos * 3.0

    # ---- PICKUP ACTION BONUS ----
    is_pickup = (action == ACTION_PICKUP).astype(jnp.float32)
    pickup_action_bonus = is_pickup * cur_pocket_empty * facing_bp * 3.0

    # ---- PUTDOWN ACTION BONUS ----
    is_putdown = (action == ACTION_PUTDOWN).astype(jnp.float32)
    putdown_bonus = is_putdown * cur_holding_gb * front_ideal * 10.0

    # ---- HOLDING BONUS ----
    holding_bonus = cur_holding_gb * 0.2

    # ---- PROXIMITY BONUSES ----
    close_to_bp = cur_pocket_empty * cur_bp_exists * jax.lax.select(
        dist_to_bp_cur * max_dist <= 2.0, jnp.float32(0.5), jnp.float32(0.0)
    )
    close_to_placement = cur_holding_gb * jax.lax.select(
        min_placement_dist_cur * max_dist <= 2.0, jnp.float32(0.5), jnp.float32(0.0)
    )

    total_reward = (
        pickup_bonus +
        placement_bonus_adj +
        placement_bonus_near +
        bad_placement_penalty +
        potential_shaping +
        approach_bp +
        approach_placement +
        facing_bp_reward +
        placement_position_bonus +
        pickup_action_bonus +
        putdown_bonus +
        holding_bonus +
        close_to_bp +
        close_to_placement
    )

    return total_reward.astype(jnp.float32)
