"""
Best MDP Interface — evolved by LIMEN

Task:         Pick up the blue pyramid (transforms to green ball), place near yellow hex.
Success rate: 38%
Obs dim:      238
Generation:   2
Iteration:    30
Mode:         full
"""

import jax
import jax.numpy as jnp

DIRECTIONS = jnp.array([(-1, 0), (0, 1), (1, 0), (0, -1)], dtype=jnp.int32)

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
    H, W = state.grid.shape[:2]
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)
    max_dist = H_f + W_f

    ay = state.agent.position[0].astype(jnp.float32)
    ax = state.agent.position[1].astype(jnp.float32)
    ay_int = state.agent.position[0].astype(jnp.int32)
    ax_int = state.agent.position[1].astype(jnp.int32)

    # Agent position normalized
    agent_y_norm = ay / (H_f - 1)
    agent_x_norm = ax / (W_f - 1)

    # Agent direction one-hot
    dir_oh = jax.nn.one_hot(state.agent.direction, 4)

    # Pocket info
    pocket_tile_oh = jax.nn.one_hot(state.agent.pocket[0], 13)
    pocket_color_oh = jax.nn.one_hot(state.agent.pocket[1], 12)
    pocket_empty = (state.agent.pocket[0] == 0).astype(jnp.float32)
    holding_green_ball = ((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    holding_blue_pyramid = ((state.agent.pocket[0] == PYRAMID) & (state.agent.pocket[1] == BLUE)).astype(jnp.float32)

    # Grid meshgrid
    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    # Find blue pyramid on grid
    bp_mask = (state.grid[:, :, 0] == PYRAMID) & (state.grid[:, :, 1] == BLUE)
    bp_count = jnp.sum(bp_mask).astype(jnp.float32)
    bp_y = jnp.sum(yy * bp_mask).astype(jnp.float32) / jnp.maximum(bp_count, 1.0)
    bp_x = jnp.sum(xx * bp_mask).astype(jnp.float32) / jnp.maximum(bp_count, 1.0)
    bp_exists = jnp.minimum(bp_count, 1.0)

    bp_y_norm = bp_y / (H_f - 1)
    bp_x_norm = bp_x / (W_f - 1)
    rel_bp_y = (bp_y - ay) / H_f
    rel_bp_x = (bp_x - ax) / W_f
    dist_to_bp = (jnp.abs(bp_y - ay) + jnp.abs(bp_x - ax)) / max_dist

    # Find yellow hex on grid
    yh_mask = (state.grid[:, :, 0] == HEX) & (state.grid[:, :, 1] == YELLOW)
    yh_count = jnp.sum(yh_mask).astype(jnp.float32)
    yh_y = jnp.sum(yy * yh_mask).astype(jnp.float32) / jnp.maximum(yh_count, 1.0)
    yh_x = jnp.sum(xx * yh_mask).astype(jnp.float32) / jnp.maximum(yh_count, 1.0)
    yh_exists = jnp.minimum(yh_count, 1.0)

    yh_y_norm = yh_y / (H_f - 1)
    yh_x_norm = yh_x / (W_f - 1)
    rel_yh_y = (yh_y - ay) / H_f
    rel_yh_x = (yh_x - ax) / W_f
    dist_to_yh = (jnp.abs(yh_y - ay) + jnp.abs(yh_x - ax)) / max_dist

    # Find placed green ball on grid
    gb_mask = (state.grid[:, :, 0] == BALL) & (state.grid[:, :, 1] == GREEN)
    gb_count = jnp.sum(gb_mask).astype(jnp.float32)
    gb_y = jnp.sum(yy * gb_mask).astype(jnp.float32) / jnp.maximum(gb_count, 1.0)
    gb_x = jnp.sum(xx * gb_mask).astype(jnp.float32) / jnp.maximum(gb_count, 1.0)
    gb_exists = jnp.minimum(gb_count, 1.0)

    gb_y_norm = gb_y / (H_f - 1)
    gb_x_norm = gb_x / (W_f - 1)
    rel_gb_y = (gb_y - ay) / H_f
    rel_gb_x = (gb_x - ax) / W_f
    dist_gb_to_yh = (jnp.abs(gb_y - yh_y) + jnp.abs(gb_x - yh_x)) / max_dist

    # Front tile info
    dy_dir = DIRECTIONS[state.agent.direction][0]
    dx_dir = DIRECTIONS[state.agent.direction][1]
    front_y = jnp.clip(ay_int + dy_dir, 0, H - 1)
    front_x = jnp.clip(ax_int + dx_dir, 0, W - 1)
    front_tile_oh = jax.nn.one_hot(state.grid[front_y, front_x, 0], 13)
    front_color_oh = jax.nn.one_hot(state.grid[front_y, front_x, 1], 12)
    front_is_bp = ((state.grid[front_y, front_x, 0] == PYRAMID) &
                   (state.grid[front_y, front_x, 1] == BLUE)).astype(jnp.float32)
    front_is_yh = ((state.grid[front_y, front_x, 0] == HEX) &
                   (state.grid[front_y, front_x, 1] == YELLOW)).astype(jnp.float32)
    front_is_floor = (state.grid[front_y, front_x, 0] == FLOOR).astype(jnp.float32)
    front_is_wall = (state.grid[front_y, front_x, 0] == WALL).astype(jnp.float32)
    front_dist_to_yh = (jnp.abs(front_y.astype(jnp.float32) - yh_y) +
                        jnp.abs(front_x.astype(jnp.float32) - yh_x)) / max_dist

    # Phase indicators
    phase_need_pickup = (bp_exists * (1.0 - holding_green_ball)).astype(jnp.float32)
    phase_need_place = holding_green_ball
    placed_near_hex = (gb_exists * (dist_gb_to_yh * max_dist <= 2.0).astype(jnp.float32)).astype(jnp.float32)

    # Unified current target direction
    target_y = jax.lax.select(holding_green_ball > 0.5, yh_y, bp_y)
    target_x = jax.lax.select(holding_green_ball > 0.5, yh_x, bp_x)
    rel_target_y = (target_y - ay) / H_f
    rel_target_x = (target_x - ax) / W_f
    dist_to_target = (jnp.abs(target_y - ay) + jnp.abs(target_x - ax)) / max_dist

    raw_dy = target_y - ay
    raw_dx = target_x - ax
    target_dist_raw = jnp.maximum(jnp.abs(raw_dy) + jnp.abs(raw_dx), 1.0)
    dir_to_target_y = raw_dy / target_dist_raw
    dir_to_target_x = raw_dx / target_dist_raw
    agent_dy_f = DIRECTIONS[state.agent.direction][0].astype(jnp.float32)
    agent_dx_f = DIRECTIONS[state.agent.direction][1].astype(jnp.float32)
    facing_target = agent_dy_f * dir_to_target_y + agent_dx_f * dir_to_target_x

    # Adjacency signals
    adj_to_bp = (jnp.abs(ay - bp_y) + jnp.abs(ax - bp_x) <= 1.0).astype(jnp.float32) * bp_exists
    adj_to_yh = (jnp.abs(ay - yh_y) + jnp.abs(ax - yh_x) <= 1.0).astype(jnp.float32) * yh_exists

    # Action readiness signals
    can_pickup_now = (front_is_bp * pocket_empty).astype(jnp.float32)
    front_adj_to_yh = (jnp.abs(front_y.astype(jnp.float32) - yh_y) +
                       jnp.abs(front_x.astype(jnp.float32) - yh_x) <= 1.0).astype(jnp.float32)
    ideal_putdown = (holding_green_ball * front_is_floor * front_adj_to_yh).astype(jnp.float32)
    can_putdown_near_yh = (holding_green_ball * adj_to_yh).astype(jnp.float32)

    # Distance from bp to yh (strategic)
    dist_bp_to_yh = (jnp.abs(bp_y - yh_y) + jnp.abs(bp_x - yh_x)) / max_dist

    # 4 adjacent tiles with detailed info
    adj_features = []
    for d in range(4):
        adj_dy = DIRECTIONS[d][0]
        adj_dx = DIRECTIONS[d][1]
        adj_y_pos = jnp.clip(ay_int + adj_dy, 0, H - 1)
        adj_x_pos = jnp.clip(ax_int + adj_dx, 0, W - 1)
        t = state.grid[adj_y_pos, adj_x_pos, 0]
        c = state.grid[adj_y_pos, adj_x_pos, 1]
        is_bp_adj = ((t == PYRAMID) & (c == BLUE)).astype(jnp.float32)
        is_yh_adj = ((t == HEX) & (c == YELLOW)).astype(jnp.float32)
        is_wall_adj = (t == WALL).astype(jnp.float32)
        is_floor_adj = (t == FLOOR).astype(jnp.float32)
        adj_dist_to_yh = (jnp.abs(adj_y_pos.astype(jnp.float32) - yh_y) +
                          jnp.abs(adj_x_pos.astype(jnp.float32) - yh_x)) / max_dist
        adj_features.extend([is_bp_adj, is_yh_adj, is_wall_adj, is_floor_adj, adj_dist_to_yh])
    adj_array = jnp.array(adj_features, dtype=jnp.float32)  # 4*5 = 20

    # Yellow hex neighbor info - critical for finding putdown spots
    yh_y_int = yh_y.astype(jnp.int32)
    yh_x_int = yh_x.astype(jnp.int32)
    yh_neighbor_features = []
    for d in range(4):
        nbr_dy = DIRECTIONS[d][0]
        nbr_dx = DIRECTIONS[d][1]
        nbr_y = jnp.clip(yh_y_int + nbr_dy, 0, H - 1)
        nbr_x = jnp.clip(yh_x_int + nbr_dx, 0, W - 1)
        nbr_tile = state.grid[nbr_y, nbr_x, 0]
        is_floor_nbr = (nbr_tile == FLOOR).astype(jnp.float32)
        rel_nbr_y = (nbr_y.astype(jnp.float32) - ay) / H_f
        rel_nbr_x = (nbr_x.astype(jnp.float32) - ax) / W_f
        dist_to_nbr = (jnp.abs(ay - nbr_y.astype(jnp.float32)) +
                       jnp.abs(ax - nbr_x.astype(jnp.float32))) / max_dist
        yh_neighbor_features.extend([is_floor_nbr, rel_nbr_y, rel_nbr_x, dist_to_nbr])
    yh_neighbor_array = jnp.array(yh_neighbor_features, dtype=jnp.float32)  # 4*4 = 16

    # Best putdown distance: minimum distance to any floor tile adjacent to yh
    best_putdown_dist = max_dist
    for d in range(4):
        nbr_dy = DIRECTIONS[d][0]
        nbr_dx = DIRECTIONS[d][1]
        nbr_y = jnp.clip(yh_y_int + nbr_dy, 0, H - 1)
        nbr_x = jnp.clip(yh_x_int + nbr_dx, 0, W - 1)
        nbr_tile = state.grid[nbr_y, nbr_x, 0]
        is_floor_nbr = (nbr_tile == FLOOR).astype(jnp.float32)
        dist_to_nbr_raw = (jnp.abs(ay - nbr_y.astype(jnp.float32)) +
                           jnp.abs(ax - nbr_x.astype(jnp.float32)))
        effective_dist = jax.lax.select(is_floor_nbr > 0.5, dist_to_nbr_raw, max_dist)
        best_putdown_dist = jnp.minimum(best_putdown_dist, effective_dist)
    best_putdown_dist_norm = best_putdown_dist / max_dist

    # When holding: distance to nearest valid putdown spot
    dist_to_putdown_spot = jax.lax.select(
        holding_green_ball > 0.5,
        best_putdown_dist_norm,
        jnp.float32(0.0)
    )

    # Front tile is adjacent to yh (ideal putdown position signal)
    front_is_ideal_putdown = (holding_green_ball * front_is_floor *
                              (front_dist_to_yh * max_dist <= 1.5).astype(jnp.float32)).astype(jnp.float32)

    # 5x5 local patch around agent
    ay_int2 = state.agent.position[0].astype(jnp.int32)
    ax_int2 = state.agent.position[1].astype(jnp.int32)
    patch_features = []
    for dy_off in range(-2, 3):
        for dx_off in range(-2, 3):
            py = jnp.clip(ay_int2 + dy_off, 0, H - 1)
            px = jnp.clip(ax_int2 + dx_off, 0, W - 1)
            tile_id = state.grid[py, px, 0]
            color_id = state.grid[py, px, 1]
            is_bp_p = ((tile_id == PYRAMID) & (color_id == BLUE)).astype(jnp.float32)
            is_yh_p = ((tile_id == HEX) & (color_id == YELLOW)).astype(jnp.float32)
            is_gb_p = ((tile_id == BALL) & (color_id == GREEN)).astype(jnp.float32)
            is_wall_p = (tile_id == WALL).astype(jnp.float32)
            patch_features.extend([is_bp_p, is_yh_p, is_gb_p, is_wall_p])
    patch_array = jnp.array(patch_features, dtype=jnp.float32)  # 25*4 = 100

    # Step progress
    step_norm = state.step_num.astype(jnp.float32) / 255.0

    obs = jnp.concatenate([
        # Agent state: 2+4=6
        jnp.array([agent_y_norm, agent_x_norm], dtype=jnp.float32),
        dir_oh.astype(jnp.float32),
        # Pocket: 13+12+3=28
        pocket_tile_oh.astype(jnp.float32),
        pocket_color_oh.astype(jnp.float32),
        jnp.array([pocket_empty, holding_green_ball, holding_blue_pyramid], dtype=jnp.float32),
        # Blue pyramid: 6
        jnp.array([bp_y_norm, bp_x_norm, bp_exists, rel_bp_y, rel_bp_x, dist_to_bp], dtype=jnp.float32),
        # Yellow hex: 6
        jnp.array([yh_y_norm, yh_x_norm, yh_exists, rel_yh_y, rel_yh_x, dist_to_yh], dtype=jnp.float32),
        # Placed green ball: 6
        jnp.array([gb_y_norm, gb_x_norm, gb_exists, rel_gb_y, rel_gb_x, dist_gb_to_yh], dtype=jnp.float32),
        # Strategic: 1
        jnp.array([dist_bp_to_yh], dtype=jnp.float32),
        # Front tile: 13+12+5=30
        front_tile_oh.astype(jnp.float32),
        front_color_oh.astype(jnp.float32),
        jnp.array([front_is_bp, front_is_yh, front_is_floor, front_is_wall, front_dist_to_yh], dtype=jnp.float32),
        # Phase info: 3
        jnp.array([phase_need_pickup, phase_need_place, placed_near_hex], dtype=jnp.float32),
        # Unified target: 6
        jnp.array([rel_target_y, rel_target_x, dist_to_target,
                   dir_to_target_y, dir_to_target_x, facing_target], dtype=jnp.float32),
        # Adjacency & action readiness: 7
        jnp.array([adj_to_bp, adj_to_yh, can_pickup_now, can_putdown_near_yh, ideal_putdown,
                   front_is_ideal_putdown, dist_to_putdown_spot], dtype=jnp.float32),
        # Adjacent tiles: 20
        adj_array,
        # YH neighbor putdown info: 16
        yh_neighbor_array,
        # Best putdown distance: 2
        jnp.array([best_putdown_dist_norm, dist_to_putdown_spot], dtype=jnp.float32),
        # Local patch: 100
        patch_array,
        # Step: 1
        jnp.array([step_norm], dtype=jnp.float32),
    ])
    # Total: 6+28+6+6+6+1+30+3+6+7+20+16+2+100+1 = 238
    return obs.astype(jnp.float32)


def compute_reward(state, action, next_state):
    H, W = state.grid.shape[:2]
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)
    max_dist = H_f + W_f

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    # ---- Yellow hex ----
    yh_mask = (state.grid[:, :, 0] == HEX) & (state.grid[:, :, 1] == YELLOW)
    yh_count = jnp.sum(yh_mask).astype(jnp.float32)
    yh_y = jnp.sum(yy * yh_mask).astype(jnp.float32) / jnp.maximum(yh_count, 1.0)
    yh_x = jnp.sum(xx * yh_mask).astype(jnp.float32) / jnp.maximum(yh_count, 1.0)

    yh_mask_next = (next_state.grid[:, :, 0] == HEX) & (next_state.grid[:, :, 1] == YELLOW)
    yh_count_next = jnp.sum(yh_mask_next).astype(jnp.float32)
    yh_y_next = jnp.sum(yy * yh_mask_next).astype(jnp.float32) / jnp.maximum(yh_count_next, 1.0)
    yh_x_next = jnp.sum(xx * yh_mask_next).astype(jnp.float32) / jnp.maximum(yh_count_next, 1.0)

    # ---- Blue pyramid ----
    bp_mask = (state.grid[:, :, 0] == PYRAMID) & (state.grid[:, :, 1] == BLUE)
    bp_count = jnp.sum(bp_mask).astype(jnp.float32)
    bp_y = jnp.sum(yy * bp_mask).astype(jnp.float32) / jnp.maximum(bp_count, 1.0)
    bp_x = jnp.sum(xx * bp_mask).astype(jnp.float32) / jnp.maximum(bp_count, 1.0)

    bp_mask_next = (next_state.grid[:, :, 0] == PYRAMID) & (next_state.grid[:, :, 1] == BLUE)
    bp_count_next = jnp.sum(bp_mask_next).astype(jnp.float32)
    bp_y_next = jnp.sum(yy * bp_mask_next).astype(jnp.float32) / jnp.maximum(bp_count_next, 1.0)
    bp_x_next = jnp.sum(xx * bp_mask_next).astype(jnp.float32) / jnp.maximum(bp_count_next, 1.0)

    # ---- Holding states ----
    holding_gb_cur = ((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    holding_gb_next = ((next_state.agent.pocket[0] == BALL) & (next_state.agent.pocket[1] == GREEN)).astype(jnp.float32)

    # ---- Agent positions ----
    ay_cur = state.agent.position[0].astype(jnp.float32)
    ax_cur = state.agent.position[1].astype(jnp.float32)
    ay_next = next_state.agent.position[0].astype(jnp.float32)
    ax_next = next_state.agent.position[1].astype(jnp.float32)

    # ---- Distances to blue pyramid ----
    dist_to_bp_cur = jnp.abs(ay_cur - bp_y) + jnp.abs(ax_cur - bp_x)
    dist_to_bp_next = jnp.abs(ay_next - bp_y_next) + jnp.abs(ax_next - bp_x_next)

    # ---- Distances to yellow hex ----
    dist_to_yh_cur = jnp.abs(ay_cur - yh_y) + jnp.abs(ax_cur - yh_x)
    dist_to_yh_next = jnp.abs(ay_next - yh_y_next) + jnp.abs(ax_next - yh_x_next)

    # ---- Green ball placed on grid ----
    gb_mask_cur = (state.grid[:, :, 0] == BALL) & (state.grid[:, :, 1] == GREEN)
    gb_count_cur = jnp.sum(gb_mask_cur).astype(jnp.float32)
    gb_y_cur = jnp.sum(yy * gb_mask_cur).astype(jnp.float32) / jnp.maximum(gb_count_cur, 1.0)
    gb_x_cur = jnp.sum(xx * gb_mask_cur).astype(jnp.float32) / jnp.maximum(gb_count_cur, 1.0)
    dist_gb_to_yh_cur = jnp.abs(gb_y_cur - yh_y) + jnp.abs(gb_x_cur - yh_x)

    gb_mask_next = (next_state.grid[:, :, 0] == BALL) & (next_state.grid[:, :, 1] == GREEN)
    gb_count_next = jnp.sum(gb_mask_next).astype(jnp.float32)
    gb_y_next = jnp.sum(yy * gb_mask_next).astype(jnp.float32) / jnp.maximum(gb_count_next, 1.0)
    gb_x_next = jnp.sum(xx * gb_mask_next).astype(jnp.float32) / jnp.maximum(gb_count_next, 1.0)
    dist_gb_to_yh_next = jnp.abs(gb_y_next - yh_y_next) + jnp.abs(gb_x_next - yh_x_next)

    # ---- Key transition events ----
    just_picked_up = ((holding_gb_cur < 0.5) & (holding_gb_next > 0.5)).astype(jnp.float32)
    just_placed = ((holding_gb_cur > 0.5) & (holding_gb_next < 0.5)).astype(jnp.float32)

    # ---- Success conditions ----
    success_cur = (gb_count_cur > 0.5) & (dist_gb_to_yh_cur <= 2.0)
    success_next = (gb_count_next > 0.5) & (dist_gb_to_yh_next <= 2.0)

    # =====================================================================
    # REWARD DESIGN: Strictly ordered potential function
    #
    # Key improvement: Phase 2 uses distance to nearest valid putdown spot
    # (floor tile adjacent to hex) rather than distance to hex itself.
    # This gives better guidance for the actual placement sub-task.
    #
    # Potential ordering:
    #   Phase 1: not holding, bp on grid -> phi in [-max_dist, 0]
    #   Phase 2: holding gb              -> phi in [GAP1 - max_dist, GAP1]
    #   Phase 3: success                 -> phi = GAP1 + GAP2
    # =====================================================================

    GAP1 = max_dist * 5.0
    GAP2 = max_dist * 5.0

    # ---- Compute nearest putdown spot distance ----
    yh_y_int_cur = yh_y.astype(jnp.int32)
    yh_x_int_cur = yh_x.astype(jnp.int32)
    yh_y_int_next = yh_y_next.astype(jnp.int32)
    yh_x_int_next = yh_x_next.astype(jnp.int32)

    best_putdown_cur = max_dist
    for d in range(4):
        nbr_dy = DIRECTIONS[d][0]
        nbr_dx = DIRECTIONS[d][1]
        nbr_y_c = jnp.clip(yh_y_int_cur + nbr_dy, 0, H - 1)
        nbr_x_c = jnp.clip(yh_x_int_cur + nbr_dx, 0, W - 1)
        nbr_tile_c = state.grid[nbr_y_c, nbr_x_c, 0]
        is_floor_c = (nbr_tile_c == FLOOR).astype(jnp.float32)
        dist_c = jnp.abs(ay_cur - nbr_y_c.astype(jnp.float32)) + jnp.abs(ax_cur - nbr_x_c.astype(jnp.float32))
        eff_dist_c = jax.lax.select(is_floor_c > 0.5, dist_c, max_dist)
        best_putdown_cur = jnp.minimum(best_putdown_cur, eff_dist_c)

    best_putdown_next = max_dist
    for d in range(4):
        nbr_dy = DIRECTIONS[d][0]
        nbr_dx = DIRECTIONS[d][1]
        nbr_y_n = jnp.clip(yh_y_int_next + nbr_dy, 0, H - 1)
        nbr_x_n = jnp.clip(yh_x_int_next + nbr_dx, 0, W - 1)
        nbr_tile_n = next_state.grid[nbr_y_n, nbr_x_n, 0]
        is_floor_n = (nbr_tile_n == FLOOR).astype(jnp.float32)
        dist_n = jnp.abs(ay_next - nbr_y_n.astype(jnp.float32)) + jnp.abs(ax_next - nbr_x_n.astype(jnp.float32))
        eff_dist_n = jax.lax.select(is_floor_n > 0.5, dist_n, max_dist)
        best_putdown_next = jnp.minimum(best_putdown_next, eff_dist_n)

    # Phase 1 potential: negative distance to bp
    phi_cur_p1 = jax.lax.select(
        (bp_count > 0.5) & (holding_gb_cur < 0.5),
        -dist_to_bp_cur,
        jnp.float32(0.0)
    )
    phi_next_p1 = jax.lax.select(
        (bp_count_next > 0.5) & (holding_gb_next < 0.5),
        -dist_to_bp_next,
        jnp.float32(0.0)
    )

    # Phase 2 potential: GAP1 - distance to nearest putdown spot
    phi_cur_p2 = jax.lax.select(
        holding_gb_cur > 0.5,
        GAP1 - best_putdown_cur,
        jnp.float32(0.0)
    )
    phi_next_p2 = jax.lax.select(
        holding_gb_next > 0.5,
        GAP1 - best_putdown_next,
        jnp.float32(0.0)
    )

    # Phase 3 potential: success state
    phi_cur_p3 = jax.lax.select(
        success_cur,
        GAP1 + GAP2,
        jnp.float32(0.0)
    )
    phi_next_p3 = jax.lax.select(
        success_next,
        GAP1 + GAP2,
        jnp.float32(0.0)
    )

    phi_cur = phi_cur_p1 + phi_cur_p2 + phi_cur_p3
    phi_next = phi_next_p1 + phi_next_p2 + phi_next_p3

    # Potential-based shaping reward (gamma=1)
    shaping = phi_next - phi_cur

    # ---- Milestone bonuses ----
    # Pickup: strong signal for the transformation
    pickup_bonus = just_picked_up * 15.0

    # Placement: tiered reward based on proximity to hex
    placed_d1 = (dist_gb_to_yh_next <= 1.0).astype(jnp.float32)
    placed_d2 = (dist_gb_to_yh_next <= 2.0).astype(jnp.float32)
    placed_d3 = (dist_gb_to_yh_next <= 3.0).astype(jnp.float32)

    placement_bonus = just_placed * (
        placed_d1 * 30.0 +
        placed_d2 * (1.0 - placed_d1) * 18.0 +
        placed_d3 * (1.0 - placed_d2) * 8.0 +
        (1.0 - placed_d3) * 1.0  # tiny reward for placing at all
    )

    # Penalty for placing far from hex
    bad_placement = jax.lax.select(
        (just_placed > 0.5) & (dist_gb_to_yh_next > 4.0),
        jnp.float32(-8.0),
        jnp.float32(0.0)
    )

    # ---- Putdown action bonus when at ideal position ----
    # Reward the PUTDOWN action when holding and adjacent to hex
    # This directly bootstraps the placement behavior
    putdown_action = (action == ACTION_PUTDOWN).astype(jnp.float32)
    putdown_near_hex = putdown_action * holding_gb_cur * jax.lax.select(
        dist_to_yh_cur <= 2.0,
        jnp.float32(8.0),
        jnp.float32(0.0)
    )

    # ---- Sub-milestone: first adjacency to yh while holding ----
    adj_yh_holding_cur = jax.lax.select(
        (holding_gb_cur > 0.5) & (dist_to_yh_cur <= 1.5),
        jnp.float32(4.0),
        jnp.float32(0.0)
    )
    adj_yh_holding_next = jax.lax.select(
        (holding_gb_next > 0.5) & (dist_to_yh_next <= 1.5),
        jnp.float32(4.0),
        jnp.float32(0.0)
    )
    adj_yh_delta = jnp.maximum(0.0, adj_yh_holding_next - adj_yh_holding_cur)

    # Small time penalty
    time_penalty = jnp.float32(-0.005)

    total_reward = (shaping +
                    pickup_bonus +
                    placement_bonus +
                    bad_placement +
                    putdown_near_hex +
                    adj_yh_delta +
                    time_penalty)

    return total_reward.astype(jnp.float32)
