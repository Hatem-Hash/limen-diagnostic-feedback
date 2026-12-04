"""
Best MDP Interface — evolved by LIMEN

Task:         Pick up the blue pyramid (transforms to green ball), place near yellow hex.
Success rate: 54%
Obs dim:      45
Generation:   3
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

# Action IDs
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
    max_dist = jnp.maximum(H_f + W_f - 2.0, 1.0)

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    tile_ids = state.grid[:, :, 0]
    tile_colors = state.grid[:, :, 1]

    agent_y = state.agent.position[0].astype(jnp.float32)
    agent_x = state.agent.position[1].astype(jnp.float32)
    norm_y = agent_y / jnp.maximum(H_f - 1.0, 1.0)
    norm_x = agent_x / jnp.maximum(W_f - 1.0, 1.0)

    dir_oh = jax.nn.one_hot(state.agent.direction, 4)

    # Pocket
    holding_green_ball = ((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    pocket_empty = (state.agent.pocket[0] == EMPTY).astype(jnp.float32)
    pocket_tile_norm = state.agent.pocket[0].astype(jnp.float32) / 12.0
    pocket_color_norm = state.agent.pocket[1].astype(jnp.float32) / 11.0

    # Blue pyramid
    bp_mask = (tile_ids == PYRAMID) & (tile_colors == BLUE)
    bp_count = jnp.sum(bp_mask).astype(jnp.float32)
    bp_y = jnp.sum(yy * bp_mask) / jnp.maximum(bp_count, 1.0)
    bp_x = jnp.sum(xx * bp_mask) / jnp.maximum(bp_count, 1.0)
    bp_exists = jnp.minimum(bp_count, 1.0)

    rel_bp_y = (bp_y - agent_y) / jnp.maximum(H_f - 1.0, 1.0)
    rel_bp_x = (bp_x - agent_x) / jnp.maximum(W_f - 1.0, 1.0)
    dist_to_bp = (jnp.abs(bp_y - agent_y) + jnp.abs(bp_x - agent_x)) / max_dist
    adj_to_bp = (jnp.abs(bp_y - agent_y) + jnp.abs(bp_x - agent_x) <= 1.0).astype(jnp.float32)

    # Yellow hex
    yh_mask = (tile_ids == HEX) & (tile_colors == YELLOW)
    yh_count = jnp.sum(yh_mask).astype(jnp.float32)
    yh_y = jnp.sum(yy * yh_mask) / jnp.maximum(yh_count, 1.0)
    yh_x = jnp.sum(xx * yh_mask) / jnp.maximum(yh_count, 1.0)
    yh_exists = jnp.minimum(yh_count, 1.0)

    rel_yh_y = (yh_y - agent_y) / jnp.maximum(H_f - 1.0, 1.0)
    rel_yh_x = (yh_x - agent_x) / jnp.maximum(W_f - 1.0, 1.0)
    dist_to_yh = (jnp.abs(yh_y - agent_y) + jnp.abs(yh_x - agent_x)) / max_dist
    adj_to_yh = (jnp.abs(yh_y - agent_y) + jnp.abs(yh_x - agent_x) <= 1.0).astype(jnp.float32)
    dist2_to_yh = (jnp.abs(yh_y - agent_y) + jnp.abs(yh_x - agent_x) <= 2.0).astype(jnp.float32)

    # Front tile
    dy = DIRECTIONS[state.agent.direction][0]
    dx = DIRECTIONS[state.agent.direction][1]
    front_y = jnp.clip(state.agent.position[0].astype(jnp.int32) + dy, 0, H - 1)
    front_x = jnp.clip(state.agent.position[1].astype(jnp.int32) + dx, 0, W - 1)
    front_tid = state.grid[front_y, front_x, 0]
    front_tcol = state.grid[front_y, front_x, 1]
    front_y_f = front_y.astype(jnp.float32)
    front_x_f = front_x.astype(jnp.float32)

    front_is_bp = ((front_tid == PYRAMID) & (front_tcol == BLUE)).astype(jnp.float32)
    front_is_yh = ((front_tid == HEX) & (front_tcol == YELLOW)).astype(jnp.float32)
    front_is_floor = (front_tid == FLOOR).astype(jnp.float32)
    front_tid_norm = front_tid.astype(jnp.float32) / 12.0
    front_tcol_norm = front_tcol.astype(jnp.float32) / 11.0

    # Distance from front tile to yellow hex
    dist_front_to_yh_raw = jnp.abs(front_y_f - yh_y) + jnp.abs(front_x_f - yh_x)
    dist_front_to_yh = dist_front_to_yh_raw / max_dist
    front_adj_to_yh = (dist_front_to_yh_raw <= 1.0).astype(jnp.float32)
    front_on_yh = ((front_y_f == yh_y) & (front_x_f == yh_x)).astype(jnp.float32)

    # Can putdown adjacent to hex RIGHT NOW?
    can_putdown_near_hex = (holding_green_ball * front_is_floor * front_adj_to_yh)

    # Green ball on grid (after putdown)
    gb_mask = (tile_ids == BALL) & (tile_colors == GREEN)
    gb_count = jnp.sum(gb_mask).astype(jnp.float32)
    gb_y = jnp.sum(yy * gb_mask) / jnp.maximum(gb_count, 1.0)
    gb_x = jnp.sum(xx * gb_mask) / jnp.maximum(gb_count, 1.0)
    gb_exists = jnp.minimum(gb_count, 1.0)
    dist_gb_to_yh_raw = jnp.abs(gb_y - yh_y) + jnp.abs(gb_x - yh_x)
    dist_gb_to_yh = dist_gb_to_yh_raw / max_dist
    gb_near_yh = (dist_gb_to_yh_raw <= 1.0).astype(jnp.float32)
    task_done = gb_exists * gb_near_yh

    # Hex neighbors: floor tiles adjacent to hex (valid putdown destinations)
    yh_y_i = yh_y.astype(jnp.int32)
    yh_x_i = yh_x.astype(jnp.int32)
    n_up_y = jnp.clip(yh_y_i - 1, 0, H - 1)
    n_dn_y = jnp.clip(yh_y_i + 1, 0, H - 1)
    n_lt_x = jnp.clip(yh_x_i - 1, 0, W - 1)
    n_rt_x = jnp.clip(yh_x_i + 1, 0, W - 1)

    nb_up_floor = (state.grid[n_up_y, yh_x_i, 0] == FLOOR).astype(jnp.float32)
    nb_dn_floor = (state.grid[n_dn_y, yh_x_i, 0] == FLOOR).astype(jnp.float32)
    nb_lt_floor = (state.grid[yh_y_i, n_lt_x, 0] == FLOOR).astype(jnp.float32)
    nb_rt_floor = (state.grid[yh_y_i, n_rt_x, 0] == FLOOR).astype(jnp.float32)

    floor_nb_count = nb_up_floor + nb_dn_floor + nb_lt_floor + nb_rt_floor

    # Mean position of floor neighbors
    nb_y_sum = (nb_up_floor * n_up_y.astype(jnp.float32) +
                nb_dn_floor * n_dn_y.astype(jnp.float32) +
                nb_lt_floor * yh_y +
                nb_rt_floor * yh_y)
    nb_x_sum = (nb_up_floor * yh_x +
                nb_dn_floor * yh_x +
                nb_lt_floor * n_lt_x.astype(jnp.float32) +
                nb_rt_floor * n_rt_x.astype(jnp.float32))
    nb_mean_y = nb_y_sum / jnp.maximum(floor_nb_count, 1.0)
    nb_mean_x = nb_x_sum / jnp.maximum(floor_nb_count, 1.0)

    rel_nb_y = (nb_mean_y - agent_y) / jnp.maximum(H_f - 1.0, 1.0)
    rel_nb_x = (nb_mean_x - agent_x) / jnp.maximum(W_f - 1.0, 1.0)
    dist_to_nb = (jnp.abs(nb_mean_y - agent_y) + jnp.abs(nb_mean_x - agent_x)) / max_dist

    # Nearest floor neighbor distance
    d_up_m = (jnp.abs(agent_y - n_up_y.astype(jnp.float32)) + jnp.abs(agent_x - yh_x)) * nb_up_floor + (1.0 - nb_up_floor) * 999.0
    d_dn_m = (jnp.abs(agent_y - n_dn_y.astype(jnp.float32)) + jnp.abs(agent_x - yh_x)) * nb_dn_floor + (1.0 - nb_dn_floor) * 999.0
    d_lt_m = (jnp.abs(agent_y - yh_y) + jnp.abs(agent_x - n_lt_x.astype(jnp.float32))) * nb_lt_floor + (1.0 - nb_lt_floor) * 999.0
    d_rt_m = (jnp.abs(agent_y - yh_y) + jnp.abs(agent_x - n_rt_x.astype(jnp.float32))) * nb_rt_floor + (1.0 - nb_rt_floor) * 999.0
    nearest_nb_dist = jnp.minimum(jnp.minimum(d_up_m, d_dn_m), jnp.minimum(d_lt_m, d_rt_m)) / max_dist

    # Is agent at a floor neighbor?
    agent_at_nb = (nearest_nb_dist * max_dist < 0.5).astype(jnp.float32)

    step_norm = state.step_num.astype(jnp.float32) / 255.0

    obs = jnp.concatenate([
        # Agent state (6)
        jnp.array([norm_y, norm_x], dtype=jnp.float32),
        dir_oh,
        # Pocket (4)
        jnp.array([pocket_empty, holding_green_ball,
                   pocket_tile_norm, pocket_color_norm], dtype=jnp.float32),
        # Blue pyramid (6)
        jnp.array([bp_exists, rel_bp_y, rel_bp_x, dist_to_bp, adj_to_bp, front_is_bp], dtype=jnp.float32),
        # Yellow hex (7)
        jnp.array([yh_exists, rel_yh_y, rel_yh_x, dist_to_yh, adj_to_yh, dist2_to_yh, front_is_yh], dtype=jnp.float32),
        # Front tile (7)
        jnp.array([front_tid_norm, front_tcol_norm, front_is_floor,
                   dist_front_to_yh, front_adj_to_yh, front_on_yh,
                   can_putdown_near_hex], dtype=jnp.float32),
        # Hex floor neighbors (11)
        jnp.array([nb_up_floor, nb_dn_floor, nb_lt_floor, nb_rt_floor,
                   floor_nb_count / 4.0,
                   rel_nb_y, rel_nb_x, dist_to_nb,
                   nearest_nb_dist, agent_at_nb], dtype=jnp.float32),
        # Green ball placed (4)
        jnp.array([gb_exists, dist_gb_to_yh, gb_near_yh, task_done], dtype=jnp.float32),
        # Step (1)
        jnp.array([step_norm], dtype=jnp.float32),
    ])

    return obs.astype(jnp.float32)


def compute_reward(state, action, next_state):
    H, W = state.grid.shape[:2]
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)
    max_dist = jnp.maximum(H_f + W_f - 2.0, 1.0)

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    prev_ay = state.agent.position[0].astype(jnp.float32)
    prev_ax = state.agent.position[1].astype(jnp.float32)
    next_ay = next_state.agent.position[0].astype(jnp.float32)
    next_ax = next_state.agent.position[1].astype(jnp.float32)

    # Pocket states
    prev_holding_gb = (state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)
    next_holding_gb = (next_state.agent.pocket[0] == BALL) & (next_state.agent.pocket[1] == GREEN)
    prev_pocket_empty = (state.agent.pocket[0] == EMPTY)
    next_pocket_empty = (next_state.agent.pocket[0] == EMPTY)

    just_picked_up_gb = (~prev_holding_gb & next_holding_gb)
    just_put_down = (prev_holding_gb & next_pocket_empty)

    prev_tids = state.grid[:, :, 0]
    prev_tcols = state.grid[:, :, 1]
    next_tids = next_state.grid[:, :, 0]
    next_tcols = next_state.grid[:, :, 1]

    # Blue pyramid (prev state)
    bp_mask = (prev_tids == PYRAMID) & (prev_tcols == BLUE)
    bp_count = jnp.sum(bp_mask).astype(jnp.float32)
    bp_y = jnp.sum(yy * bp_mask) / jnp.maximum(bp_count, 1.0)
    bp_x = jnp.sum(xx * bp_mask) / jnp.maximum(bp_count, 1.0)
    bp_exists = jnp.minimum(bp_count, 1.0)

    # Yellow hex — find from both states, prefer next
    yh_mask_prev = (prev_tids == HEX) & (prev_tcols == YELLOW)
    yh_mask_next = (next_tids == HEX) & (next_tcols == YELLOW)
    yh_count_next = jnp.sum(yh_mask_next).astype(jnp.float32)
    yh_count_prev = jnp.sum(yh_mask_prev).astype(jnp.float32)
    yh_y_next_v = jnp.sum(yy * yh_mask_next) / jnp.maximum(yh_count_next, 1.0)
    yh_x_next_v = jnp.sum(xx * yh_mask_next) / jnp.maximum(yh_count_next, 1.0)
    yh_y_prev_v = jnp.sum(yy * yh_mask_prev) / jnp.maximum(yh_count_prev, 1.0)
    yh_x_prev_v = jnp.sum(xx * yh_mask_prev) / jnp.maximum(yh_count_prev, 1.0)
    yh_y = jax.lax.select(yh_count_next > 0, yh_y_next_v, yh_y_prev_v)
    yh_x = jax.lax.select(yh_count_next > 0, yh_x_next_v, yh_x_prev_v)

    # Green ball in next state
    gb_mask_next = (next_tids == BALL) & (next_tcols == GREEN)
    gb_count_next = jnp.sum(gb_mask_next).astype(jnp.float32)
    gb_y_next = jnp.sum(yy * gb_mask_next) / jnp.maximum(gb_count_next, 1.0)
    gb_x_next = jnp.sum(xx * gb_mask_next) / jnp.maximum(gb_count_next, 1.0)
    gb_exists_next = jnp.minimum(gb_count_next, 1.0)

    # SUCCESS CHECK
    dist_gb_to_yh = jnp.abs(gb_y_next - yh_y) + jnp.abs(gb_x_next - yh_x)
    placed_near = (dist_gb_to_yh <= 1.0)
    success = (just_put_down & placed_near).astype(jnp.float32)

    # ================================================================
    # FLOOR NEIGHBORS OF HEX
    # ================================================================
    yh_y_i = yh_y.astype(jnp.int32)
    yh_x_i = yh_x.astype(jnp.int32)
    n_up_y = jnp.clip(yh_y_i - 1, 0, H - 1)
    n_dn_y = jnp.clip(yh_y_i + 1, 0, H - 1)
    n_lt_x = jnp.clip(yh_x_i - 1, 0, W - 1)
    n_rt_x = jnp.clip(yh_x_i + 1, 0, W - 1)

    # Check floor neighbors in next_state
    up_floor = (next_state.grid[n_up_y, yh_x_i, 0] == FLOOR).astype(jnp.float32)
    dn_floor = (next_state.grid[n_dn_y, yh_x_i, 0] == FLOOR).astype(jnp.float32)
    lt_floor = (next_state.grid[yh_y_i, n_lt_x, 0] == FLOOR).astype(jnp.float32)
    rt_floor = (next_state.grid[yh_y_i, n_rt_x, 0] == FLOOR).astype(jnp.float32)

    # ================================================================
    # PHASE 1: Navigate to blue pyramid (pocket empty)
    # ================================================================
    prev_dist_bp = (jnp.abs(prev_ay - bp_y) + jnp.abs(prev_ax - bp_x)) / max_dist
    next_dist_bp = (jnp.abs(next_ay - bp_y) + jnp.abs(next_ax - bp_x)) / max_dist
    progress_bp = prev_dist_bp - next_dist_bp

    phase1_active = (prev_pocket_empty & (bp_exists > 0.5)).astype(jnp.float32)
    phase1_reward = progress_bp * phase1_active * 2.0

    # ================================================================
    # MILESTONE: Pick up blue pyramid → becomes green ball
    # ================================================================
    pickup_bonus = just_picked_up_gb.astype(jnp.float32) * 5.0

    # ================================================================
    # PHASE 2: Navigate toward nearest floor neighbor of hex
    # ================================================================
    phase2_active = prev_holding_gb.astype(jnp.float32)

    # Distances from prev agent to each floor neighbor
    prev_d_up = (jnp.abs(prev_ay - n_up_y.astype(jnp.float32)) + jnp.abs(prev_ax - yh_x)) * up_floor + (1.0 - up_floor) * 999.0
    prev_d_dn = (jnp.abs(prev_ay - n_dn_y.astype(jnp.float32)) + jnp.abs(prev_ax - yh_x)) * dn_floor + (1.0 - dn_floor) * 999.0
    prev_d_lt = (jnp.abs(prev_ay - yh_y) + jnp.abs(prev_ax - n_lt_x.astype(jnp.float32))) * lt_floor + (1.0 - lt_floor) * 999.0
    prev_d_rt = (jnp.abs(prev_ay - yh_y) + jnp.abs(prev_ax - n_rt_x.astype(jnp.float32))) * rt_floor + (1.0 - rt_floor) * 999.0

    next_d_up = (jnp.abs(next_ay - n_up_y.astype(jnp.float32)) + jnp.abs(next_ax - yh_x)) * up_floor + (1.0 - up_floor) * 999.0
    next_d_dn = (jnp.abs(next_ay - n_dn_y.astype(jnp.float32)) + jnp.abs(next_ax - yh_x)) * dn_floor + (1.0 - dn_floor) * 999.0
    next_d_lt = (jnp.abs(next_ay - yh_y) + jnp.abs(next_ax - n_lt_x.astype(jnp.float32))) * lt_floor + (1.0 - lt_floor) * 999.0
    next_d_rt = (jnp.abs(next_ay - yh_y) + jnp.abs(next_ax - n_rt_x.astype(jnp.float32))) * rt_floor + (1.0 - rt_floor) * 999.0

    prev_best_nb_dist = jnp.minimum(jnp.minimum(prev_d_up, prev_d_dn), jnp.minimum(prev_d_lt, prev_d_rt)) / max_dist
    next_best_nb_dist = jnp.minimum(jnp.minimum(next_d_up, next_d_dn), jnp.minimum(next_d_lt, next_d_rt)) / max_dist

    progress_to_nb = prev_best_nb_dist - next_best_nb_dist
    phase2_reward = progress_to_nb * phase2_active * 4.0

    # ================================================================
    # PHASE 2b: When near hex, get front tile adjacent to hex (ready to putdown)
    # ================================================================
    next_dir = next_state.agent.direction
    next_dy = DIRECTIONS[next_dir][0]
    next_dx = DIRECTIONS[next_dir][1]
    next_front_y = jnp.clip(next_state.agent.position[0].astype(jnp.int32) + next_dy, 0, H - 1)
    next_front_x = jnp.clip(next_state.agent.position[1].astype(jnp.int32) + next_dx, 0, W - 1)
    next_front_y_f = next_front_y.astype(jnp.float32)
    next_front_x_f = next_front_x.astype(jnp.float32)
    next_front_tid = next_state.grid[next_front_y, next_front_x, 0]
    next_front_is_floor = (next_front_tid == FLOOR).astype(jnp.float32)

    next_front_dist_to_yh = jnp.abs(next_front_y_f - yh_y) + jnp.abs(next_front_x_f - yh_x)
    next_front_adj_to_yh = (next_front_dist_to_yh <= 1.0).astype(jnp.float32)

    # Ready to putdown: holding ball, front is floor, front is adjacent to hex
    ready_to_putdown = phase2_active * next_front_adj_to_yh * next_front_is_floor
    ready_bonus = ready_to_putdown * 3.0

    # ================================================================
    # PUTDOWN ACTION REWARD: Explicitly reward the putdown action
    # when in the correct position (front tile is floor adj to hex)
    # ================================================================
    prev_dir = state.agent.direction
    prev_dy_v = DIRECTIONS[prev_dir][0]
    prev_dx_v = DIRECTIONS[prev_dir][1]
    prev_front_y = jnp.clip(state.agent.position[0].astype(jnp.int32) + prev_dy_v, 0, H - 1)
    prev_front_x = jnp.clip(state.agent.position[1].astype(jnp.int32) + prev_dx_v, 0, W - 1)
    prev_front_y_f = prev_front_y.astype(jnp.float32)
    prev_front_x_f = prev_front_x.astype(jnp.float32)
    prev_front_tid = state.grid[prev_front_y, prev_front_x, 0]
    prev_front_is_floor = (prev_front_tid == FLOOR).astype(jnp.float32)
    prev_front_dist_to_yh = jnp.abs(prev_front_y_f - yh_y) + jnp.abs(prev_front_x_f - yh_x)
    prev_front_adj_to_yh = (prev_front_dist_to_yh <= 1.0).astype(jnp.float32)
    prev_ready = phase2_active * prev_front_adj_to_yh * prev_front_is_floor

    is_putdown_action = (action == ACTION_PUTDOWN).astype(jnp.float32)
    putdown_action_bonus = is_putdown_action * prev_ready * 8.0

    # ================================================================
    # SUCCESS
    # ================================================================
    success_reward = success * 50.0

    # Penalty for putting down far from hex
    placed_far = (just_put_down & ~placed_near).astype(jnp.float32)
    far_penalty = placed_far * (-5.0)

    # ================================================================
    # PERSISTENT SUCCESS: reward only when task is done
    # Keep this moderate to avoid exploitation
    # ================================================================
    gb_near_yh_next = gb_exists_next * (dist_gb_to_yh <= 1.0).astype(jnp.float32)
    persistent_reward = gb_near_yh_next * 2.0

    total_reward = (phase1_reward + pickup_bonus +
                    phase2_reward + ready_bonus + putdown_action_bonus +
                    success_reward + far_penalty + persistent_reward)

    return total_reward.astype(jnp.float32)
