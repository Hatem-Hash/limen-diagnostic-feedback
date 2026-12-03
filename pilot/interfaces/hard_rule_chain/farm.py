"""
Best MDP Interface — evolved by LIMEN

Task:         Pick up blue pyramid (transforms to green ball in hand), then place green ball next to yellow hex. 4-room 13x13 grid with distractors, max_steps=400.
Success rate: 76%
Obs dim:      147
Generation:   2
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
EMPTY = 0

GREEN = 2
BLUE = 3
YELLOW = 5

DIRECTIONS = jnp.array([[-1, 0], [0, 1], [1, 0], [0, -1]], dtype=jnp.int32)


def get_observation(state):
    grid = state.grid
    H, W = grid.shape[:2]
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    agent_y = state.agent.position[0].astype(jnp.float32)
    agent_x = state.agent.position[1].astype(jnp.float32)
    norm_y = agent_y / (H_f - 1)
    norm_x = agent_x / (W_f - 1)
    dir_oh = jax.nn.one_hot(state.agent.direction, 4)

    # Pocket info
    holding_green_ball = ((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    pocket_empty = (state.agent.pocket[0] == EMPTY).astype(jnp.float32)
    pocket_tile_norm = state.agent.pocket[0].astype(jnp.float32) / 12.0
    pocket_color_norm = state.agent.pocket[1].astype(jnp.float32) / 11.0

    # Blue pyramid location
    blue_pyr_mask = (grid[:, :, 0] == PYRAMID) & (grid[:, :, 1] == BLUE)
    blue_pyr_count = jnp.sum(blue_pyr_mask).astype(jnp.float32)
    blue_pyr_y = jnp.sum(yy * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)
    blue_pyr_x = jnp.sum(xx * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)
    blue_pyr_norm_y = blue_pyr_y / (H_f - 1)
    blue_pyr_norm_x = blue_pyr_x / (W_f - 1)
    blue_pyr_exists = jnp.minimum(blue_pyr_count, 1.0)
    rel_pyr_y = (blue_pyr_y - agent_y) / (H_f - 1)
    rel_pyr_x = (blue_pyr_x - agent_x) / (W_f - 1)
    dist_to_pyr = (jnp.abs(blue_pyr_y - agent_y) + jnp.abs(blue_pyr_x - agent_x)) / (H_f + W_f - 2)

    # Yellow hex location
    yellow_hex_mask = (grid[:, :, 0] == HEX) & (grid[:, :, 1] == YELLOW)
    yellow_hex_count = jnp.sum(yellow_hex_mask).astype(jnp.float32)
    yellow_hex_y = jnp.sum(yy * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)
    yellow_hex_x = jnp.sum(xx * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)
    yellow_hex_norm_y = yellow_hex_y / (H_f - 1)
    yellow_hex_norm_x = yellow_hex_x / (W_f - 1)
    yellow_hex_exists = jnp.minimum(yellow_hex_count, 1.0)
    rel_hex_y = (yellow_hex_y - agent_y) / (H_f - 1)
    rel_hex_x = (yellow_hex_x - agent_x) / (W_f - 1)
    dist_to_hex = (jnp.abs(yellow_hex_y - agent_y) + jnp.abs(yellow_hex_x - agent_x)) / (H_f + W_f - 2)

    hex_y_int = yellow_hex_y.astype(jnp.int32)
    hex_x_int = yellow_hex_x.astype(jnp.int32)

    # Front tile info
    dy = DIRECTIONS[state.agent.direction][0]
    dx = DIRECTIONS[state.agent.direction][1]
    front_y = jnp.clip(state.agent.position[0].astype(jnp.int32) + dy, 0, H - 1)
    front_x = jnp.clip(state.agent.position[1].astype(jnp.int32) + dx, 0, W - 1)
    front_tile_id = grid[front_y, front_x, 0].astype(jnp.float32) / 12.0
    front_tile_color = grid[front_y, front_x, 1].astype(jnp.float32) / 11.0
    front_is_blue_pyr = ((grid[front_y, front_x, 0] == PYRAMID) & (grid[front_y, front_x, 1] == BLUE)).astype(jnp.float32)
    front_is_floor = (grid[front_y, front_x, 0] == FLOOR).astype(jnp.float32)
    front_is_yellow_hex = ((grid[front_y, front_x, 0] == HEX) & (grid[front_y, front_x, 1] == YELLOW)).astype(jnp.float32)
    front_adj_to_hex = (jnp.abs(jnp.float32(front_y) - yellow_hex_y) + jnp.abs(jnp.float32(front_x) - yellow_hex_x) <= 1.0).astype(jnp.float32)
    can_putdown_here = (front_is_floor * front_adj_to_hex)
    ready_to_putdown_now = (holding_green_ball * can_putdown_here)

    # 4 neighbors of agent
    n_features = []
    for d in range(4):
        ny = jnp.clip(state.agent.position[0].astype(jnp.int32) + DIRECTIONS[d][0], 0, H - 1)
        nx = jnp.clip(state.agent.position[1].astype(jnp.int32) + DIRECTIONS[d][1], 0, W - 1)
        n_tile = grid[ny, nx, 0].astype(jnp.float32) / 12.0
        n_color = grid[ny, nx, 1].astype(jnp.float32) / 11.0
        n_is_pyr = ((grid[ny, nx, 0] == PYRAMID) & (grid[ny, nx, 1] == BLUE)).astype(jnp.float32)
        n_is_hex = ((grid[ny, nx, 0] == HEX) & (grid[ny, nx, 1] == YELLOW)).astype(jnp.float32)
        n_is_floor = (grid[ny, nx, 0] == FLOOR).astype(jnp.float32)
        n_adj_hex = (jnp.abs(jnp.float32(ny) - yellow_hex_y) + jnp.abs(jnp.float32(nx) - yellow_hex_x) <= 1.0).astype(jnp.float32)
        n_features.extend([n_tile, n_color, n_is_pyr, n_is_hex, n_is_floor, n_adj_hex])

    # Hex neighbors info
    hex_n_features = []
    for d in range(4):
        hny = jnp.clip(hex_y_int + DIRECTIONS[d][0], 0, H - 1)
        hnx = jnp.clip(hex_x_int + DIRECTIONS[d][1], 0, W - 1)
        hn_is_floor = (grid[hny, hnx, 0] == FLOOR).astype(jnp.float32)
        hn_rel_y = (jnp.float32(hny) - agent_y) / (H_f - 1)
        hn_rel_x = (jnp.float32(hnx) - agent_x) / (W_f - 1)
        hn_dist = (jnp.abs(jnp.float32(hny) - agent_y) + jnp.abs(jnp.float32(hnx) - agent_x)) / (H_f + W_f - 2)
        at_this_neighbor = ((jnp.abs(agent_y - jnp.float32(hny)) + jnp.abs(agent_x - jnp.float32(hnx))) < 0.5).astype(jnp.float32)
        hex_n_features.extend([hn_is_floor, hn_rel_y, hn_rel_x, hn_dist, at_this_neighbor])

    # Best placement: closest floor tile adjacent to hex
    best_place_y = jnp.float32(0)
    best_place_x = jnp.float32(0)
    best_dist = jnp.float32(1000.0)
    for d in range(4):
        hny = jnp.clip(hex_y_int + DIRECTIONS[d][0], 0, H - 1)
        hnx = jnp.clip(hex_x_int + DIRECTIONS[d][1], 0, W - 1)
        is_floor = (grid[hny, hnx, 0] == FLOOR)
        dist_d = jnp.abs(agent_y - jnp.float32(hny)) + jnp.abs(agent_x - jnp.float32(hnx))
        use_this = is_floor & (dist_d < best_dist)
        best_place_y = jax.lax.select(use_this, jnp.float32(hny), best_place_y)
        best_place_x = jax.lax.select(use_this, jnp.float32(hnx), best_place_x)
        best_dist = jax.lax.select(use_this, dist_d, best_dist)

    best_place_rel_y = (best_place_y - agent_y) / (H_f - 1)
    best_place_rel_x = (best_place_x - agent_x) / (W_f - 1)
    dist_to_best_place = (jnp.abs(agent_y - best_place_y) + jnp.abs(agent_x - best_place_x)) / (H_f + W_f - 2)
    at_best_place = (dist_to_best_place < 0.5 / (H_f + W_f - 2)).astype(jnp.float32)

    # Agent adjacency to hex
    agent_adj_to_hex = (jnp.abs(agent_y - yellow_hex_y) + jnp.abs(agent_x - yellow_hex_x) <= 1.0).astype(jnp.float32)

    # Green ball on ground
    green_ball_mask = (grid[:, :, 0] == BALL) & (grid[:, :, 1] == GREEN)
    green_ball_count = jnp.sum(green_ball_mask).astype(jnp.float32)
    green_ball_y = jnp.sum(yy * green_ball_mask).astype(jnp.float32) / jnp.maximum(green_ball_count, 1.0)
    green_ball_x = jnp.sum(xx * green_ball_mask).astype(jnp.float32) / jnp.maximum(green_ball_count, 1.0)
    green_ball_exists = jnp.minimum(green_ball_count, 1.0)
    dist_ball_to_hex = (jnp.abs(green_ball_y - yellow_hex_y) + jnp.abs(green_ball_x - yellow_hex_x)) / (H_f + W_f - 2)
    ball_adj_to_hex = ((jnp.abs(green_ball_y - yellow_hex_y) + jnp.abs(green_ball_x - yellow_hex_x)) <= 1.0).astype(jnp.float32) * green_ball_exists

    # Phase encoding
    phase0 = ((~(state.agent.pocket[0] == BALL)) & (blue_pyr_count > 0)).astype(jnp.float32)
    phase1 = holding_green_ball
    phase2 = ball_adj_to_hex

    # Step progress
    step_norm = state.step_num.astype(jnp.float32) / 400.0

    # Phase-dependent target
    target_y = jax.lax.select(holding_green_ball > 0.5, yellow_hex_y, blue_pyr_y)
    target_x = jax.lax.select(holding_green_ball > 0.5, yellow_hex_x, blue_pyr_x)
    rel_target_y = (target_y - agent_y) / (H_f - 1)
    rel_target_x = (target_x - agent_x) / (W_f - 1)
    dist_to_target = (jnp.abs(target_y - agent_y) + jnp.abs(target_x - agent_x)) / (H_f + W_f - 2)

    # Local 5x5 grid view
    local_view = []
    ay_int = state.agent.position[0].astype(jnp.int32)
    ax_int = state.agent.position[1].astype(jnp.int32)
    for dy_off in range(-2, 3):
        for dx_off in range(-2, 3):
            cy = jnp.clip(ay_int + dy_off, 0, H - 1)
            cx = jnp.clip(ax_int + dx_off, 0, W - 1)
            t = grid[cy, cx, 0].astype(jnp.float32) / 12.0
            c = grid[cy, cx, 1].astype(jnp.float32) / 11.0
            local_view.extend([t, c])

    # For each of 4 directions: is that tile a valid putdown spot?
    putdown_valid = []
    for d in range(4):
        ny = jnp.clip(state.agent.position[0].astype(jnp.int32) + DIRECTIONS[d][0], 0, H - 1)
        nx = jnp.clip(state.agent.position[1].astype(jnp.int32) + DIRECTIONS[d][1], 0, W - 1)
        is_floor = (grid[ny, nx, 0] == FLOOR).astype(jnp.float32)
        adj_hex = (jnp.abs(jnp.float32(ny) - yellow_hex_y) + jnp.abs(jnp.float32(nx) - yellow_hex_x) <= 1.0).astype(jnp.float32)
        is_facing = (state.agent.direction == d).astype(jnp.float32)
        putdown_valid.extend([is_floor * adj_hex, is_facing * is_floor * adj_hex])

    obs = jnp.concatenate([
        jnp.array([norm_y, norm_x], dtype=jnp.float32),                          # 2
        dir_oh.astype(jnp.float32),                                                # 4
        jnp.array([pocket_tile_norm, pocket_color_norm], dtype=jnp.float32),       # 2
        jnp.array([holding_green_ball, pocket_empty], dtype=jnp.float32),          # 2
        jnp.array([blue_pyr_norm_y, blue_pyr_norm_x, blue_pyr_exists], dtype=jnp.float32),  # 3
        jnp.array([rel_pyr_y, rel_pyr_x, dist_to_pyr], dtype=jnp.float32),        # 3
        jnp.array([yellow_hex_norm_y, yellow_hex_norm_x, yellow_hex_exists], dtype=jnp.float32), # 3
        jnp.array([rel_hex_y, rel_hex_x, dist_to_hex], dtype=jnp.float32),        # 3
        jnp.array([agent_adj_to_hex], dtype=jnp.float32),                          # 1
        jnp.array([front_tile_id, front_tile_color], dtype=jnp.float32),           # 2
        jnp.array([front_is_blue_pyr, front_is_floor, front_is_yellow_hex], dtype=jnp.float32), # 3
        jnp.array([front_adj_to_hex, can_putdown_here, ready_to_putdown_now], dtype=jnp.float32), # 3
        jnp.array(n_features, dtype=jnp.float32),                                  # 24
        jnp.array(hex_n_features, dtype=jnp.float32),                              # 20
        jnp.array([best_place_rel_y, best_place_rel_x, dist_to_best_place, at_best_place], dtype=jnp.float32), # 4
        jnp.array([green_ball_exists, dist_ball_to_hex, ball_adj_to_hex], dtype=jnp.float32), # 3
        jnp.array([phase0, phase1, phase2], dtype=jnp.float32),                    # 3
        jnp.array([rel_target_y, rel_target_x, dist_to_target], dtype=jnp.float32), # 3
        jnp.array([step_norm], dtype=jnp.float32),                                 # 1
        jnp.array(local_view, dtype=jnp.float32),                                  # 50
        jnp.array(putdown_valid, dtype=jnp.float32),                               # 8
    ])
    return obs.astype(jnp.float32)



GOAL = (BALL, GREEN)
TARGET = (HEX, YELLOW)

def _events(state, next_state):
    H, W = state.grid.shape[:2]
    yy, xx = jnp.meshgrid(jnp.arange(H), jnp.arange(W), indexing='ij')
    gs = (state.grid[:, :, 0] == TARGET[0]) & (state.grid[:, :, 1] == TARGET[1])
    gs_y = jnp.sum(yy * gs) / jnp.maximum(jnp.sum(gs), 1)
    gs_x = jnp.sum(xx * gs) / jnp.maximum(jnp.sum(gs), 1)

    def placed(s):
        m = (s.grid[:, :, 0] == GOAL[0]) & (s.grid[:, :, 1] == GOAL[1])
        n = jnp.sum(m)
        y = jnp.sum(yy * m) / jnp.maximum(n, 1)
        x = jnp.sum(xx * m) / jnp.maximum(n, 1)
        return (n > 0) & (jnp.abs(y - gs_y) + jnp.abs(x - gs_x) <= 1.0)

    def holding_goal(s):
        return (s.agent.pocket[0] == GOAL[0]) & (s.agent.pocket[1] == GOAL[1])

    def holding_any(s):
        return s.agent.pocket[0] != 0

    return dict(
        success=(~placed(state)) & placed(next_state),
        pick_goal=(~holding_goal(state)) & holding_goal(next_state),
        pick_any=(~holding_any(state)) & holding_any(next_state),
        drop_any=holding_any(state) & (~holding_any(next_state)),
    )


def compute_reward(state, action, next_state):
    e = _events(state, next_state)
    return jnp.where(e['pick_goal'], 1.0, 0.0) + jnp.where(e['success'], 1.0, 0.0)
