"""
Best MDP Interface — evolved by LIMEN

Task:         Pick up the blue pyramid (transforms to green ball), place near yellow hex.
Success rate: 21%
Obs dim:      162
Generation:   5
Iteration:    30
Mode:         full
"""

import jax
import jax.numpy as jnp

DIRECTIONS = jnp.array([(-1, 0), (0, 1), (1, 0), (0, -1)], dtype=jnp.int32)

# Tile IDs
FLOOR = 1
BALL = 3
PYRAMID = 5
HEX = 11

# Color IDs
BLUE = 3
GREEN = 2
YELLOW = 5


def get_observation(state):
    grid = state.grid
    H, W = grid.shape[:2]
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)
    max_dist = H_f + W_f

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    agent_y = state.agent.position[0].astype(jnp.float32)
    agent_x = state.agent.position[1].astype(jnp.float32)
    agent_y_norm = agent_y / (H_f - 1)
    agent_x_norm = agent_x / (W_f - 1)
    agent_y_int = state.agent.position[0].astype(jnp.int32)
    agent_x_int = state.agent.position[1].astype(jnp.int32)

    # Direction one-hot
    dir_oh = jax.nn.one_hot(state.agent.direction, 4)

    # Pocket state
    pocket_tile_id = state.agent.pocket[0]
    pocket_color_id = state.agent.pocket[1]
    holding_green_ball = ((pocket_tile_id == BALL) & (pocket_color_id == GREEN)).astype(jnp.float32)
    pocket_empty = (pocket_tile_id == 0).astype(jnp.float32)
    pocket_tile_oh = jax.nn.one_hot(pocket_tile_id.astype(jnp.int32), 13)
    pocket_color_oh = jax.nn.one_hot(pocket_color_id.astype(jnp.int32), 12)

    # Blue pyramid location
    blue_pyr_mask = (grid[:, :, 0] == PYRAMID) & (grid[:, :, 1] == BLUE)
    blue_pyr_count = jnp.sum(blue_pyr_mask).astype(jnp.float32)
    blue_pyr_y = jnp.sum(yy * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)
    blue_pyr_x = jnp.sum(xx * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)
    blue_pyr_exists = jnp.clip(blue_pyr_count, 0.0, 1.0)

    # Yellow hex location
    yellow_hex_mask = (grid[:, :, 0] == HEX) & (grid[:, :, 1] == YELLOW)
    yellow_hex_count = jnp.sum(yellow_hex_mask).astype(jnp.float32)
    yellow_hex_y = jnp.sum(yy * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)
    yellow_hex_x = jnp.sum(xx * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)
    yellow_hex_exists = jnp.clip(yellow_hex_count, 0.0, 1.0)
    hex_y_int = yellow_hex_y.astype(jnp.int32)
    hex_x_int = yellow_hex_x.astype(jnp.int32)

    # Green ball on ground
    green_ball_mask = (grid[:, :, 0] == BALL) & (grid[:, :, 1] == GREEN)
    green_ball_count = jnp.sum(green_ball_mask).astype(jnp.float32)
    green_ball_y = jnp.sum(yy * green_ball_mask).astype(jnp.float32) / jnp.maximum(green_ball_count, 1.0)
    green_ball_x = jnp.sum(xx * green_ball_mask).astype(jnp.float32) / jnp.maximum(green_ball_count, 1.0)
    green_ball_exists = jnp.clip(green_ball_count, 0.0, 1.0)

    # Normalized positions
    pyr_y_norm = blue_pyr_y / (H_f - 1)
    pyr_x_norm = blue_pyr_x / (W_f - 1)
    hex_y_norm = yellow_hex_y / (H_f - 1)
    hex_x_norm = yellow_hex_x / (W_f - 1)
    ball_y_norm = green_ball_y / (H_f - 1)
    ball_x_norm = green_ball_x / (W_f - 1)

    # Relative vectors (target - agent)
    rel_pyr_y = (blue_pyr_y - agent_y) / H_f
    rel_pyr_x = (blue_pyr_x - agent_x) / W_f
    rel_hex_y = (yellow_hex_y - agent_y) / H_f
    rel_hex_x = (yellow_hex_x - agent_x) / W_f

    # Distances
    dist_to_pyr = (jnp.abs(agent_y - blue_pyr_y) + jnp.abs(agent_x - blue_pyr_x)) / max_dist
    dist_to_hex = (jnp.abs(agent_y - yellow_hex_y) + jnp.abs(agent_x - yellow_hex_x)) / max_dist
    dist_ball_to_hex = (jnp.abs(green_ball_y - yellow_hex_y) + jnp.abs(green_ball_x - yellow_hex_x)) / max_dist

    # Front tile
    dy = DIRECTIONS[state.agent.direction][0]
    dx = DIRECTIONS[state.agent.direction][1]
    front_y = jnp.clip(agent_y_int + dy, 0, H - 1)
    front_x = jnp.clip(agent_x_int + dx, 0, W - 1)
    front_tile_id = grid[front_y, front_x, 0]
    front_tile_color = grid[front_y, front_x, 1]

    front_is_blue_pyr = ((front_tile_id == PYRAMID) & (front_tile_color == BLUE)).astype(jnp.float32)
    front_is_yellow_hex = ((front_tile_id == HEX) & (front_tile_color == YELLOW)).astype(jnp.float32)
    front_is_floor = (front_tile_id == FLOOR).astype(jnp.float32)
    front_tile_oh = jax.nn.one_hot(front_tile_id.astype(jnp.int32), 13)
    front_color_oh = jax.nn.one_hot(front_tile_color.astype(jnp.int32), 12)

    # Front tile distance to hex
    front_y_f = front_y.astype(jnp.float32)
    front_x_f = front_x.astype(jnp.float32)
    front_dist_to_hex_raw = jnp.abs(front_y_f - yellow_hex_y) + jnp.abs(front_x_f - yellow_hex_x)
    front_adj_to_hex = (front_dist_to_hex_raw <= 1.0).astype(jnp.float32)
    front_dist_to_hex_norm = front_dist_to_hex_raw / max_dist

    # KEY signals
    can_pickup_pyr = front_is_blue_pyr * pocket_empty
    # Perfect putdown: holding ball, front tile is floor adjacent to hex
    can_putdown_adj_hex = holding_green_ball * front_adj_to_hex * front_is_floor

    # Phase indicators
    phase_go_to_pyr = pocket_empty * blue_pyr_exists
    phase_carry_to_hex = holding_green_ball
    phase_done = green_ball_exists * (1.0 - holding_green_ball)

    # Direction alignment
    dir_vec_y = DIRECTIONS[state.agent.direction][0].astype(jnp.float32)
    dir_vec_x = DIRECTIONS[state.agent.direction][1].astype(jnp.float32)
    align_pyr = dir_vec_y * rel_pyr_y + dir_vec_x * rel_pyr_x
    align_hex = dir_vec_y * rel_hex_y + dir_vec_x * rel_hex_x

    step_norm = state.step_num.astype(jnp.float32) / 255.0

    # Hex neighbor floor analysis
    hex_n_y = jnp.clip(hex_y_int - 1, 0, H - 1)
    hex_s_y = jnp.clip(hex_y_int + 1, 0, H - 1)
    hex_w_x = jnp.clip(hex_x_int - 1, 0, W - 1)
    hex_e_x = jnp.clip(hex_x_int + 1, 0, W - 1)

    hex_north_floor = (grid[hex_n_y, hex_x_int, 0] == FLOOR).astype(jnp.float32)
    hex_south_floor = (grid[hex_s_y, hex_x_int, 0] == FLOOR).astype(jnp.float32)
    hex_west_floor = (grid[hex_y_int, hex_w_x, 0] == FLOOR).astype(jnp.float32)
    hex_east_floor = (grid[hex_y_int, hex_e_x, 0] == FLOOR).astype(jnp.float32)

    # Approach positions (2 tiles from hex in each direction)
    app_n_y = jnp.clip(hex_y_int - 2, 0, H - 1)
    app_s_y = jnp.clip(hex_y_int + 2, 0, H - 1)
    app_w_x = jnp.clip(hex_x_int - 2, 0, W - 1)
    app_e_x = jnp.clip(hex_x_int + 2, 0, W - 1)

    app_n_floor = (grid[app_n_y, hex_x_int, 0] == FLOOR).astype(jnp.float32)
    app_s_floor = (grid[app_s_y, hex_x_int, 0] == FLOOR).astype(jnp.float32)
    app_w_floor = (grid[hex_y_int, app_w_x, 0] == FLOOR).astype(jnp.float32)
    app_e_floor = (grid[hex_y_int, app_e_x, 0] == FLOOR).astype(jnp.float32)

    valid_n = hex_north_floor * app_n_floor
    valid_s = hex_south_floor * app_s_floor
    valid_w = hex_west_floor * app_w_floor
    valid_e = hex_east_floor * app_e_floor

    big = 1.0
    dist_to_app_n = (jnp.abs(agent_y - jnp.float32(app_n_y)) + jnp.abs(agent_x - jnp.float32(hex_x_int))) / max_dist
    dist_to_app_s = (jnp.abs(agent_y - jnp.float32(app_s_y)) + jnp.abs(agent_x - jnp.float32(hex_x_int))) / max_dist
    dist_to_app_w = (jnp.abs(agent_y - jnp.float32(hex_y_int)) + jnp.abs(agent_x - jnp.float32(app_w_x))) / max_dist
    dist_to_app_e = (jnp.abs(agent_y - jnp.float32(hex_y_int)) + jnp.abs(agent_x - jnp.float32(app_e_x))) / max_dist

    best_approach_dist = jnp.minimum(
        jnp.minimum(
            jax.lax.select(valid_n > 0.5, dist_to_app_n, big),
            jax.lax.select(valid_s > 0.5, dist_to_app_s, big)
        ),
        jnp.minimum(
            jax.lax.select(valid_w > 0.5, dist_to_app_w, big),
            jax.lax.select(valid_e > 0.5, dist_to_app_e, big)
        )
    )

    # Is agent at approach position facing hex?
    agent_dir = state.agent.direction.astype(jnp.int32)
    at_app_n = ((agent_y_int == app_n_y) & (agent_x_int == hex_x_int) & (agent_dir == 2)).astype(jnp.float32) * valid_n
    at_app_s = ((agent_y_int == app_s_y) & (agent_x_int == hex_x_int) & (agent_dir == 0)).astype(jnp.float32) * valid_s
    at_app_w = ((agent_y_int == hex_y_int) & (agent_x_int == app_w_x) & (agent_dir == 1)).astype(jnp.float32) * valid_w
    at_app_e = ((agent_y_int == hex_y_int) & (agent_x_int == app_e_x) & (agent_dir == 3)).astype(jnp.float32) * valid_e
    at_perfect_approach = jnp.clip(at_app_n + at_app_s + at_app_w + at_app_e, 0.0, 1.0)

    # Is agent at approach position (any direction)?
    at_app_n_pos = ((agent_y_int == app_n_y) & (agent_x_int == hex_x_int)).astype(jnp.float32) * valid_n
    at_app_s_pos = ((agent_y_int == app_s_y) & (agent_x_int == hex_x_int)).astype(jnp.float32) * valid_s
    at_app_w_pos = ((agent_y_int == hex_y_int) & (agent_x_int == app_w_x)).astype(jnp.float32) * valid_w
    at_app_e_pos = ((agent_y_int == hex_y_int) & (agent_x_int == app_e_x)).astype(jnp.float32) * valid_e
    at_approach_pos = jnp.clip(at_app_n_pos + at_app_s_pos + at_app_w_pos + at_app_e_pos, 0.0, 1.0)

    # Relative vectors to approach positions
    rel_app_n_y = (jnp.float32(app_n_y) - agent_y) / H_f
    rel_app_n_x = (jnp.float32(hex_x_int) - agent_x) / W_f
    rel_app_s_y = (jnp.float32(app_s_y) - agent_y) / H_f
    rel_app_s_x = (jnp.float32(hex_x_int) - agent_x) / W_f
    rel_app_w_y = (jnp.float32(hex_y_int) - agent_y) / H_f
    rel_app_w_x = (jnp.float32(app_w_x) - agent_x) / W_f
    rel_app_e_y = (jnp.float32(hex_y_int) - agent_y) / H_f
    rel_app_e_x = (jnp.float32(app_e_x) - agent_x) / W_f

    # 5x5 local view
    VIEW = 2
    local_tiles = []
    local_colors = []
    for dy_l in range(-VIEW, VIEW + 1):
        for dx_l in range(-VIEW, VIEW + 1):
            ly = jnp.clip(agent_y_int + dy_l, 0, H - 1)
            lx = jnp.clip(agent_x_int + dx_l, 0, W - 1)
            local_tiles.append(grid[ly, lx, 0].astype(jnp.float32) / 12.0)
            local_colors.append(grid[ly, lx, 1].astype(jnp.float32) / 11.0)
    local_obs = jnp.array(local_tiles + local_colors, dtype=jnp.float32)  # 50 elements

    scalar_features = jnp.array([
        agent_y_norm, agent_x_norm,                                        # 2
        pyr_y_norm, pyr_x_norm, blue_pyr_exists,                           # 3
        rel_pyr_y, rel_pyr_x, dist_to_pyr,                                # 3
        hex_y_norm, hex_x_norm, yellow_hex_exists,                         # 3
        rel_hex_y, rel_hex_x, dist_to_hex,                                # 3
        ball_y_norm, ball_x_norm, green_ball_exists,                       # 3
        dist_ball_to_hex,                                                  # 1
        holding_green_ball, pocket_empty,                                  # 2
        front_is_blue_pyr, front_is_yellow_hex, front_is_floor,            # 3
        front_dist_to_hex_norm, front_adj_to_hex,                          # 2
        can_pickup_pyr, can_putdown_adj_hex,                               # 2
        phase_go_to_pyr, phase_carry_to_hex, phase_done,                   # 3
        align_pyr, align_hex,                                              # 2
        hex_north_floor, hex_south_floor, hex_west_floor, hex_east_floor,  # 4
        valid_n, valid_s, valid_w, valid_e,                                # 4
        dist_to_app_n, dist_to_app_s, dist_to_app_w, dist_to_app_e,       # 4
        best_approach_dist,                                                # 1
        at_approach_pos, at_perfect_approach,                              # 2
        rel_app_n_y, rel_app_n_x,                                          # 2
        rel_app_s_y, rel_app_s_x,                                          # 2
        rel_app_w_y, rel_app_w_x,                                          # 2
        rel_app_e_y, rel_app_e_x,                                          # 2
        step_norm,                                                          # 1
    ], dtype=jnp.float32)  # 60 elements

    obs = jnp.concatenate([
        jnp.array([agent_y_norm, agent_x_norm], dtype=jnp.float32),  # 2
        dir_oh.astype(jnp.float32),                                    # 4
        pocket_tile_oh.astype(jnp.float32),                            # 13
        pocket_color_oh.astype(jnp.float32),                           # 12
        front_tile_oh.astype(jnp.float32),                             # 13
        front_color_oh.astype(jnp.float32),                            # 12
        scalar_features,                                               # 60
        local_obs,                                                     # 50
    ])  # total: 2+4+13+12+13+12+60+50 = 166

    return obs


def compute_reward(state, action, next_state):
    grid = state.grid
    next_grid = next_state.grid
    H, W = grid.shape[:2]
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)
    max_dist = H_f + W_f

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    # Yellow hex location
    yellow_hex_mask = (grid[:, :, 0] == HEX) & (grid[:, :, 1] == YELLOW)
    yellow_hex_count = jnp.sum(yellow_hex_mask).astype(jnp.float32)
    yellow_hex_y = jnp.sum(yy * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)
    yellow_hex_x = jnp.sum(xx * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)
    hex_y_int = yellow_hex_y.astype(jnp.int32)
    hex_x_int = yellow_hex_x.astype(jnp.int32)

    # Blue pyramid location
    blue_pyr_mask = (grid[:, :, 0] == PYRAMID) & (grid[:, :, 1] == BLUE)
    blue_pyr_count = jnp.sum(blue_pyr_mask).astype(jnp.float32)
    blue_pyr_y = jnp.sum(yy * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)
    blue_pyr_x = jnp.sum(xx * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)
    pyr_exists = (blue_pyr_count > 0.5).astype(jnp.float32)

    # Agent positions
    agent_y = state.agent.position[0].astype(jnp.float32)
    agent_x = state.agent.position[1].astype(jnp.float32)
    next_agent_y = next_state.agent.position[0].astype(jnp.float32)
    next_agent_x = next_state.agent.position[1].astype(jnp.float32)

    # Pocket states
    was_holding_green_ball = ((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    now_holding_green_ball = ((next_state.agent.pocket[0] == BALL) & (next_state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    was_pocket_empty = (state.agent.pocket[0] == 0).astype(jnp.float32)
    now_pocket_empty = (next_state.agent.pocket[0] == 0).astype(jnp.float32)

    # Green ball on ground in next state
    next_green_ball_mask = (next_grid[:, :, 0] == BALL) & (next_grid[:, :, 1] == GREEN)
    next_green_ball_count = jnp.sum(next_green_ball_mask).astype(jnp.float32)
    next_green_ball_y = jnp.sum(yy * next_green_ball_mask).astype(jnp.float32) / jnp.maximum(next_green_ball_count, 1.0)
    next_green_ball_x = jnp.sum(xx * next_green_ball_mask).astype(jnp.float32) / jnp.maximum(next_green_ball_count, 1.0)

    # ================================================================
    # PHASE 1: Navigate to blue pyramid and pick it up
    # ================================================================
    dist_to_pyr_cur = jnp.abs(agent_y - blue_pyr_y) + jnp.abs(agent_x - blue_pyr_x)
    dist_to_pyr_next = jnp.abs(next_agent_y - blue_pyr_y) + jnp.abs(next_agent_x - blue_pyr_x)

    pyr_approach = (dist_to_pyr_cur - dist_to_pyr_next) / max_dist
    pyr_approach_reward = pyr_approach * was_pocket_empty * pyr_exists * 2.0

    # Milestone: picked up the green ball
    just_picked_up = ((was_pocket_empty > 0.5) & (now_holding_green_ball > 0.5)).astype(jnp.float32)
    pickup_bonus = just_picked_up * 10.0

    # ================================================================
    # PHASE 2: Navigate near hex + approach position guidance
    # ================================================================
    dist_to_hex_cur = jnp.abs(agent_y - yellow_hex_y) + jnp.abs(agent_x - yellow_hex_x)
    dist_to_hex_next = jnp.abs(next_agent_y - yellow_hex_y) + jnp.abs(next_agent_x - yellow_hex_x)

    # Direct hex approach shaping (while holding ball)
    hex_approach = (dist_to_hex_cur - dist_to_hex_next) / max_dist
    hex_approach_reward = hex_approach * was_holding_green_ball * 4.0

    # Bonus for getting very close to hex (within distance 2) while holding
    was_near_hex = (dist_to_hex_cur <= 2.0).astype(jnp.float32)
    now_near_hex = (dist_to_hex_next <= 2.0).astype(jnp.float32)
    entered_near_hex = ((was_near_hex < 0.5) & (now_near_hex > 0.5)).astype(jnp.float32)
    near_hex_bonus = entered_near_hex * was_holding_green_ball * 5.0

    # ================================================================
    # PHASE 2b: Approach position logic for precise putdown
    # ================================================================
    hex_n_y = jnp.clip(hex_y_int - 1, 0, H - 1)
    hex_s_y = jnp.clip(hex_y_int + 1, 0, H - 1)
    hex_w_x = jnp.clip(hex_x_int - 1, 0, W - 1)
    hex_e_x = jnp.clip(hex_x_int + 1, 0, W - 1)

    hex_north_floor = (grid[hex_n_y, hex_x_int, 0] == FLOOR).astype(jnp.float32)
    hex_south_floor = (grid[hex_s_y, hex_x_int, 0] == FLOOR).astype(jnp.float32)
    hex_west_floor = (grid[hex_y_int, hex_w_x, 0] == FLOOR).astype(jnp.float32)
    hex_east_floor = (grid[hex_y_int, hex_e_x, 0] == FLOOR).astype(jnp.float32)

    app_n_y = jnp.clip(hex_y_int - 2, 0, H - 1)
    app_s_y = jnp.clip(hex_y_int + 2, 0, H - 1)
    app_w_x = jnp.clip(hex_x_int - 2, 0, W - 1)
    app_e_x = jnp.clip(hex_x_int + 2, 0, W - 1)

    app_n_floor = (grid[app_n_y, hex_x_int, 0] == FLOOR).astype(jnp.float32)
    app_s_floor = (grid[app_s_y, hex_x_int, 0] == FLOOR).astype(jnp.float32)
    app_w_floor = (grid[hex_y_int, app_w_x, 0] == FLOOR).astype(jnp.float32)
    app_e_floor = (grid[hex_y_int, app_e_x, 0] == FLOOR).astype(jnp.float32)

    valid_n = hex_north_floor * app_n_floor
    valid_s = hex_south_floor * app_s_floor
    valid_w = hex_west_floor * app_w_floor
    valid_e = hex_east_floor * app_e_floor

    big = max_dist * 2.0

    dist_app_n_cur = jnp.abs(agent_y - jnp.float32(app_n_y)) + jnp.abs(agent_x - jnp.float32(hex_x_int))
    dist_app_s_cur = jnp.abs(agent_y - jnp.float32(app_s_y)) + jnp.abs(agent_x - jnp.float32(hex_x_int))
    dist_app_w_cur = jnp.abs(agent_y - jnp.float32(hex_y_int)) + jnp.abs(agent_x - jnp.float32(app_w_x))
    dist_app_e_cur = jnp.abs(agent_y - jnp.float32(hex_y_int)) + jnp.abs(agent_x - jnp.float32(app_e_x))

    dist_app_n_next = jnp.abs(next_agent_y - jnp.float32(app_n_y)) + jnp.abs(next_agent_x - jnp.float32(hex_x_int))
    dist_app_s_next = jnp.abs(next_agent_y - jnp.float32(app_s_y)) + jnp.abs(next_agent_x - jnp.float32(hex_x_int))
    dist_app_w_next = jnp.abs(next_agent_y - jnp.float32(hex_y_int)) + jnp.abs(next_agent_x - jnp.float32(app_w_x))
    dist_app_e_next = jnp.abs(next_agent_y - jnp.float32(hex_y_int)) + jnp.abs(next_agent_x - jnp.float32(app_e_x))

    best_approach_cur = jnp.minimum(
        jnp.minimum(
            jax.lax.select(valid_n > 0.5, dist_app_n_cur, big),
            jax.lax.select(valid_s > 0.5, dist_app_s_cur, big)
        ),
        jnp.minimum(
            jax.lax.select(valid_w > 0.5, dist_app_w_cur, big),
            jax.lax.select(valid_e > 0.5, dist_app_e_cur, big)
        )
    )

    best_approach_next = jnp.minimum(
        jnp.minimum(
            jax.lax.select(valid_n > 0.5, dist_app_n_next, big),
            jax.lax.select(valid_s > 0.5, dist_app_s_next, big)
        ),
        jnp.minimum(
            jax.lax.select(valid_w > 0.5, dist_app_w_next, big),
            jax.lax.select(valid_e > 0.5, dist_app_e_next, big)
        )
    )

    approach_progress = (best_approach_cur - best_approach_next) / max_dist
    approach_reward = approach_progress * was_holding_green_ball * 3.0

    at_approach_cur = (best_approach_cur <= 0.5).astype(jnp.float32)
    at_approach_next = (best_approach_next <= 0.5).astype(jnp.float32)
    entered_approach = ((at_approach_cur < 0.5) & (at_approach_next > 0.5)).astype(jnp.float32)
    approach_pos_bonus = entered_approach * was_holding_green_ball * 5.0

    # ================================================================
    # PHASE 2c: Perfect putdown position detection
    # Agent's front tile must be a floor tile adjacent to hex
    # ================================================================
    cur_dy_vec = DIRECTIONS[state.agent.direction][0]
    cur_dx_vec = DIRECTIONS[state.agent.direction][1]
    cur_front_y = jnp.clip(state.agent.position[0].astype(jnp.int32) + cur_dy_vec, 0, H - 1)
    cur_front_x = jnp.clip(state.agent.position[1].astype(jnp.int32) + cur_dx_vec, 0, W - 1)
    cur_front_dist_to_hex = (jnp.abs(cur_front_y.astype(jnp.float32) - yellow_hex_y) +
                              jnp.abs(cur_front_x.astype(jnp.float32) - yellow_hex_x))
    cur_front_is_floor = (grid[cur_front_y, cur_front_x, 0] == FLOOR).astype(jnp.float32)
    perfect_putdown_cur = ((cur_front_dist_to_hex <= 1.0) & (cur_front_is_floor > 0.5)).astype(jnp.float32)

    next_dy_vec = DIRECTIONS[next_state.agent.direction][0]
    next_dx_vec = DIRECTIONS[next_state.agent.direction][1]
    next_front_y = jnp.clip(next_state.agent.position[0].astype(jnp.int32) + next_dy_vec, 0, H - 1)
    next_front_x = jnp.clip(next_state.agent.position[1].astype(jnp.int32) + next_dx_vec, 0, W - 1)
    next_front_dist_to_hex = (jnp.abs(next_front_y.astype(jnp.float32) - yellow_hex_y) +
                               jnp.abs(next_front_x.astype(jnp.float32) - yellow_hex_x))
    next_front_is_floor = (next_grid[next_front_y, next_front_x, 0] == FLOOR).astype(jnp.float32)
    perfect_putdown_next = ((next_front_dist_to_hex <= 1.0) & (next_front_is_floor > 0.5)).astype(jnp.float32)

    # Milestone: entered perfect putdown position
    entered_perfect = ((perfect_putdown_cur < 0.5) & (perfect_putdown_next > 0.5)).astype(jnp.float32)
    perfect_bonus = entered_perfect * was_holding_green_ball * 8.0

    # KEY: Strong continuous bonus for being in perfect putdown position while holding ball
    # This is the most important signal to keep agent in position
    in_perfect = perfect_putdown_next * now_holding_green_ball * 5.0

    # ================================================================
    # PHASE 3: Place green ball near yellow hex
    # ================================================================
    ball_just_placed = ((was_holding_green_ball > 0.5) & (now_pocket_empty > 0.5) &
                        (next_green_ball_count > 0.5)).astype(jnp.float32)

    placed_dist_to_hex = (jnp.abs(next_green_ball_y - yellow_hex_y) +
                          jnp.abs(next_green_ball_x - yellow_hex_x))

    placed_adj = (placed_dist_to_hex <= 1.0).astype(jnp.float32)
    placed_near = (placed_dist_to_hex <= 2.0).astype(jnp.float32)
    placed_ok = (placed_dist_to_hex <= 3.0).astype(jnp.float32)

    # Large tiered success rewards
    success_reward = ball_just_placed * placed_adj * 100.0
    near_reward = ball_just_placed * (placed_near - placed_adj) * 40.0
    ok_reward = ball_just_placed * (placed_ok - placed_near) * 15.0
    far_penalty = ball_just_placed * (1.0 - placed_ok) * (-20.0)

    # Strong direct reward for PUTDOWN action when in perfect position
    action_is_putdown = (action == 4).astype(jnp.float32)
    putdown_in_perfect = action_is_putdown * was_holding_green_ball * perfect_putdown_cur * 20.0

    # Penalty for putdown when NOT in perfect position (discourages random drops)
    bad_putdown_penalty = action_is_putdown * was_holding_green_ball * (1.0 - perfect_putdown_cur) * (-3.0)

    # Step penalty
    step_penalty = -0.005

    total_reward = (
        pyr_approach_reward +
        pickup_bonus +
        hex_approach_reward +
        near_hex_bonus +
        approach_reward +
        approach_pos_bonus +
        perfect_bonus +
        in_perfect +
        putdown_in_perfect +
        bad_putdown_penalty +
        success_reward +
        near_reward +
        ok_reward +
        far_penalty +
        step_penalty
    )

    return total_reward.astype(jnp.float32)
