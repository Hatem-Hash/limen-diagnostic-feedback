"""
Best MDP Interface — evolved by LIMEN

Task:         Pick up the blue pyramid (transforms to green ball), place near yellow hex.
Success rate: 64%
Obs dim:      103
Generation:   2
Iteration:    30
Mode:         full
"""

import jax
import jax.numpy as jnp

DIRECTIONS = jnp.array([(-1, 0), (0, 1), (1, 0), (0, -1)], dtype=jnp.int32)

# Tile IDs
FLOOR = 1
WALL = 2
BALL = 3
PYRAMID = 5
HEX = 11

# Color IDs
GREEN = 2
BLUE = 3
YELLOW = 5


def get_observation(state):
    H, W = state.grid.shape[:2]
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)
    max_dist = H_f + W_f

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    agent_y_raw = state.agent.position[0].astype(jnp.float32)
    agent_x_raw = state.agent.position[1].astype(jnp.float32)
    agent_y = agent_y_raw / (H_f - 1)
    agent_x = agent_x_raw / (W_f - 1)

    dir_oh = jax.nn.one_hot(state.agent.direction, 4).astype(jnp.float32)

    # --- Blue pyramid ---
    blue_pyr_mask = (state.grid[:, :, 0] == PYRAMID) & (state.grid[:, :, 1] == BLUE)
    blue_pyr_count = jnp.sum(blue_pyr_mask).astype(jnp.float32)
    blue_pyr_y_raw = jnp.sum(yy * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)
    blue_pyr_x_raw = jnp.sum(xx * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)
    blue_pyr_y = blue_pyr_y_raw / (H_f - 1)
    blue_pyr_x = blue_pyr_x_raw / (W_f - 1)
    blue_pyr_present = jnp.clip(blue_pyr_count, 0.0, 1.0)

    # --- Yellow hex ---
    yellow_hex_mask = (state.grid[:, :, 0] == HEX) & (state.grid[:, :, 1] == YELLOW)
    yellow_hex_count = jnp.sum(yellow_hex_mask).astype(jnp.float32)
    yellow_hex_y_raw = jnp.sum(yy * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)
    yellow_hex_x_raw = jnp.sum(xx * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)
    yellow_hex_y = yellow_hex_y_raw / (H_f - 1)
    yellow_hex_x = yellow_hex_x_raw / (W_f - 1)
    yellow_hex_present = jnp.clip(yellow_hex_count, 0.0, 1.0)

    # --- Green ball on grid (after putdown) ---
    green_ball_mask = (state.grid[:, :, 0] == BALL) & (state.grid[:, :, 1] == GREEN)
    green_ball_count = jnp.sum(green_ball_mask).astype(jnp.float32)
    green_ball_y_raw = jnp.sum(yy * green_ball_mask).astype(jnp.float32) / jnp.maximum(green_ball_count, 1.0)
    green_ball_x_raw = jnp.sum(xx * green_ball_mask).astype(jnp.float32) / jnp.maximum(green_ball_count, 1.0)
    green_ball_y = green_ball_y_raw / (H_f - 1)
    green_ball_x = green_ball_x_raw / (W_f - 1)
    green_ball_on_grid = jnp.clip(green_ball_count, 0.0, 1.0)

    # --- Pocket ---
    pocket_tile = state.agent.pocket[0].astype(jnp.float32) / 12.0
    pocket_color = state.agent.pocket[1].astype(jnp.float32) / 11.0
    pocket_empty = (state.agent.pocket[0] == 0).astype(jnp.float32)
    holding_green_ball = ((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    holding_anything = (state.agent.pocket[0] != 0).astype(jnp.float32)

    # --- Key distances (raw grid units) ---
    dist_to_pyr = jnp.abs(agent_y_raw - blue_pyr_y_raw) + jnp.abs(agent_x_raw - blue_pyr_x_raw)
    dist_to_hex = jnp.abs(agent_y_raw - yellow_hex_y_raw) + jnp.abs(agent_x_raw - yellow_hex_x_raw)
    dist_ball_to_hex = jnp.abs(green_ball_y_raw - yellow_hex_y_raw) + jnp.abs(green_ball_x_raw - yellow_hex_x_raw)

    dist_to_pyr_norm = dist_to_pyr / max_dist
    dist_to_hex_norm = dist_to_hex / max_dist
    dist_ball_to_hex_norm = dist_ball_to_hex / max_dist

    # Signed relative vectors
    rel_pyr_y = (blue_pyr_y_raw - agent_y_raw) / max_dist
    rel_pyr_x = (blue_pyr_x_raw - agent_x_raw) / max_dist
    rel_hex_y = (yellow_hex_y_raw - agent_y_raw) / max_dist
    rel_hex_x = (yellow_hex_x_raw - agent_x_raw) / max_dist

    # --- Front tile ---
    dy = DIRECTIONS[state.agent.direction][0]
    dx = DIRECTIONS[state.agent.direction][1]
    front_y = jnp.clip(state.agent.position[0].astype(jnp.int32) + dy, 0, H - 1)
    front_x = jnp.clip(state.agent.position[1].astype(jnp.int32) + dx, 0, W - 1)
    front_tile_id = state.grid[front_y, front_x, 0].astype(jnp.float32) / 12.0
    front_tile_color = state.grid[front_y, front_x, 1].astype(jnp.float32) / 11.0
    front_is_blue_pyr = ((state.grid[front_y, front_x, 0] == PYRAMID) & (state.grid[front_y, front_x, 1] == BLUE)).astype(jnp.float32)
    front_is_yellow_hex = ((state.grid[front_y, front_x, 0] == HEX) & (state.grid[front_y, front_x, 1] == YELLOW)).astype(jnp.float32)
    front_is_floor = (state.grid[front_y, front_x, 0] == FLOOR).astype(jnp.float32)
    front_is_wall = (state.grid[front_y, front_x, 0] == WALL).astype(jnp.float32)

    # Distance from front tile to hex (critical for putdown positioning)
    front_dist_to_hex = jnp.abs(front_y.astype(jnp.float32) - yellow_hex_y_raw) + jnp.abs(front_x.astype(jnp.float32) - yellow_hex_x_raw)
    front_adj_to_hex = (front_dist_to_hex <= 1.0).astype(jnp.float32)
    front_floor_adj_hex = (front_is_floor * front_adj_to_hex)

    # --- Phase indicators ---
    phase0 = (pocket_empty * blue_pyr_present * (1.0 - green_ball_on_grid))
    phase1 = holding_green_ball
    phase2 = green_ball_on_grid

    # --- Adjacency flags ---
    adj_to_pyr = (dist_to_pyr <= 1.5).astype(jnp.float32)
    adj_to_hex = (dist_to_hex <= 1.5).astype(jnp.float32)
    ball_adj_to_hex = (dist_ball_to_hex <= 1.5).astype(jnp.float32)

    # --- Direction alignment ---
    dir_vec_y = DIRECTIONS[state.agent.direction][0].astype(jnp.float32)
    dir_vec_x = DIRECTIONS[state.agent.direction][1].astype(jnp.float32)

    pyr_len = jnp.maximum(jnp.sqrt(rel_pyr_y**2 + rel_pyr_x**2), 1e-6)
    facing_pyr = (dir_vec_y * rel_pyr_y + dir_vec_x * rel_pyr_x) / pyr_len

    hex_len = jnp.maximum(jnp.sqrt(rel_hex_y**2 + rel_hex_x**2), 1e-6)
    facing_hex = (dir_vec_y * rel_hex_y + dir_vec_x * rel_hex_x) / hex_len

    # --- Hex neighbors info ---
    hex_y_int = yellow_hex_y_raw.astype(jnp.int32)
    hex_x_int = yellow_hex_x_raw.astype(jnp.int32)
    nbr_up_y = jnp.clip(hex_y_int - 1, 0, H - 1)
    nbr_dn_y = jnp.clip(hex_y_int + 1, 0, H - 1)
    nbr_lt_x = jnp.clip(hex_x_int - 1, 0, W - 1)
    nbr_rt_x = jnp.clip(hex_x_int + 1, 0, W - 1)
    hex_nbr_up_floor = (state.grid[nbr_up_y, hex_x_int, 0] == FLOOR).astype(jnp.float32)
    hex_nbr_dn_floor = (state.grid[nbr_dn_y, hex_x_int, 0] == FLOOR).astype(jnp.float32)
    hex_nbr_lt_floor = (state.grid[hex_y_int, nbr_lt_x, 0] == FLOOR).astype(jnp.float32)
    hex_nbr_rt_floor = (state.grid[hex_y_int, nbr_rt_x, 0] == FLOOR).astype(jnp.float32)

    # Find best (closest accessible floor) neighbor of hex to approach
    big = max_dist * 10.0
    dist_nbr_up = jnp.abs(agent_y_raw - nbr_up_y.astype(jnp.float32)) + jnp.abs(agent_x_raw - hex_x_int.astype(jnp.float32))
    dist_nbr_dn = jnp.abs(agent_y_raw - nbr_dn_y.astype(jnp.float32)) + jnp.abs(agent_x_raw - hex_x_int.astype(jnp.float32))
    dist_nbr_lt = jnp.abs(agent_y_raw - hex_y_int.astype(jnp.float32)) + jnp.abs(agent_x_raw - nbr_lt_x.astype(jnp.float32))
    dist_nbr_rt = jnp.abs(agent_y_raw - hex_y_int.astype(jnp.float32)) + jnp.abs(agent_x_raw - nbr_rt_x.astype(jnp.float32))

    dist_nbr_up_eff = jax.lax.select(hex_nbr_up_floor > 0.5, dist_nbr_up, big)
    dist_nbr_dn_eff = jax.lax.select(hex_nbr_dn_floor > 0.5, dist_nbr_dn, big)
    dist_nbr_lt_eff = jax.lax.select(hex_nbr_lt_floor > 0.5, dist_nbr_lt, big)
    dist_nbr_rt_eff = jax.lax.select(hex_nbr_rt_floor > 0.5, dist_nbr_rt, big)

    best_nbr_dist = jnp.minimum(jnp.minimum(dist_nbr_up_eff, dist_nbr_dn_eff),
                                jnp.minimum(dist_nbr_lt_eff, dist_nbr_rt_eff))

    best_is_up = (dist_nbr_up_eff == best_nbr_dist)
    best_is_dn = (~best_is_up) & (dist_nbr_dn_eff == best_nbr_dist)
    best_is_lt = (~best_is_up) & (~best_is_dn) & (dist_nbr_lt_eff == best_nbr_dist)

    best_nbr_y = jax.lax.select(best_is_up, nbr_up_y.astype(jnp.float32),
                  jax.lax.select(best_is_dn, nbr_dn_y.astype(jnp.float32),
                  jax.lax.select(best_is_lt, hex_y_int.astype(jnp.float32),
                                 hex_y_int.astype(jnp.float32))))
    best_nbr_x = jax.lax.select(best_is_up, hex_x_int.astype(jnp.float32),
                  jax.lax.select(best_is_dn, hex_x_int.astype(jnp.float32),
                  jax.lax.select(best_is_lt, nbr_lt_x.astype(jnp.float32),
                                 nbr_rt_x.astype(jnp.float32))))

    rel_best_nbr_y = (best_nbr_y - agent_y_raw) / max_dist
    rel_best_nbr_x = (best_nbr_x - agent_x_raw) / max_dist
    dist_to_best_nbr_norm = best_nbr_dist / max_dist
    at_best_nbr = ((jnp.abs(agent_y_raw - best_nbr_y) + jnp.abs(agent_x_raw - best_nbr_x)) < 0.5).astype(jnp.float32)

    # Direction from best neighbor toward hex (the direction agent should face to putdown)
    nbr_to_hex_y = yellow_hex_y_raw - best_nbr_y
    nbr_to_hex_x = yellow_hex_x_raw - best_nbr_x
    nbr_to_hex_len = jnp.maximum(jnp.sqrt(nbr_to_hex_y**2 + nbr_to_hex_x**2), 1e-6)
    facing_hex_from_nbr = (dir_vec_y * nbr_to_hex_y + dir_vec_x * nbr_to_hex_x) / nbr_to_hex_len
    ready_to_putdown = (at_best_nbr * jnp.maximum(facing_hex_from_nbr, 0.0))

    # --- 5x5 local view around agent for navigation ---
    view_features = []
    for dy_off in range(-2, 3):
        for dx_off in range(-2, 3):
            vy = jnp.clip(state.agent.position[0].astype(jnp.int32) + dy_off, 0, H - 1)
            vx = jnp.clip(state.agent.position[1].astype(jnp.int32) + dx_off, 0, W - 1)
            tid = state.grid[vy, vx, 0].astype(jnp.float32) / 12.0
            tcol = state.grid[vy, vx, 1].astype(jnp.float32) / 11.0
            view_features.append(tid)
            view_features.append(tcol)
    local_view = jnp.array(view_features, dtype=jnp.float32)  # 50

    # Step progress
    step_norm = state.step_num.astype(jnp.float32) / 255.0

    obs = jnp.concatenate([
        jnp.array([agent_y, agent_x], dtype=jnp.float32),                                        # 2
        dir_oh,                                                                                     # 4
        jnp.array([blue_pyr_y, blue_pyr_x, blue_pyr_present], dtype=jnp.float32),                # 3
        jnp.array([yellow_hex_y, yellow_hex_x, yellow_hex_present], dtype=jnp.float32),          # 3
        jnp.array([green_ball_y, green_ball_x, green_ball_on_grid], dtype=jnp.float32),          # 3
        jnp.array([pocket_tile, pocket_color, pocket_empty,
                   holding_green_ball, holding_anything], dtype=jnp.float32),                     # 5
        jnp.array([dist_to_pyr_norm, dist_to_hex_norm, dist_ball_to_hex_norm], dtype=jnp.float32), # 3
        jnp.array([rel_pyr_y, rel_pyr_x, rel_hex_y, rel_hex_x], dtype=jnp.float32),             # 4
        jnp.array([front_tile_id, front_tile_color, front_is_blue_pyr,
                   front_is_yellow_hex, front_is_floor, front_is_wall,
                   front_adj_to_hex, front_floor_adj_hex], dtype=jnp.float32),                   # 8
        jnp.array([adj_to_pyr, adj_to_hex, ball_adj_to_hex], dtype=jnp.float32),                 # 3
        jnp.array([phase0, phase1, phase2], dtype=jnp.float32),                                   # 3
        jnp.array([facing_pyr, facing_hex], dtype=jnp.float32),                                   # 2
        jnp.array([hex_nbr_up_floor, hex_nbr_dn_floor,
                   hex_nbr_lt_floor, hex_nbr_rt_floor], dtype=jnp.float32),                      # 4
        jnp.array([rel_best_nbr_y, rel_best_nbr_x,
                   dist_to_best_nbr_norm, at_best_nbr, ready_to_putdown], dtype=jnp.float32),    # 5
        local_view,                                                                                # 50
        jnp.array([step_norm], dtype=jnp.float32),                                               # 1
    ])  # total: 103

    return obs.astype(jnp.float32)


def compute_reward(state, action, next_state):
    H, W = state.grid.shape[:2]
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)
    max_dist = H_f + W_f

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    # --- Yellow hex (stable) ---
    yellow_hex_mask = (state.grid[:, :, 0] == HEX) & (state.grid[:, :, 1] == YELLOW)
    yellow_hex_count = jnp.sum(yellow_hex_mask).astype(jnp.float32)
    yellow_hex_y = jnp.sum(yy * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)
    yellow_hex_x = jnp.sum(xx * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)

    # --- Blue pyramid ---
    blue_pyr_mask = (state.grid[:, :, 0] == PYRAMID) & (state.grid[:, :, 1] == BLUE)
    blue_pyr_count = jnp.sum(blue_pyr_mask).astype(jnp.float32)
    blue_pyr_y = jnp.sum(yy * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)
    blue_pyr_x = jnp.sum(xx * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)
    pyr_exists = blue_pyr_count > 0.5

    # --- Agent positions ---
    ay_cur = state.agent.position[0].astype(jnp.float32)
    ax_cur = state.agent.position[1].astype(jnp.float32)
    ay_next = next_state.agent.position[0].astype(jnp.float32)
    ax_next = next_state.agent.position[1].astype(jnp.float32)

    # --- Pocket states ---
    pocket_empty_cur = (state.agent.pocket[0] == 0)
    pocket_empty_next = (next_state.agent.pocket[0] == 0)
    holding_green_ball_cur = (state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)
    holding_green_ball_next = (next_state.agent.pocket[0] == BALL) & (next_state.agent.pocket[1] == GREEN)

    just_picked_up_green = (pocket_empty_cur & holding_green_ball_next)
    just_put_down_green = (holding_green_ball_cur & pocket_empty_next)

    # --- Green ball on grid ---
    gb_mask_cur = (state.grid[:, :, 0] == BALL) & (state.grid[:, :, 1] == GREEN)
    gb_count_cur = jnp.sum(gb_mask_cur).astype(jnp.float32)
    gb_y_cur = jnp.sum(yy * gb_mask_cur).astype(jnp.float32) / jnp.maximum(gb_count_cur, 1.0)
    gb_x_cur = jnp.sum(xx * gb_mask_cur).astype(jnp.float32) / jnp.maximum(gb_count_cur, 1.0)
    ball_on_grid_cur = gb_count_cur > 0.5

    gb_mask_next = (next_state.grid[:, :, 0] == BALL) & (next_state.grid[:, :, 1] == GREEN)
    gb_count_next = jnp.sum(gb_mask_next).astype(jnp.float32)
    gb_y_next = jnp.sum(yy * gb_mask_next).astype(jnp.float32) / jnp.maximum(gb_count_next, 1.0)
    gb_x_next = jnp.sum(xx * gb_mask_next).astype(jnp.float32) / jnp.maximum(gb_count_next, 1.0)
    ball_on_grid_next = gb_count_next > 0.5

    # --- Key distances ---
    dist_to_pyr_cur = jnp.abs(ay_cur - blue_pyr_y) + jnp.abs(ax_cur - blue_pyr_x)
    dist_to_pyr_next = jnp.abs(ay_next - blue_pyr_y) + jnp.abs(ax_next - blue_pyr_x)

    dist_to_hex_cur = jnp.abs(ay_cur - yellow_hex_y) + jnp.abs(ax_cur - yellow_hex_x)
    dist_to_hex_next = jnp.abs(ay_next - yellow_hex_y) + jnp.abs(ax_next - yellow_hex_x)

    ball_to_hex_cur = jnp.abs(gb_y_cur - yellow_hex_y) + jnp.abs(gb_x_cur - yellow_hex_x)
    ball_to_hex_next = jnp.abs(gb_y_next - yellow_hex_y) + jnp.abs(gb_x_next - yellow_hex_x)

    # Success conditions
    success_cur = ball_on_grid_cur & (ball_to_hex_cur <= 1.5)
    success_next = ball_on_grid_next & (ball_to_hex_next <= 1.5)

    # ===== PHASE 1: Approach and pick up blue pyramid =====
    # Find best hex neighbor positions (for phase 2 shaping)
    hex_y_int = yellow_hex_y.astype(jnp.int32)
    hex_x_int = yellow_hex_x.astype(jnp.int32)
    nbr_up_y = jnp.clip(hex_y_int - 1, 0, H - 1)
    nbr_dn_y = jnp.clip(hex_y_int + 1, 0, H - 1)
    nbr_lt_x = jnp.clip(hex_x_int - 1, 0, W - 1)
    nbr_rt_x = jnp.clip(hex_x_int + 1, 0, W - 1)

    hex_nbr_up_floor = (state.grid[nbr_up_y, hex_x_int, 0] == FLOOR)
    hex_nbr_dn_floor = (state.grid[nbr_dn_y, hex_x_int, 0] == FLOOR)
    hex_nbr_lt_floor = (state.grid[hex_y_int, nbr_lt_x, 0] == FLOOR)
    hex_nbr_rt_floor = (state.grid[hex_y_int, nbr_rt_x, 0] == FLOOR)

    big = max_dist * 10.0

    # Phase 1: potential-based shaping toward pyramid
    phi1_cur = jax.lax.select(
        pyr_exists & (~holding_green_ball_cur) & (~ball_on_grid_cur),
        -dist_to_pyr_cur / max_dist,
        jnp.float32(0.0)
    )
    phi1_next = jax.lax.select(
        pyr_exists & (~holding_green_ball_next) & (~ball_on_grid_next),
        -dist_to_pyr_next / max_dist,
        jnp.float32(0.0)
    )
    shaping1 = (phi1_next - phi1_cur) * 20.0

    # Large pickup bonus
    pickup_bonus = just_picked_up_green.astype(jnp.float32) * 30.0

    # ===== PHASE 2: Carry green ball to hex neighbor and place =====
    # Use distance to closest accessible hex neighbor as potential
    dist_nbr_up_cur = jnp.abs(ay_cur - nbr_up_y.astype(jnp.float32)) + jnp.abs(ax_cur - hex_x_int.astype(jnp.float32))
    dist_nbr_dn_cur = jnp.abs(ay_cur - nbr_dn_y.astype(jnp.float32)) + jnp.abs(ax_cur - hex_x_int.astype(jnp.float32))
    dist_nbr_lt_cur = jnp.abs(ay_cur - hex_y_int.astype(jnp.float32)) + jnp.abs(ax_cur - nbr_lt_x.astype(jnp.float32))
    dist_nbr_rt_cur = jnp.abs(ay_cur - hex_y_int.astype(jnp.float32)) + jnp.abs(ax_cur - nbr_rt_x.astype(jnp.float32))

    dist_nbr_up_cur_eff = jax.lax.select(hex_nbr_up_floor, dist_nbr_up_cur, big)
    dist_nbr_dn_cur_eff = jax.lax.select(hex_nbr_dn_floor, dist_nbr_dn_cur, big)
    dist_nbr_lt_cur_eff = jax.lax.select(hex_nbr_lt_floor, dist_nbr_lt_cur, big)
    dist_nbr_rt_cur_eff = jax.lax.select(hex_nbr_rt_floor, dist_nbr_rt_cur, big)
    best_nbr_dist_cur = jnp.minimum(jnp.minimum(dist_nbr_up_cur_eff, dist_nbr_dn_cur_eff),
                                    jnp.minimum(dist_nbr_lt_cur_eff, dist_nbr_rt_cur_eff))

    dist_nbr_up_next = jnp.abs(ay_next - nbr_up_y.astype(jnp.float32)) + jnp.abs(ax_next - hex_x_int.astype(jnp.float32))
    dist_nbr_dn_next = jnp.abs(ay_next - nbr_dn_y.astype(jnp.float32)) + jnp.abs(ax_next - hex_x_int.astype(jnp.float32))
    dist_nbr_lt_next = jnp.abs(ay_next - hex_y_int.astype(jnp.float32)) + jnp.abs(ax_next - nbr_lt_x.astype(jnp.float32))
    dist_nbr_rt_next = jnp.abs(ay_next - hex_y_int.astype(jnp.float32)) + jnp.abs(ax_next - nbr_rt_x.astype(jnp.float32))

    dist_nbr_up_next_eff = jax.lax.select(hex_nbr_up_floor, dist_nbr_up_next, big)
    dist_nbr_dn_next_eff = jax.lax.select(hex_nbr_dn_floor, dist_nbr_dn_next, big)
    dist_nbr_lt_next_eff = jax.lax.select(hex_nbr_lt_floor, dist_nbr_lt_next, big)
    dist_nbr_rt_next_eff = jax.lax.select(hex_nbr_rt_floor, dist_nbr_rt_next, big)
    best_nbr_dist_next = jnp.minimum(jnp.minimum(dist_nbr_up_next_eff, dist_nbr_dn_next_eff),
                                     jnp.minimum(dist_nbr_lt_next_eff, dist_nbr_rt_next_eff))

    # Phase 2 potential: reward getting to hex neighbor while holding ball
    phi2_cur = jax.lax.select(
        holding_green_ball_cur,
        -best_nbr_dist_cur / max_dist,
        jnp.float32(0.0)
    )
    phi2_next = jax.lax.select(
        holding_green_ball_next,
        -best_nbr_dist_next / max_dist,
        jnp.float32(0.0)
    )
    shaping2 = (phi2_next - phi2_cur) * 20.0

    # ===== PHASE 3: Putdown rewards =====
    # Large bonus for placing ball near hex
    putdown_near_hex = jax.lax.select(
        just_put_down_green & ball_on_grid_next & (ball_to_hex_next <= 1.5),
        jnp.float32(80.0),
        jnp.float32(0.0)
    )

    # Strong penalty for placing far from hex
    putdown_far_penalty = jax.lax.select(
        just_put_down_green & ball_on_grid_next & (ball_to_hex_next > 1.5),
        jnp.float32(-25.0),
        jnp.float32(0.0)
    )

    # ===== SUCCESS =====
    first_success_bonus = jax.lax.select(
        (~success_cur) & success_next,
        jnp.float32(300.0),
        jnp.float32(0.0)
    )

    # Persistent success reward
    persistent_success = success_next.astype(jnp.float32) * 15.0

    # ===== COMBINE =====
    reward = (
        shaping1
        + pickup_bonus
        + shaping2
        + putdown_near_hex
        + putdown_far_penalty
        + first_success_bonus
        + persistent_success
    )

    return reward.astype(jnp.float32)
