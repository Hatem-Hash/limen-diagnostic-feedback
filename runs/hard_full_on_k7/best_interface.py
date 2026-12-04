"""
Best MDP Interface — evolved by LIMEN

Task:         Pick up the blue pyramid (transforms to green ball), place near yellow hex.
Success rate: 67%
Obs dim:      56
Generation:   2
Iteration:    30
Mode:         full
"""

import jax
import jax.numpy as jnp

# Tile IDs
FLOOR = 1
BALL = 3
PYRAMID = 5
HEX = 11

# Color IDs
BLUE = 3
GREEN = 2
YELLOW = 5

DIRECTIONS = jnp.array([(-1, 0), (0, 1), (1, 0), (0, -1)], dtype=jnp.int32)


def get_observation(state):
    H, W = state.grid.shape[:2]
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
    dir_oh = jax.nn.one_hot(state.agent.direction, 4)

    # --- Blue pyramid ---
    blue_pyr_mask = (state.grid[:, :, 0] == PYRAMID) & (state.grid[:, :, 1] == BLUE)
    blue_pyr_count = jnp.sum(blue_pyr_mask).astype(jnp.float32)
    blue_pyr_y = jnp.sum(yy * blue_pyr_mask) / jnp.maximum(blue_pyr_count, 1)
    blue_pyr_x = jnp.sum(xx * blue_pyr_mask) / jnp.maximum(blue_pyr_count, 1)
    blue_pyr_y_norm = blue_pyr_y / (H_f - 1)
    blue_pyr_x_norm = blue_pyr_x / (W_f - 1)
    blue_pyr_exists = jnp.clip(blue_pyr_count, 0.0, 1.0)

    # --- Yellow hex ---
    yellow_hex_mask = (state.grid[:, :, 0] == HEX) & (state.grid[:, :, 1] == YELLOW)
    yellow_hex_count = jnp.sum(yellow_hex_mask).astype(jnp.float32)
    yellow_hex_y = jnp.sum(yy * yellow_hex_mask) / jnp.maximum(yellow_hex_count, 1)
    yellow_hex_x = jnp.sum(xx * yellow_hex_mask) / jnp.maximum(yellow_hex_count, 1)
    yellow_hex_y_norm = yellow_hex_y / (H_f - 1)
    yellow_hex_x_norm = yellow_hex_x / (W_f - 1)
    yellow_hex_exists = jnp.clip(yellow_hex_count, 0.0, 1.0)

    # --- Green ball on ground ---
    green_ball_mask = (state.grid[:, :, 0] == BALL) & (state.grid[:, :, 1] == GREEN)
    green_ball_count = jnp.sum(green_ball_mask).astype(jnp.float32)
    green_ball_y = jnp.sum(yy * green_ball_mask) / jnp.maximum(green_ball_count, 1)
    green_ball_x = jnp.sum(xx * green_ball_mask) / jnp.maximum(green_ball_count, 1)
    green_ball_y_norm = green_ball_y / (H_f - 1)
    green_ball_x_norm = green_ball_x / (W_f - 1)
    green_ball_exists = jnp.clip(green_ball_count, 0.0, 1.0)

    # --- Pocket state ---
    holding_green_ball = ((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    pocket_empty = (state.agent.pocket[0] == 0).astype(jnp.float32)
    holding_wrong = ((state.agent.pocket[0] != 0) & ~((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN))).astype(jnp.float32)
    pocket_tile_norm = state.agent.pocket[0].astype(jnp.float32) / 12.0
    pocket_color_norm = state.agent.pocket[1].astype(jnp.float32) / 11.0

    # --- Relative vectors (signed, normalized) ---
    rel_pyr_y = (blue_pyr_y - agent_y) / jnp.maximum(H_f - 1, 1.0)
    rel_pyr_x = (blue_pyr_x - agent_x) / jnp.maximum(W_f - 1, 1.0)
    rel_hex_y = (yellow_hex_y - agent_y) / jnp.maximum(H_f - 1, 1.0)
    rel_hex_x = (yellow_hex_x - agent_x) / jnp.maximum(W_f - 1, 1.0)

    # Effective ball position (in pocket = agent pos, else on ground)
    ball_y_eff = jnp.where(holding_green_ball > 0.5, agent_y, green_ball_y)
    ball_x_eff = jnp.where(holding_green_ball > 0.5, agent_x, green_ball_x)
    rel_ball_hex_y = (yellow_hex_y - ball_y_eff) / jnp.maximum(H_f - 1, 1.0)
    rel_ball_hex_x = (yellow_hex_x - ball_x_eff) / jnp.maximum(W_f - 1, 1.0)

    # --- Distances ---
    dist_to_pyr = (jnp.abs(agent_y - blue_pyr_y) + jnp.abs(agent_x - blue_pyr_x)) / max_dist
    dist_to_hex = (jnp.abs(agent_y - yellow_hex_y) + jnp.abs(agent_x - yellow_hex_x)) / max_dist
    dist_ball_to_hex = (jnp.abs(ball_y_eff - yellow_hex_y) + jnp.abs(ball_x_eff - yellow_hex_x)) / max_dist
    dist_green_ball_to_hex_raw = jnp.abs(green_ball_y - yellow_hex_y) + jnp.abs(green_ball_x - yellow_hex_x)

    # --- Front tile ---
    dy = DIRECTIONS[state.agent.direction, 0]
    dx = DIRECTIONS[state.agent.direction, 1]
    front_y = jnp.clip(state.agent.position[0].astype(jnp.int32) + dy, 0, H - 1)
    front_x = jnp.clip(state.agent.position[1].astype(jnp.int32) + dx, 0, W - 1)
    front_tile_id_norm = state.grid[front_y, front_x, 0].astype(jnp.float32) / 12.0
    front_tile_color_norm = state.grid[front_y, front_x, 1].astype(jnp.float32) / 11.0
    front_is_blue_pyr = ((state.grid[front_y, front_x, 0] == PYRAMID) & (state.grid[front_y, front_x, 1] == BLUE)).astype(jnp.float32)
    front_is_yellow_hex = ((state.grid[front_y, front_x, 0] == HEX) & (state.grid[front_y, front_x, 1] == YELLOW)).astype(jnp.float32)
    front_is_floor = (state.grid[front_y, front_x, 0] == FLOOR).astype(jnp.float32)
    front_is_wall = (state.grid[front_y, front_x, 0] == 2).astype(jnp.float32)

    # --- All 4 directional tiles (what's in each direction from agent) ---
    # This helps agent understand local geometry without needing to turn
    agent_y_int = state.agent.position[0].astype(jnp.int32)
    agent_x_int = state.agent.position[1].astype(jnp.int32)

    up_y = jnp.clip(agent_y_int - 1, 0, H - 1)
    down_y = jnp.clip(agent_y_int + 1, 0, H - 1)
    left_x = jnp.clip(agent_x_int - 1, 0, W - 1)
    right_x = jnp.clip(agent_x_int + 1, 0, W - 1)

    # Is the blue pyramid in each direction?
    north_is_pyr = ((state.grid[up_y, agent_x_int, 0] == PYRAMID) & (state.grid[up_y, agent_x_int, 1] == BLUE)).astype(jnp.float32)
    south_is_pyr = ((state.grid[down_y, agent_x_int, 0] == PYRAMID) & (state.grid[down_y, agent_x_int, 1] == BLUE)).astype(jnp.float32)
    west_is_pyr = ((state.grid[agent_y_int, left_x, 0] == PYRAMID) & (state.grid[agent_y_int, left_x, 1] == BLUE)).astype(jnp.float32)
    east_is_pyr = ((state.grid[agent_y_int, right_x, 0] == PYRAMID) & (state.grid[agent_y_int, right_x, 1] == BLUE)).astype(jnp.float32)

    # Is the yellow hex in each direction?
    north_is_hex = ((state.grid[up_y, agent_x_int, 0] == HEX) & (state.grid[up_y, agent_x_int, 1] == YELLOW)).astype(jnp.float32)
    south_is_hex = ((state.grid[down_y, agent_x_int, 0] == HEX) & (state.grid[down_y, agent_x_int, 1] == YELLOW)).astype(jnp.float32)
    west_is_hex = ((state.grid[agent_y_int, left_x, 0] == HEX) & (state.grid[agent_y_int, left_x, 1] == YELLOW)).astype(jnp.float32)
    east_is_hex = ((state.grid[agent_y_int, right_x, 0] == HEX) & (state.grid[agent_y_int, right_x, 1] == YELLOW)).astype(jnp.float32)

    # --- Direction to pyramid (which direction should agent face to pick up) ---
    # Signed delta from agent to pyramid
    delta_pyr_y = blue_pyr_y - agent_y  # positive = pyramid is south
    delta_pyr_x = blue_pyr_x - agent_x  # positive = pyramid is east

    # Direction to hex
    delta_hex_y = yellow_hex_y - agent_y
    delta_hex_x = yellow_hex_x - agent_x

    # --- Actionability signals ---
    # Can pick up: front tile is blue pyramid and pocket is empty
    can_pickup_now = front_is_blue_pyr * pocket_empty
    # Adjacent to hex (within 2 steps Manhattan): useful for putdown
    raw_dist_to_hex = jnp.abs(agent_y - yellow_hex_y) + jnp.abs(agent_x - yellow_hex_x)
    adjacent_to_hex = (raw_dist_to_hex <= 2.0).astype(jnp.float32)
    # Can putdown near hex: holding ball and adjacent
    can_putdown_near_hex = holding_green_ball * adjacent_to_hex
    # Front is floor AND adjacent to hex (good putdown spot)
    good_putdown_spot = front_is_floor * adjacent_to_hex * holding_green_ball

    # --- Task phase ---
    phase0 = blue_pyr_exists * (1.0 - holding_green_ball) * (1.0 - green_ball_exists)  # need to pick up
    phase1 = holding_green_ball  # carrying to hex
    phase2 = green_ball_exists * (1.0 - holding_green_ball)  # placed somewhere

    # Success indicator
    success = (green_ball_exists * (dist_green_ball_to_hex_raw <= 1.5)).astype(jnp.float32)

    step_norm = state.step_num.astype(jnp.float32) / 255.0

    obs = jnp.concatenate([
        jnp.array([agent_y_norm, agent_x_norm]),                                        # 2
        dir_oh,                                                                          # 4
        jnp.array([blue_pyr_y_norm, blue_pyr_x_norm, blue_pyr_exists]),                # 3
        jnp.array([yellow_hex_y_norm, yellow_hex_x_norm, yellow_hex_exists]),          # 3
        jnp.array([green_ball_y_norm, green_ball_x_norm, green_ball_exists]),          # 3
        jnp.array([holding_green_ball, pocket_empty, holding_wrong]),                  # 3
        jnp.array([pocket_tile_norm, pocket_color_norm]),                              # 2
        jnp.array([rel_pyr_y, rel_pyr_x]),                                             # 2
        jnp.array([rel_hex_y, rel_hex_x]),                                             # 2
        jnp.array([rel_ball_hex_y, rel_ball_hex_x]),                                   # 2
        jnp.array([dist_to_pyr, dist_to_hex, dist_ball_to_hex]),                      # 3
        jnp.array([front_tile_id_norm, front_tile_color_norm]),                        # 2
        jnp.array([front_is_blue_pyr, front_is_yellow_hex, front_is_floor, front_is_wall]),  # 4
        jnp.array([north_is_pyr, south_is_pyr, west_is_pyr, east_is_pyr]),            # 4
        jnp.array([north_is_hex, south_is_hex, west_is_hex, east_is_hex]),            # 4
        jnp.array([delta_pyr_y / (H_f - 1), delta_pyr_x / (W_f - 1)]),               # 2
        jnp.array([delta_hex_y / (H_f - 1), delta_hex_x / (W_f - 1)]),               # 2
        jnp.array([can_pickup_now, can_putdown_near_hex, good_putdown_spot]),          # 3
        jnp.array([adjacent_to_hex]),                                                  # 1
        jnp.array([phase0, phase1, phase2]),                                           # 3
        jnp.array([success, step_norm]),                                               # 2
    ])  # Total: 56

    return obs.astype(jnp.float32)


def compute_reward(state, action, next_state):
    H, W = state.grid.shape[:2]
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)
    max_dist = H_f + W_f

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    # ---- Current state ----
    blue_pyr_mask_cur = (state.grid[:, :, 0] == PYRAMID) & (state.grid[:, :, 1] == BLUE)
    blue_pyr_count_cur = jnp.sum(blue_pyr_mask_cur).astype(jnp.float32)
    blue_pyr_y_cur = jnp.sum(yy * blue_pyr_mask_cur) / jnp.maximum(blue_pyr_count_cur, 1)
    blue_pyr_x_cur = jnp.sum(xx * blue_pyr_mask_cur) / jnp.maximum(blue_pyr_count_cur, 1)

    yellow_hex_mask_cur = (state.grid[:, :, 0] == HEX) & (state.grid[:, :, 1] == YELLOW)
    yellow_hex_count_cur = jnp.sum(yellow_hex_mask_cur).astype(jnp.float32)
    yellow_hex_y_cur = jnp.sum(yy * yellow_hex_mask_cur) / jnp.maximum(yellow_hex_count_cur, 1)
    yellow_hex_x_cur = jnp.sum(xx * yellow_hex_mask_cur) / jnp.maximum(yellow_hex_count_cur, 1)

    agent_y_cur = state.agent.position[0].astype(jnp.float32)
    agent_x_cur = state.agent.position[1].astype(jnp.float32)

    holding_green_ball_cur = ((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    pocket_empty_cur = (state.agent.pocket[0] == 0).astype(jnp.float32)
    holding_wrong_cur = ((state.agent.pocket[0] != 0) & ~((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN))).astype(jnp.float32)

    green_ball_mask_cur = (state.grid[:, :, 0] == BALL) & (state.grid[:, :, 1] == GREEN)
    green_ball_count_cur = jnp.sum(green_ball_mask_cur).astype(jnp.float32)
    green_ball_y_cur = jnp.sum(yy * green_ball_mask_cur) / jnp.maximum(green_ball_count_cur, 1)
    green_ball_x_cur = jnp.sum(xx * green_ball_mask_cur) / jnp.maximum(green_ball_count_cur, 1)

    # ---- Next state ----
    blue_pyr_mask_next = (next_state.grid[:, :, 0] == PYRAMID) & (next_state.grid[:, :, 1] == BLUE)
    blue_pyr_count_next = jnp.sum(blue_pyr_mask_next).astype(jnp.float32)

    yellow_hex_mask_next = (next_state.grid[:, :, 0] == HEX) & (next_state.grid[:, :, 1] == YELLOW)
    yellow_hex_count_next = jnp.sum(yellow_hex_mask_next).astype(jnp.float32)
    yellow_hex_y_next = jnp.sum(yy * yellow_hex_mask_next) / jnp.maximum(yellow_hex_count_next, 1)
    yellow_hex_x_next = jnp.sum(xx * yellow_hex_mask_next) / jnp.maximum(yellow_hex_count_next, 1)

    agent_y_next = next_state.agent.position[0].astype(jnp.float32)
    agent_x_next = next_state.agent.position[1].astype(jnp.float32)

    holding_green_ball_next = ((next_state.agent.pocket[0] == BALL) & (next_state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    pocket_empty_next = (next_state.agent.pocket[0] == 0).astype(jnp.float32)
    holding_wrong_next = ((next_state.agent.pocket[0] != 0) & ~((next_state.agent.pocket[0] == BALL) & (next_state.agent.pocket[1] == GREEN))).astype(jnp.float32)

    green_ball_mask_next = (next_state.grid[:, :, 0] == BALL) & (next_state.grid[:, :, 1] == GREEN)
    green_ball_count_next = jnp.sum(green_ball_mask_next).astype(jnp.float32)
    green_ball_y_next = jnp.sum(yy * green_ball_mask_next) / jnp.maximum(green_ball_count_next, 1)
    green_ball_x_next = jnp.sum(xx * green_ball_mask_next) / jnp.maximum(green_ball_count_next, 1)

    # ---- Success condition ----
    dist_ball_to_hex_next = jnp.abs(green_ball_y_next - yellow_hex_y_next) + jnp.abs(green_ball_x_next - yellow_hex_x_next)
    ball_on_ground_next = (green_ball_count_next > 0.5)
    ball_near_hex_next = ball_on_ground_next & (dist_ball_to_hex_next <= 1.5)

    dist_ball_to_hex_cur = jnp.abs(green_ball_y_cur - yellow_hex_y_cur) + jnp.abs(green_ball_x_cur - yellow_hex_x_cur)
    ball_on_ground_cur = (green_ball_count_cur > 0.5)
    ball_near_hex_cur = ball_on_ground_cur & (dist_ball_to_hex_cur <= 1.5)

    just_succeeded = (ball_near_hex_next & ~ball_near_hex_cur).astype(jnp.float32)

    # ---- Key transitions ----
    # Just picked up the blue pyramid (now holding green ball)
    just_picked_green = ((holding_green_ball_cur < 0.5) & (holding_green_ball_next > 0.5)).astype(jnp.float32)

    # Just dropped green ball
    just_dropped_green = ((holding_green_ball_cur > 0.5) & (holding_green_ball_next < 0.5)).astype(jnp.float32)

    # Just picked up wrong object
    just_picked_wrong = ((pocket_empty_cur > 0.5) & (pocket_empty_next < 0.5) & (holding_wrong_next > 0.5)).astype(jnp.float32)

    # ---- Dense shaping (simple, additive, phase-gated) ----
    # Phase 1: approach pyramid when not holding green ball and pyramid exists
    dist_agent_pyr_cur = (jnp.abs(agent_y_cur - blue_pyr_y_cur) + jnp.abs(agent_x_cur - blue_pyr_x_cur)) / max_dist
    dist_agent_pyr_next = (jnp.abs(agent_y_next - blue_pyr_y_cur) + jnp.abs(agent_x_next - blue_pyr_x_cur)) / max_dist
    approach_pyr = (dist_agent_pyr_cur - dist_agent_pyr_next) * (1.0 - holding_green_ball_cur) * blue_pyr_count_cur

    # Phase 2: approach hex when holding green ball
    dist_agent_hex_cur = (jnp.abs(agent_y_cur - yellow_hex_y_cur) + jnp.abs(agent_x_cur - yellow_hex_x_cur)) / max_dist
    dist_agent_hex_next = (jnp.abs(agent_y_next - yellow_hex_y_next) + jnp.abs(agent_x_next - yellow_hex_x_next)) / max_dist
    approach_hex = (dist_agent_hex_cur - dist_agent_hex_next) * holding_green_ball_cur

    # ---- Reward assembly ----
    # Large success reward
    success_reward = just_succeeded * 20.0

    # Milestone: picked up the pyramid (transforms to green ball)
    # This is a one-time event per episode (pyramid disappears after pickup)
    pickup_milestone = just_picked_green * 5.0

    # Dense approach rewards (scaled to be meaningful but not dominant)
    approach_pyr_reward = approach_pyr * 3.0
    approach_hex_reward = approach_hex * 3.0

    # Penalty for picking up wrong object
    wrong_pickup_penalty = just_picked_wrong * (-3.0)

    # Penalty for dropping green ball far from hex (strong deterrent)
    bad_drop_penalty = just_dropped_green * (1.0 - ball_near_hex_next.astype(jnp.float32)) * (-5.0)

    # Per-step penalty for holding wrong object (encourages dropping it)
    wrong_hold_step_penalty = holding_wrong_next * (-0.1)

    # Tiny step penalty for efficiency
    step_penalty = (1.0 - ball_near_hex_cur.astype(jnp.float32)) * (-0.01)

    total_reward = (
        success_reward
        + pickup_milestone
        + approach_pyr_reward
        + approach_hex_reward
        + wrong_pickup_penalty
        + bad_drop_penalty
        + wrong_hold_step_penalty
        + step_penalty
    )

    return total_reward.astype(jnp.float32)
