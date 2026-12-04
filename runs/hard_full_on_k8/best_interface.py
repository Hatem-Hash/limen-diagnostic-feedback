"""
Best MDP Interface — evolved by LIMEN

Task:         Pick up the blue pyramid (transforms to green ball), place near yellow hex.
Success rate: 72%
Obs dim:      96
Generation:   3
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
GREEN = 2
BLUE = 3
YELLOW = 5

DIRECTIONS = jnp.array([[-1, 0], [0, 1], [1, 0], [0, -1]], dtype=jnp.int32)


def get_observation(state):
    grid = state.grid
    H, W = grid.shape[:2]

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    agent_y = state.agent.position[0].astype(jnp.float32)
    agent_x = state.agent.position[1].astype(jnp.float32)
    H_f = jnp.maximum(H - 1, 1).astype(jnp.float32)
    W_f = jnp.maximum(W - 1, 1).astype(jnp.float32)
    max_dist = jnp.maximum(H + W - 2, 1).astype(jnp.float32)

    norm_agent_y = agent_y / H_f
    norm_agent_x = agent_x / W_f
    direction_oh = jax.nn.one_hot(state.agent.direction, 4)

    # Pocket
    pocket_tile = state.agent.pocket[0]
    pocket_color = state.agent.pocket[1]
    pocket_empty = (pocket_tile == 0).astype(jnp.float32)
    holding_green_ball = ((pocket_tile == BALL) & (pocket_color == GREEN)).astype(jnp.float32)
    holding_wrong = ((pocket_tile != 0) & ~((pocket_tile == BALL) & (pocket_color == GREEN))).astype(jnp.float32)
    pocket_tile_oh = jax.nn.one_hot(pocket_tile.astype(jnp.int32), 13)
    pocket_color_oh = jax.nn.one_hot(pocket_color.astype(jnp.int32), 12)

    # Blue pyramid location
    blue_pyr_mask = (grid[:, :, 0] == PYRAMID) & (grid[:, :, 1] == BLUE)
    blue_pyr_count = jnp.sum(blue_pyr_mask).astype(jnp.float32)
    blue_pyr_y = jnp.sum(yy * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)
    blue_pyr_x = jnp.sum(xx * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)
    blue_pyr_exists = (blue_pyr_count > 0).astype(jnp.float32)
    rel_blue_pyr_y = (blue_pyr_y - agent_y) / H_f
    rel_blue_pyr_x = (blue_pyr_x - agent_x) / W_f
    dist_to_blue_pyr = (jnp.abs(agent_y - blue_pyr_y) + jnp.abs(agent_x - blue_pyr_x)) / max_dist
    norm_blue_pyr_y = blue_pyr_y / H_f
    norm_blue_pyr_x = blue_pyr_x / W_f

    # Yellow hex location
    yellow_hex_mask = (grid[:, :, 0] == HEX) & (grid[:, :, 1] == YELLOW)
    yellow_hex_count = jnp.sum(yellow_hex_mask).astype(jnp.float32)
    yellow_hex_y = jnp.sum(yy * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)
    yellow_hex_x = jnp.sum(xx * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)
    yellow_hex_exists = (yellow_hex_count > 0).astype(jnp.float32)
    rel_yellow_hex_y = (yellow_hex_y - agent_y) / H_f
    rel_yellow_hex_x = (yellow_hex_x - agent_x) / W_f
    dist_to_yellow_hex = (jnp.abs(agent_y - yellow_hex_y) + jnp.abs(agent_x - yellow_hex_x)) / max_dist
    norm_yellow_hex_y = yellow_hex_y / H_f
    norm_yellow_hex_x = yellow_hex_x / W_f

    # Front tile
    dy = DIRECTIONS[state.agent.direction][0]
    dx = DIRECTIONS[state.agent.direction][1]
    front_y = jnp.clip(state.agent.position[0].astype(jnp.int32) + dy, 0, H - 1)
    front_x = jnp.clip(state.agent.position[1].astype(jnp.int32) + dx, 0, W - 1)
    front_tile_id = grid[front_y, front_x, 0]
    front_tile_color = grid[front_y, front_x, 1]
    front_tile_oh = jax.nn.one_hot(front_tile_id.astype(jnp.int32), 13)
    front_color_oh = jax.nn.one_hot(front_tile_color.astype(jnp.int32), 12)
    front_is_blue_pyr = ((front_tile_id == PYRAMID) & (front_tile_color == BLUE)).astype(jnp.float32)
    front_is_yellow_hex = ((front_tile_id == HEX) & (front_tile_color == YELLOW)).astype(jnp.float32)
    front_is_floor = (front_tile_id == FLOOR).astype(jnp.float32)

    # Front tile distance to yellow hex
    front_dist_to_hex_raw = jnp.abs(front_y.astype(jnp.float32) - yellow_hex_y) + jnp.abs(front_x.astype(jnp.float32) - yellow_hex_x)
    front_adj_to_hex = (front_is_floor * (front_dist_to_hex_raw <= 1.0)).astype(jnp.float32)
    front_dist_to_hex_norm = front_dist_to_hex_raw / max_dist

    # Agent adjacency to hex
    agent_dist_to_hex_raw = jnp.abs(agent_y - yellow_hex_y) + jnp.abs(agent_x - yellow_hex_x)
    agent_adj_to_hex = (agent_dist_to_hex_raw <= 1.5).astype(jnp.float32)

    # Neighbors of agent - check which are adjacent to yellow hex and floor
    def check_neighbor(ndy, ndx):
        ny = jnp.clip((agent_y + ndy).astype(jnp.int32), 0, H - 1)
        nx = jnp.clip((agent_x + ndx).astype(jnp.int32), 0, W - 1)
        ntile = grid[ny, nx, 0]
        nfloor = (ntile == FLOOR).astype(jnp.float32)
        ndist_hex = jnp.abs(ny.astype(jnp.float32) - yellow_hex_y) + jnp.abs(nx.astype(jnp.float32) - yellow_hex_x)
        nadj_hex = (ndist_hex <= 1.0).astype(jnp.float32)
        return nfloor * nadj_hex

    n_adj_hex_up = check_neighbor(-1.0, 0.0)
    n_adj_hex_right = check_neighbor(0.0, 1.0)
    n_adj_hex_down = check_neighbor(1.0, 0.0)
    n_adj_hex_left = check_neighbor(0.0, -1.0)
    any_neighbor_adj_hex = jnp.maximum(
        jnp.maximum(n_adj_hex_up, n_adj_hex_right),
        jnp.maximum(n_adj_hex_down, n_adj_hex_left)
    )

    # Green ball on grid (placed)
    green_ball_mask = (grid[:, :, 0] == BALL) & (grid[:, :, 1] == GREEN)
    green_ball_count = jnp.sum(green_ball_mask).astype(jnp.float32)
    green_ball_y = jnp.sum(yy * green_ball_mask).astype(jnp.float32) / jnp.maximum(green_ball_count, 1.0)
    green_ball_x = jnp.sum(xx * green_ball_mask).astype(jnp.float32) / jnp.maximum(green_ball_count, 1.0)
    green_ball_exists = (green_ball_count > 0).astype(jnp.float32)
    placed_ball_dist_to_hex = (jnp.abs(green_ball_y - yellow_hex_y) + jnp.abs(green_ball_x - yellow_hex_x)) / max_dist
    placed_near = green_ball_exists * (
        (jnp.abs(green_ball_y - yellow_hex_y) + jnp.abs(green_ball_x - yellow_hex_x)) <= 1.5
    ).astype(jnp.float32)

    # Task phase signals
    phase_0 = (pocket_empty * blue_pyr_exists)
    phase_1 = holding_green_ball

    # Explicit action guidance signals
    should_pickup = (front_is_blue_pyr * pocket_empty)
    # should_putdown: holding ball AND (front floor adj to hex OR facing hex)
    should_putdown_floor = (holding_green_ball * front_adj_to_hex)
    should_putdown_hex = (holding_green_ball * front_is_yellow_hex)
    should_putdown = jnp.maximum(should_putdown_floor, should_putdown_hex)
    can_place_here = (holding_green_ball * (front_dist_to_hex_raw <= 1.0)).astype(jnp.float32)
    urgency_putdown = (holding_green_ball * agent_adj_to_hex)

    # Valid putdown exists nearby (holding ball and neighbor adj to hex)
    valid_putdown_exists = jnp.maximum(any_neighbor_adj_hex, front_adj_to_hex) * holding_green_ball
    inv_dist_to_hex_holding = holding_green_ball * (1.0 - dist_to_yellow_hex)

    step_norm = state.step_num.astype(jnp.float32) / 255.0

    obs = jnp.concatenate([
        jnp.array([norm_agent_y, norm_agent_x]),                              # 2
        direction_oh,                                                           # 4
        jnp.array([pocket_empty, holding_green_ball, holding_wrong]),          # 3
        pocket_tile_oh,                                                         # 13
        pocket_color_oh,                                                        # 12
        jnp.array([norm_blue_pyr_y, norm_blue_pyr_x,
                   rel_blue_pyr_y, rel_blue_pyr_x,
                   blue_pyr_exists, dist_to_blue_pyr]),                        # 6
        jnp.array([norm_yellow_hex_y, norm_yellow_hex_x,
                   rel_yellow_hex_y, rel_yellow_hex_x,
                   yellow_hex_exists, dist_to_yellow_hex]),                    # 6
        front_tile_oh,                                                          # 13
        front_color_oh,                                                         # 12
        jnp.array([front_is_blue_pyr, front_is_yellow_hex,
                   front_is_floor, front_adj_to_hex,
                   front_dist_to_hex_norm]),                                   # 5
        jnp.array([green_ball_exists, placed_ball_dist_to_hex, placed_near]),  # 3
        jnp.array([phase_0, phase_1]),                                          # 2
        jnp.array([agent_adj_to_hex, any_neighbor_adj_hex]),                   # 2
        jnp.array([should_pickup, should_putdown, can_place_here, urgency_putdown]),  # 4
        jnp.array([n_adj_hex_up, n_adj_hex_right, n_adj_hex_down, n_adj_hex_left]),  # 4
        jnp.array([valid_putdown_exists, inv_dist_to_hex_holding,
                   should_putdown_floor, should_putdown_hex]),                 # 4
        jnp.array([step_norm]),                                                 # 1
    ], dtype=jnp.float32)

    return obs  # total: 96 elements


def _potential(state, H, W, yy, xx):
    """Potential-based reward shaping.

    Three phases with clear offsets:
    - Phase 0: approach blue pyramid (range: [-1, 0])
    - Phase 1: holding ball, approach yellow hex (range: [2, 3])
    - Phase 2: ball placed near hex (range: [5, 6])
    """
    grid = state.grid
    max_dist = jnp.maximum(H + W - 2, 1).astype(jnp.float32)

    agent_y = state.agent.position[0].astype(jnp.float32)
    agent_x = state.agent.position[1].astype(jnp.float32)

    holding_green_ball = ((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)).astype(jnp.float32)

    # Yellow hex location
    yellow_hex_mask = (grid[:, :, 0] == HEX) & (grid[:, :, 1] == YELLOW)
    yellow_hex_count = jnp.sum(yellow_hex_mask).astype(jnp.float32)
    yellow_hex_y = jnp.sum(yy * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)
    yellow_hex_x = jnp.sum(xx * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)

    # Blue pyramid location
    blue_pyr_mask = (grid[:, :, 0] == PYRAMID) & (grid[:, :, 1] == BLUE)
    blue_pyr_count = jnp.sum(blue_pyr_mask).astype(jnp.float32)
    blue_pyr_y = jnp.sum(yy * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)
    blue_pyr_x = jnp.sum(xx * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)
    blue_pyr_exists = (blue_pyr_count > 0).astype(jnp.float32)

    # Green ball on grid
    green_ball_mask = (grid[:, :, 0] == BALL) & (grid[:, :, 1] == GREEN)
    green_ball_count = jnp.sum(green_ball_mask).astype(jnp.float32)
    green_ball_y = jnp.sum(yy * green_ball_mask).astype(jnp.float32) / jnp.maximum(green_ball_count, 1.0)
    green_ball_x = jnp.sum(xx * green_ball_mask).astype(jnp.float32) / jnp.maximum(green_ball_count, 1.0)
    ball_on_grid = (green_ball_count > 0).astype(jnp.float32)

    # Phase 0: approach pyramid (range [-1, 0])
    dist_to_pyr = (jnp.abs(agent_y - blue_pyr_y) + jnp.abs(agent_x - blue_pyr_x)) / max_dist
    pot0 = -dist_to_pyr * blue_pyr_exists

    # Phase 1: holding ball, approach hex (range [2, 3])
    dist_to_hex = (jnp.abs(agent_y - yellow_hex_y) + jnp.abs(agent_x - yellow_hex_x)) / max_dist
    pot1 = 3.0 - dist_to_hex

    # Phase 2: ball placed, want it near hex (range [5, 6])
    dist_ball_to_hex = (jnp.abs(green_ball_y - yellow_hex_y) + jnp.abs(green_ball_x - yellow_hex_x)) / max_dist
    pot2 = 6.0 - dist_ball_to_hex

    potential = (
        ball_on_grid * pot2 +
        (1.0 - ball_on_grid) * holding_green_ball * pot1 +
        (1.0 - ball_on_grid) * (1.0 - holding_green_ball) * pot0
    )

    return potential


def compute_reward(state, action, next_state):
    grid = state.grid
    next_grid = next_state.grid
    H, W = grid.shape[:2]

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    max_dist = jnp.maximum(H + W - 2, 1).astype(jnp.float32)

    next_agent_y = next_state.agent.position[0].astype(jnp.float32)
    next_agent_x = next_state.agent.position[1].astype(jnp.float32)

    # Pocket states
    state_pocket_tile = state.agent.pocket[0]
    state_pocket_color = state.agent.pocket[1]
    next_pocket_tile = next_state.agent.pocket[0]
    next_pocket_color = next_state.agent.pocket[1]

    was_holding_green_ball = ((state_pocket_tile == BALL) & (state_pocket_color == GREEN)).astype(jnp.float32)
    now_holding_green_ball = ((next_pocket_tile == BALL) & (next_pocket_color == GREEN)).astype(jnp.float32)

    # Just picked up the blue pyramid (now holding green ball)
    just_picked_up = ((state_pocket_tile == 0) & (next_pocket_tile == BALL) & (next_pocket_color == GREEN)).astype(jnp.float32)

    # Just picked up wrong object
    just_picked_wrong = (
        (state_pocket_tile == 0) &
        (next_pocket_tile != 0) &
        ~((next_pocket_tile == BALL) & (next_pocket_color == GREEN))
    ).astype(jnp.float32)

    # Just placed: was holding green ball, now empty
    just_placed = ((state_pocket_tile == BALL) & (state_pocket_color == GREEN) & (next_pocket_tile == 0)).astype(jnp.float32)

    # Yellow hex location (next state)
    next_yellow_hex_mask = (next_grid[:, :, 0] == HEX) & (next_grid[:, :, 1] == YELLOW)
    next_yellow_hex_count = jnp.sum(next_yellow_hex_mask).astype(jnp.float32)
    next_yellow_hex_y = jnp.sum(yy * next_yellow_hex_mask).astype(jnp.float32) / jnp.maximum(next_yellow_hex_count, 1.0)
    next_yellow_hex_x = jnp.sum(xx * next_yellow_hex_mask).astype(jnp.float32) / jnp.maximum(next_yellow_hex_count, 1.0)

    # Green ball location in next state
    next_green_ball_mask = (next_grid[:, :, 0] == BALL) & (next_grid[:, :, 1] == GREEN)
    next_green_ball_count = jnp.sum(next_green_ball_mask).astype(jnp.float32)
    next_green_ball_y = jnp.sum(yy * next_green_ball_mask).astype(jnp.float32) / jnp.maximum(next_green_ball_count, 1.0)
    next_green_ball_x = jnp.sum(xx * next_green_ball_mask).astype(jnp.float32) / jnp.maximum(next_green_ball_count, 1.0)

    placed_ball_dist = jnp.abs(next_green_ball_y - next_yellow_hex_y) + jnp.abs(next_green_ball_x - next_yellow_hex_x)
    ball_near_hex = (placed_ball_dist <= 1.5).astype(jnp.float32)

    # ---- SUCCESS reward ----
    success_bonus = just_placed * ball_near_hex * 15.0

    # ---- PENALTY: placing ball far from hex ----
    wrong_place_penalty = just_placed * (1.0 - ball_near_hex) * (-8.0)

    # ---- PENALTY: picking up wrong object ----
    wrong_pickup_penalty = just_picked_wrong * (-5.0)

    # ---- PICKUP BONUS ----
    pickup_bonus = just_picked_up * 1.0

    # ---- POTENTIAL-BASED SHAPING ----
    phi_s = _potential(state, H, W, yy, xx)
    phi_s_next = _potential(next_state, H, W, yy, xx)
    shaping = (phi_s_next - phi_s) * 2.0

    # ---- BONUS: holding ball and adjacent to hex ----
    next_dist_to_hex = jnp.abs(next_agent_y - next_yellow_hex_y) + jnp.abs(next_agent_x - next_yellow_hex_x)
    next_adj_to_hex = (next_dist_to_hex <= 1.5).astype(jnp.float32)
    adj_holding_bonus = next_adj_to_hex * now_holding_green_ball * 0.05

    # ---- BONUS: facing valid putdown position while holding ----
    # Critical: agent is positioned to putdown near hex
    next_dy = DIRECTIONS[next_state.agent.direction][0]
    next_dx = DIRECTIONS[next_state.agent.direction][1]
    next_front_y = jnp.clip(next_state.agent.position[0].astype(jnp.int32) + next_dy, 0, H - 1)
    next_front_x = jnp.clip(next_state.agent.position[1].astype(jnp.int32) + next_dx, 0, W - 1)
    next_front_tile_id = next_grid[next_front_y, next_front_x, 0]
    next_front_tile_color = next_grid[next_front_y, next_front_x, 1]
    next_front_is_floor = (next_front_tile_id == FLOOR).astype(jnp.float32)
    next_front_dist_to_hex = (
        jnp.abs(next_front_y.astype(jnp.float32) - next_yellow_hex_y) +
        jnp.abs(next_front_x.astype(jnp.float32) - next_yellow_hex_x)
    )
    next_front_adj_to_hex = (next_front_is_floor * (next_front_dist_to_hex <= 1.0)).astype(jnp.float32)

    # Facing valid putdown floor tile while holding
    facing_valid_putdown = next_front_adj_to_hex * now_holding_green_ball
    facing_putdown_bonus = facing_valid_putdown * 0.3

    # Facing the yellow hex itself while holding
    next_front_is_yellow_hex = (
        (next_front_tile_id == HEX) & (next_front_tile_color == YELLOW)
    ).astype(jnp.float32)
    facing_hex_holding_bonus = next_front_is_yellow_hex * now_holding_green_ball * 0.3

    # ---- PENALTY: toggle action when holding ball ----
    is_toggle = (action == 5).astype(jnp.float32)
    toggle_penalty = is_toggle * was_holding_green_ball * (-0.1)

    # ---- PENALTY: pickup action when holding ball (can't pick up, wasted) ----
    is_pickup = (action == 3).astype(jnp.float32)
    pickup_holding_penalty = is_pickup * was_holding_green_ball * (-0.05)

    # ---- Step penalty ----
    step_penalty = -0.005

    total_reward = (
        success_bonus
        + wrong_place_penalty
        + wrong_pickup_penalty
        + pickup_bonus
        + shaping
        + adj_holding_bonus
        + facing_putdown_bonus
        + facing_hex_holding_bonus
        + toggle_penalty
        + pickup_holding_penalty
        + step_penalty
    )

    return total_reward.astype(jnp.float32)
