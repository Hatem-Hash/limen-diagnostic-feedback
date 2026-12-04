"""
Best MDP Interface — evolved by LIMEN

Task:         Pick up the blue pyramid (transforms to green ball), place near yellow hex.
Success rate: 65%
Obs dim:      93
Generation:   1
Iteration:    30
Mode:         full
"""

import jax
import jax.numpy as jnp

# Tile and color constants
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


def get_observation(state):
    H, W = state.grid.shape[:2]
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)
    max_dist = H_f + W_f

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    # Agent position and direction
    agent_y = state.agent.position[0].astype(jnp.float32)
    agent_x = state.agent.position[1].astype(jnp.float32)
    agent_y_norm = agent_y / (H_f - 1.0)
    agent_x_norm = agent_x / (W_f - 1.0)
    dir_oh = jax.nn.one_hot(state.agent.direction, 4)

    # Pocket info
    pocket_empty = (state.agent.pocket[0] == 0).astype(jnp.float32)
    holding_green_ball = ((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    pocket_tile_oh = jax.nn.one_hot(state.agent.pocket[0], 13)
    pocket_color_oh = jax.nn.one_hot(state.agent.pocket[1], 12)

    # Blue pyramid location
    blue_pyr_mask = (state.grid[:, :, 0] == PYRAMID) & (state.grid[:, :, 1] == BLUE)
    blue_pyr_count = jnp.sum(blue_pyr_mask).astype(jnp.float32)
    blue_pyr_y = jnp.sum(yy * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)
    blue_pyr_x = jnp.sum(xx * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)
    blue_pyr_exists = jnp.clip(blue_pyr_count, 0.0, 1.0)

    # Yellow hex location
    yellow_hex_mask = (state.grid[:, :, 0] == HEX) & (state.grid[:, :, 1] == YELLOW)
    yellow_hex_count = jnp.sum(yellow_hex_mask).astype(jnp.float32)
    yellow_hex_y = jnp.sum(yy * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)
    yellow_hex_x = jnp.sum(xx * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)
    yellow_hex_exists = jnp.clip(yellow_hex_count, 0.0, 1.0)

    # Green ball on floor (placed)
    green_ball_mask = (state.grid[:, :, 0] == BALL) & (state.grid[:, :, 1] == GREEN)
    green_ball_count = jnp.sum(green_ball_mask).astype(jnp.float32)
    green_ball_y = jnp.sum(yy * green_ball_mask).astype(jnp.float32) / jnp.maximum(green_ball_count, 1.0)
    green_ball_x = jnp.sum(xx * green_ball_mask).astype(jnp.float32) / jnp.maximum(green_ball_count, 1.0)
    green_ball_exists = jnp.clip(green_ball_count, 0.0, 1.0)

    # Task phase
    phase_need_pickup = blue_pyr_exists * (1.0 - holding_green_ball)
    phase_holding = holding_green_ball
    phase_placed = green_ball_exists * (1.0 - holding_green_ball)

    # Distances
    dist_to_pyr = (jnp.abs(agent_y - blue_pyr_y) + jnp.abs(agent_x - blue_pyr_x)) / max_dist
    dist_to_hex = (jnp.abs(agent_y - yellow_hex_y) + jnp.abs(agent_x - yellow_hex_x)) / max_dist
    dist_ball_to_hex = (jnp.abs(green_ball_y - yellow_hex_y) + jnp.abs(green_ball_x - yellow_hex_x)) / max_dist

    # Relative vectors
    rel_to_pyr_y = (blue_pyr_y - agent_y) / max_dist
    rel_to_pyr_x = (blue_pyr_x - agent_x) / max_dist
    rel_to_hex_y = (yellow_hex_y - agent_y) / max_dist
    rel_to_hex_x = (yellow_hex_x - agent_x) / max_dist
    rel_ball_to_hex_y = (yellow_hex_y - green_ball_y) / max_dist
    rel_ball_to_hex_x = (yellow_hex_x - green_ball_x) / max_dist

    # Front tile info
    dy = DIRECTIONS[state.agent.direction][0]
    dx = DIRECTIONS[state.agent.direction][1]
    front_y = jnp.clip(state.agent.position[0].astype(jnp.int32) + dy, 0, H - 1)
    front_x = jnp.clip(state.agent.position[1].astype(jnp.int32) + dx, 0, W - 1)
    front_tile_id = state.grid[front_y, front_x, 0]
    front_tile_color = state.grid[front_y, front_x, 1]
    front_tile_oh = jax.nn.one_hot(front_tile_id, 13)
    front_color_oh = jax.nn.one_hot(front_tile_color, 12)
    front_is_blue_pyr = ((front_tile_id == PYRAMID) & (front_tile_color == BLUE)).astype(jnp.float32)
    front_is_yellow_hex = ((front_tile_id == HEX) & (front_tile_color == YELLOW)).astype(jnp.float32)
    front_is_floor = (front_tile_id == FLOOR).astype(jnp.float32)

    # Critical placement signals
    # Is agent adjacent to hex?
    dist_to_hex_raw = jnp.abs(agent_y - yellow_hex_y) + jnp.abs(agent_x - yellow_hex_x)
    agent_adj_to_hex = (dist_to_hex_raw <= 1.5).astype(jnp.float32)

    # When holding green ball and facing floor adjacent to hex — READY TO PLACE
    # The front tile must be floor AND the front tile must be adjacent to hex
    front_y_f = front_y.astype(jnp.float32)
    front_x_f = front_x.astype(jnp.float32)
    front_adj_to_hex = (
        (jnp.abs(front_y_f - yellow_hex_y) + jnp.abs(front_x_f - yellow_hex_x)) <= 1.5
    ).astype(jnp.float32)

    # Can place here: holding green ball, front is floor, front is adjacent to hex
    can_place_near_hex = holding_green_ball * front_is_floor * front_adj_to_hex

    # Is agent facing hex and holding green ball?
    facing_hex_holding = holding_green_ball * front_is_yellow_hex

    # Hex neighbor floor tiles (where we can place)
    hex_y_int = yellow_hex_y.astype(jnp.int32)
    hex_x_int = yellow_hex_x.astype(jnp.int32)
    adj_up_y = jnp.clip(hex_y_int - 1, 0, H - 1)
    adj_dn_y = jnp.clip(hex_y_int + 1, 0, H - 1)
    adj_lt_x = jnp.clip(hex_x_int - 1, 0, W - 1)
    adj_rt_x = jnp.clip(hex_x_int + 1, 0, W - 1)
    hex_adj_floor = jnp.array([
        (state.grid[adj_up_y, hex_x_int, 0] == FLOOR).astype(jnp.float32),
        (state.grid[adj_dn_y, hex_x_int, 0] == FLOOR).astype(jnp.float32),
        (state.grid[hex_y_int, adj_lt_x, 0] == FLOOR).astype(jnp.float32),
        (state.grid[hex_y_int, adj_rt_x, 0] == FLOOR).astype(jnp.float32),
    ])

    # Distance to nearest hex neighbor (for placement guidance when holding)
    dist_to_adj_up = jnp.abs(agent_y - adj_up_y.astype(jnp.float32)) + jnp.abs(agent_x - hex_x_int.astype(jnp.float32))
    dist_to_adj_dn = jnp.abs(agent_y - adj_dn_y.astype(jnp.float32)) + jnp.abs(agent_x - hex_x_int.astype(jnp.float32))
    dist_to_adj_lt = jnp.abs(agent_y - hex_y_int.astype(jnp.float32)) + jnp.abs(agent_x - adj_lt_x.astype(jnp.float32))
    dist_to_adj_rt = jnp.abs(agent_y - hex_y_int.astype(jnp.float32)) + jnp.abs(agent_x - adj_rt_x.astype(jnp.float32))
    dist_to_nearest_hex_adj = jnp.minimum(
        jnp.minimum(dist_to_adj_up, dist_to_adj_dn),
        jnp.minimum(dist_to_adj_lt, dist_to_adj_rt)
    ) / max_dist

    # Step progress
    step_norm = state.step_num.astype(jnp.float32) / 255.0

    obs = jnp.concatenate([
        # Agent state (8)
        jnp.array([agent_y_norm, agent_x_norm], dtype=jnp.float32),  # 2
        dir_oh,  # 4
        jnp.array([pocket_empty, holding_green_ball], dtype=jnp.float32),  # 2

        # Pocket one-hot (25)
        pocket_tile_oh,  # 13
        pocket_color_oh,  # 12

        # Task phase (3)
        jnp.array([phase_need_pickup, phase_holding, phase_placed], dtype=jnp.float32),  # 3

        # Blue pyramid info (5)
        jnp.array([blue_pyr_y / (H_f - 1.0), blue_pyr_x / (W_f - 1.0),
                   blue_pyr_exists, dist_to_pyr, rel_to_pyr_y, rel_to_pyr_x], dtype=jnp.float32),  # 6

        # Yellow hex info (6)
        jnp.array([yellow_hex_y / (H_f - 1.0), yellow_hex_x / (W_f - 1.0),
                   yellow_hex_exists, dist_to_hex, rel_to_hex_y, rel_to_hex_x], dtype=jnp.float32),  # 6

        # Green ball info (5)
        jnp.array([green_ball_y / (H_f - 1.0), green_ball_x / (W_f - 1.0),
                   green_ball_exists, dist_ball_to_hex, rel_ball_to_hex_y, rel_ball_to_hex_x], dtype=jnp.float32),  # 6

        # Front tile (28)
        front_tile_oh,  # 13
        front_color_oh,  # 12
        jnp.array([front_is_blue_pyr, front_is_yellow_hex, front_is_floor], dtype=jnp.float32),  # 3

        # Critical placement signals (6)
        jnp.array([
            agent_adj_to_hex,
            can_place_near_hex,
            facing_hex_holding,
            dist_to_nearest_hex_adj,
            holding_green_ball * dist_to_hex,  # weighted distance when holding
            front_adj_to_hex,
        ], dtype=jnp.float32),  # 6

        # Hex adjacency (4)
        hex_adj_floor,  # 4

        # Step (1)
        jnp.array([step_norm], dtype=jnp.float32),  # 1
    ])
    # Total: 8+25+3+6+6+6+28+6+4+1 = 93

    return obs.astype(jnp.float32)


def compute_reward(state, action, next_state):
    H, W = state.grid.shape[:2]
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)
    max_dist = H_f + W_f

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    # ---- Extract state info ----
    # Blue pyramid
    blue_pyr_mask_s = (state.grid[:, :, 0] == PYRAMID) & (state.grid[:, :, 1] == BLUE)
    blue_pyr_count_s = jnp.sum(blue_pyr_mask_s).astype(jnp.float32)
    blue_pyr_y_s = jnp.sum(yy * blue_pyr_mask_s).astype(jnp.float32) / jnp.maximum(blue_pyr_count_s, 1.0)
    blue_pyr_x_s = jnp.sum(xx * blue_pyr_mask_s).astype(jnp.float32) / jnp.maximum(blue_pyr_count_s, 1.0)

    blue_pyr_mask_ns = (next_state.grid[:, :, 0] == PYRAMID) & (next_state.grid[:, :, 1] == BLUE)
    blue_pyr_count_ns = jnp.sum(blue_pyr_mask_ns).astype(jnp.float32)

    # Yellow hex
    yellow_hex_mask_s = (state.grid[:, :, 0] == HEX) & (state.grid[:, :, 1] == YELLOW)
    yellow_hex_count_s = jnp.sum(yellow_hex_mask_s).astype(jnp.float32)
    yellow_hex_y_s = jnp.sum(yy * yellow_hex_mask_s).astype(jnp.float32) / jnp.maximum(yellow_hex_count_s, 1.0)
    yellow_hex_x_s = jnp.sum(xx * yellow_hex_mask_s).astype(jnp.float32) / jnp.maximum(yellow_hex_count_s, 1.0)

    yellow_hex_mask_ns = (next_state.grid[:, :, 0] == HEX) & (next_state.grid[:, :, 1] == YELLOW)
    yellow_hex_count_ns = jnp.sum(yellow_hex_mask_ns).astype(jnp.float32)
    yellow_hex_y_ns = jnp.sum(yy * yellow_hex_mask_ns).astype(jnp.float32) / jnp.maximum(yellow_hex_count_ns, 1.0)
    yellow_hex_x_ns = jnp.sum(xx * yellow_hex_mask_ns).astype(jnp.float32) / jnp.maximum(yellow_hex_count_ns, 1.0)

    # Agent holding state
    holding_green_ball_s = ((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    holding_green_ball_ns = ((next_state.agent.pocket[0] == BALL) & (next_state.agent.pocket[1] == GREEN)).astype(jnp.float32)

    # Agent position
    agent_y_s = state.agent.position[0].astype(jnp.float32)
    agent_x_s = state.agent.position[1].astype(jnp.float32)
    agent_y_ns = next_state.agent.position[0].astype(jnp.float32)
    agent_x_ns = next_state.agent.position[1].astype(jnp.float32)

    # Green ball on floor (next state)
    green_ball_mask_ns = (next_state.grid[:, :, 0] == BALL) & (next_state.grid[:, :, 1] == GREEN)
    green_ball_count_ns = jnp.sum(green_ball_mask_ns).astype(jnp.float32)
    green_ball_y_ns = jnp.sum(yy * green_ball_mask_ns).astype(jnp.float32) / jnp.maximum(green_ball_count_ns, 1.0)
    green_ball_x_ns = jnp.sum(xx * green_ball_mask_ns).astype(jnp.float32) / jnp.maximum(green_ball_count_ns, 1.0)

    # ---- Milestone 1: Pick up the blue pyramid ----
    just_picked_up = (
        (blue_pyr_count_s > 0.5) &
        (blue_pyr_count_ns < 0.5) &
        (holding_green_ball_ns > 0.5)
    ).astype(jnp.float32)
    pickup_bonus = just_picked_up * 1.0

    # ---- Milestone 2: Place green ball near yellow hex ----
    dist_ball_to_hex_ns = (
        jnp.abs(green_ball_y_ns - yellow_hex_y_ns) +
        jnp.abs(green_ball_x_ns - yellow_hex_x_ns)
    )

    just_placed = (
        (holding_green_ball_s > 0.5) &
        (holding_green_ball_ns < 0.5) &
        (green_ball_count_ns > 0.5)
    ).astype(jnp.float32)

    near_hex = (dist_ball_to_hex_ns <= 1.5).astype(jnp.float32)
    success_bonus = just_placed * near_hex * 10.0

    # Penalty for dropping far from hex
    bad_drop = just_placed * (1.0 - near_hex) * (-1.0)

    # ---- Phase-gated distance shaping ----
    # Phase 1: approach pyramid (only when not holding and pyramid exists)
    # Use SIGNED potential difference to avoid reward flooding
    not_holding_s = 1.0 - holding_green_ball_s
    not_holding_ns = 1.0 - holding_green_ball_ns
    pyr_exists_s = jnp.clip(blue_pyr_count_s, 0.0, 1.0)
    pyr_exists_ns = jnp.clip(blue_pyr_count_ns, 0.0, 1.0)

    dist_to_pyr_s = jnp.abs(agent_y_s - blue_pyr_y_s) + jnp.abs(agent_x_s - blue_pyr_x_s)
    blue_pyr_y_ns = jnp.sum(yy * blue_pyr_mask_ns).astype(jnp.float32) / jnp.maximum(blue_pyr_count_ns, 1.0)
    blue_pyr_x_ns = jnp.sum(xx * blue_pyr_mask_ns).astype(jnp.float32) / jnp.maximum(blue_pyr_count_ns, 1.0)
    dist_to_pyr_ns = jnp.abs(agent_y_ns - blue_pyr_y_ns) + jnp.abs(agent_x_ns - blue_pyr_x_ns)

    # Potential-based shaping: phi(s) = -dist (higher potential when closer)
    phi_pyr_s = not_holding_s * pyr_exists_s * (-dist_to_pyr_s / max_dist)
    phi_pyr_ns = not_holding_ns * pyr_exists_ns * (-dist_to_pyr_ns / max_dist)
    shaping_pyr = phi_pyr_ns - phi_pyr_s

    # Phase 2: approach hex (only when holding green ball)
    # Use distance to nearest floor neighbor of hex (where we can actually place)
    hex_y_int_s = yellow_hex_y_s.astype(jnp.int32)
    hex_x_int_s = yellow_hex_x_s.astype(jnp.int32)
    adj_up_y_s = jnp.clip(hex_y_int_s - 1, 0, H - 1)
    adj_dn_y_s = jnp.clip(hex_y_int_s + 1, 0, H - 1)
    adj_lt_x_s = jnp.clip(hex_x_int_s - 1, 0, W - 1)
    adj_rt_x_s = jnp.clip(hex_x_int_s + 1, 0, W - 1)

    d_up_s = jnp.abs(agent_y_s - adj_up_y_s.astype(jnp.float32)) + jnp.abs(agent_x_s - hex_x_int_s.astype(jnp.float32))
    d_dn_s = jnp.abs(agent_y_s - adj_dn_y_s.astype(jnp.float32)) + jnp.abs(agent_x_s - hex_x_int_s.astype(jnp.float32))
    d_lt_s = jnp.abs(agent_y_s - hex_y_int_s.astype(jnp.float32)) + jnp.abs(agent_x_s - adj_lt_x_s.astype(jnp.float32))
    d_rt_s = jnp.abs(agent_y_s - hex_y_int_s.astype(jnp.float32)) + jnp.abs(agent_x_s - adj_rt_x_s.astype(jnp.float32))
    dist_to_hex_adj_s = jnp.minimum(jnp.minimum(d_up_s, d_dn_s), jnp.minimum(d_lt_s, d_rt_s))

    hex_y_int_ns = yellow_hex_y_ns.astype(jnp.int32)
    hex_x_int_ns = yellow_hex_x_ns.astype(jnp.int32)
    adj_up_y_ns = jnp.clip(hex_y_int_ns - 1, 0, H - 1)
    adj_dn_y_ns = jnp.clip(hex_y_int_ns + 1, 0, H - 1)
    adj_lt_x_ns = jnp.clip(hex_x_int_ns - 1, 0, W - 1)
    adj_rt_x_ns = jnp.clip(hex_x_int_ns + 1, 0, W - 1)

    d_up_ns = jnp.abs(agent_y_ns - adj_up_y_ns.astype(jnp.float32)) + jnp.abs(agent_x_ns - hex_x_int_ns.astype(jnp.float32))
    d_dn_ns = jnp.abs(agent_y_ns - adj_dn_y_ns.astype(jnp.float32)) + jnp.abs(agent_x_ns - hex_x_int_ns.astype(jnp.float32))
    d_lt_ns = jnp.abs(agent_y_ns - hex_y_int_ns.astype(jnp.float32)) + jnp.abs(agent_x_ns - adj_lt_x_ns.astype(jnp.float32))
    d_rt_ns = jnp.abs(agent_y_ns - hex_y_int_ns.astype(jnp.float32)) + jnp.abs(agent_x_ns - adj_rt_x_ns.astype(jnp.float32))
    dist_to_hex_adj_ns = jnp.minimum(jnp.minimum(d_up_ns, d_dn_ns), jnp.minimum(d_lt_ns, d_rt_ns))

    phi_hex_s = holding_green_ball_s * (-dist_to_hex_adj_s / max_dist)
    phi_hex_ns = holding_green_ball_ns * (-dist_to_hex_adj_ns / max_dist)
    shaping_hex = phi_hex_ns - phi_hex_s

    # ---- Combine rewards ----
    # Key design: shaping weights are SMALL relative to milestone bonuses
    # This prevents reward flooding while still guiding the agent
    reward = (
        shaping_pyr * 0.3 +    # Small guidance toward pyramid
        pickup_bonus * 1.0 +   # Clear milestone for pickup
        shaping_hex * 0.5 +    # Slightly larger guidance for phase 2 (harder)
        success_bonus +        # Large bonus for task completion (10.0)
        bad_drop               # Penalty for wrong placement
    )

    return reward.astype(jnp.float32)
