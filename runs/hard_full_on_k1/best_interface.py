"""
Best MDP Interface — evolved by LIMEN

Task:         Pick up the blue pyramid (transforms to green ball), place near yellow hex.
Success rate: 75%
Obs dim:      55
Generation:   4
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

# Action IDs
FORWARD = 0
TURN_RIGHT = 1
TURN_LEFT = 2
PICKUP = 3
PUTDOWN = 4
TOGGLE = 5


def get_observation(state):
    H, W = state.grid.shape[0], state.grid.shape[1]
    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    H_f = jnp.maximum(H - 1, 1).astype(jnp.float32)
    W_f = jnp.maximum(W - 1, 1).astype(jnp.float32)
    max_dist = H_f + W_f

    # Agent info
    agent_y = state.agent.position[0].astype(jnp.float32)
    agent_x = state.agent.position[1].astype(jnp.float32)
    norm_agent_y = agent_y / H_f
    norm_agent_x = agent_x / W_f
    dir_one_hot = jax.nn.one_hot(state.agent.direction, 4)

    # Pocket info
    pocket_tile_id = state.agent.pocket[0]
    pocket_color_id = state.agent.pocket[1]
    holding_green_ball = jnp.logical_and(
        pocket_tile_id == BALL,
        pocket_color_id == GREEN
    ).astype(jnp.float32)
    pocket_empty = (pocket_tile_id == EMPTY).astype(jnp.float32)
    pocket_tile_norm = pocket_tile_id.astype(jnp.float32) / 12.0
    pocket_color_norm = pocket_color_id.astype(jnp.float32) / 11.0

    # Blue pyramid location (on grid)
    bp_mask = jnp.logical_and(
        state.grid[:, :, 0] == PYRAMID,
        state.grid[:, :, 1] == BLUE
    )
    bp_count = jnp.sum(bp_mask).astype(jnp.float32)
    bp_y = jnp.sum(yy * bp_mask) / jnp.maximum(bp_count, 1.0)
    bp_x = jnp.sum(xx * bp_mask) / jnp.maximum(bp_count, 1.0)
    bp_exists = jnp.minimum(bp_count, 1.0)
    bp_norm_y = bp_y / H_f
    bp_norm_x = bp_x / W_f
    bp_rel_y = (bp_y - agent_y) / H_f
    bp_rel_x = (bp_x - agent_x) / W_f
    bp_dist = (jnp.abs(bp_y - agent_y) + jnp.abs(bp_x - agent_x)) / max_dist

    # Yellow hex location
    yh_mask = jnp.logical_and(
        state.grid[:, :, 0] == HEX,
        state.grid[:, :, 1] == YELLOW
    )
    yh_count = jnp.sum(yh_mask).astype(jnp.float32)
    yh_y = jnp.sum(yy * yh_mask) / jnp.maximum(yh_count, 1.0)
    yh_x = jnp.sum(xx * yh_mask) / jnp.maximum(yh_count, 1.0)
    yh_exists = jnp.minimum(yh_count, 1.0)
    yh_norm_y = yh_y / H_f
    yh_norm_x = yh_x / W_f
    yh_rel_y = (yh_y - agent_y) / H_f
    yh_rel_x = (yh_x - agent_x) / W_f
    yh_dist = (jnp.abs(yh_y - agent_y) + jnp.abs(yh_x - agent_x)) / max_dist

    # Green ball on ground (placed object after transformation)
    gb_mask = jnp.logical_and(
        state.grid[:, :, 0] == BALL,
        state.grid[:, :, 1] == GREEN
    )
    gb_count = jnp.sum(gb_mask).astype(jnp.float32)
    gb_y = jnp.sum(yy * gb_mask) / jnp.maximum(gb_count, 1.0)
    gb_x = jnp.sum(xx * gb_mask) / jnp.maximum(gb_count, 1.0)
    gb_exists = jnp.minimum(gb_count, 1.0)
    gb_to_yh_dist = (jnp.abs(gb_y - yh_y) + jnp.abs(gb_x - yh_x)) / max_dist

    # Front tile info
    dy = DIRECTIONS[state.agent.direction][0]
    dx = DIRECTIONS[state.agent.direction][1]
    agent_y_i = state.agent.position[0].astype(jnp.int32)
    agent_x_i = state.agent.position[1].astype(jnp.int32)
    front_y = jnp.clip(agent_y_i + dy, 0, H - 1)
    front_x = jnp.clip(agent_x_i + dx, 0, W - 1)
    front_tile_id = state.grid[front_y, front_x, 0].astype(jnp.float32) / 12.0
    front_tile_color = state.grid[front_y, front_x, 1].astype(jnp.float32) / 11.0
    front_is_blue_pyramid = jnp.logical_and(
        state.grid[front_y, front_x, 0] == PYRAMID,
        state.grid[front_y, front_x, 1] == BLUE
    ).astype(jnp.float32)
    front_is_yellow_hex = jnp.logical_and(
        state.grid[front_y, front_x, 0] == HEX,
        state.grid[front_y, front_x, 1] == YELLOW
    ).astype(jnp.float32)
    front_is_floor = (state.grid[front_y, front_x, 0] == FLOOR).astype(jnp.float32)
    front_is_wall = (state.grid[front_y, front_x, 0] == WALL).astype(jnp.float32)

    # Effective target: where should agent go right now?
    eff_target_y = jnp.where(holding_green_ball > 0.5, yh_y, bp_y)
    eff_target_x = jnp.where(holding_green_ball > 0.5, yh_x, bp_x)
    eff_rel_y = (eff_target_y - agent_y) / H_f
    eff_rel_x = (eff_target_x - agent_x) / W_f
    eff_dist = (jnp.abs(eff_target_y - agent_y) + jnp.abs(eff_target_x - agent_x)) / max_dist

    # Adjacency signals
    adjacent_to_bp = (bp_dist * max_dist <= 1.5).astype(jnp.float32)
    adjacent_to_yh = (yh_dist * max_dist <= 1.5).astype(jnp.float32)

    # Can complete: holding ball and adjacent to hex
    can_complete = (holding_green_ball * adjacent_to_yh)

    # Is front tile adjacent to yellow hex?
    front_y_f = front_y.astype(jnp.float32)
    front_x_f = front_x.astype(jnp.float32)
    front_to_yh_dist = jnp.abs(front_y_f - yh_y) + jnp.abs(front_x_f - yh_x)
    front_adjacent_to_yh = (front_to_yh_dist <= 1.5).astype(jnp.float32)

    # Should putdown: holding ball and front tile is adjacent to hex and is floor
    should_putdown = (holding_green_ball * front_adjacent_to_yh * front_is_floor)

    # Direct neighbor check for yellow hex (all 4 directions)
    up_y = jnp.clip(agent_y_i - 1, 0, H - 1)
    dn_y = jnp.clip(agent_y_i + 1, 0, H - 1)
    lt_x = jnp.clip(agent_x_i - 1, 0, W - 1)
    rt_x = jnp.clip(agent_x_i + 1, 0, W - 1)

    neighbor_up_is_yh = jnp.logical_and(
        state.grid[up_y, agent_x_i, 0] == HEX,
        state.grid[up_y, agent_x_i, 1] == YELLOW
    ).astype(jnp.float32)
    neighbor_dn_is_yh = jnp.logical_and(
        state.grid[dn_y, agent_x_i, 0] == HEX,
        state.grid[dn_y, agent_x_i, 1] == YELLOW
    ).astype(jnp.float32)
    neighbor_lt_is_yh = jnp.logical_and(
        state.grid[agent_y_i, lt_x, 0] == HEX,
        state.grid[agent_y_i, lt_x, 1] == YELLOW
    ).astype(jnp.float32)
    neighbor_rt_is_yh = jnp.logical_and(
        state.grid[agent_y_i, rt_x, 0] == HEX,
        state.grid[agent_y_i, rt_x, 1] == YELLOW
    ).astype(jnp.float32)
    directly_adjacent_to_yh = jnp.maximum(
        jnp.maximum(neighbor_up_is_yh, neighbor_dn_is_yh),
        jnp.maximum(neighbor_lt_is_yh, neighbor_rt_is_yh)
    )

    # Ready to complete: holding green ball AND directly adjacent to hex
    ready_to_complete = holding_green_ball * directly_adjacent_to_yh

    # Direction signs toward targets
    yh_dir_y = jnp.sign(yh_y - agent_y)
    yh_dir_x = jnp.sign(yh_x - agent_x)
    bp_dir_y = jnp.sign(bp_y - agent_y)
    bp_dir_x = jnp.sign(bp_x - agent_x)

    # Phase indicators
    phase_pick = jnp.logical_and(pocket_empty > 0.5, bp_exists > 0.5).astype(jnp.float32)
    phase_place = holding_green_ball

    # Step progress
    step_norm = state.step_num.astype(jnp.float32) / 255.0

    # Hex floor neighbors - where can we putdown near hex?
    yh_y_i = yh_y.astype(jnp.int32)
    yh_x_i = yh_x.astype(jnp.int32)
    yh_up_y = jnp.clip(yh_y_i - 1, 0, H - 1)
    yh_dn_y = jnp.clip(yh_y_i + 1, 0, H - 1)
    yh_lt_x = jnp.clip(yh_x_i - 1, 0, W - 1)
    yh_rt_x = jnp.clip(yh_x_i + 1, 0, W - 1)

    yh_up_is_floor = (state.grid[yh_up_y, yh_x_i, 0] == FLOOR).astype(jnp.float32)
    yh_dn_is_floor = (state.grid[yh_dn_y, yh_x_i, 0] == FLOOR).astype(jnp.float32)
    yh_lt_is_floor = (state.grid[yh_y_i, yh_lt_x, 0] == FLOOR).astype(jnp.float32)
    yh_rt_is_floor = (state.grid[yh_y_i, yh_rt_x, 0] == FLOOR).astype(jnp.float32)

    large = max_dist * 10.0
    yh_up_dist = jnp.abs(agent_y - yh_up_y.astype(jnp.float32)) + jnp.abs(agent_x - yh_x_i.astype(jnp.float32))
    yh_dn_dist = jnp.abs(agent_y - yh_dn_y.astype(jnp.float32)) + jnp.abs(agent_x - yh_x_i.astype(jnp.float32))
    yh_lt_dist = jnp.abs(agent_y - yh_y_i.astype(jnp.float32)) + jnp.abs(agent_x - yh_lt_x.astype(jnp.float32))
    yh_rt_dist = jnp.abs(agent_y - yh_y_i.astype(jnp.float32)) + jnp.abs(agent_x - yh_rt_x.astype(jnp.float32))

    yh_up_eff = jnp.where(yh_up_is_floor > 0.5, yh_up_dist, large)
    yh_dn_eff = jnp.where(yh_dn_is_floor > 0.5, yh_dn_dist, large)
    yh_lt_eff = jnp.where(yh_lt_is_floor > 0.5, yh_lt_dist, large)
    yh_rt_eff = jnp.where(yh_rt_is_floor > 0.5, yh_rt_dist, large)

    min_dist_to_putdown = jnp.minimum(
        jnp.minimum(yh_up_eff, yh_dn_eff),
        jnp.minimum(yh_lt_eff, yh_rt_eff)
    ) / max_dist

    dist_to_pd_when_holding = min_dist_to_putdown * holding_green_ball

    # Facing direction dot product toward targets (helps learn turning)
    facing_dy = DIRECTIONS[state.agent.direction][0].astype(jnp.float32)
    facing_dx = DIRECTIONS[state.agent.direction][1].astype(jnp.float32)
    yh_dir_y_f = jnp.sign(yh_y - agent_y)
    yh_dir_x_f = jnp.sign(yh_x - agent_x)
    bp_dir_y_f = jnp.sign(bp_y - agent_y)
    bp_dir_x_f = jnp.sign(bp_x - agent_x)
    facing_toward_yh = (facing_dy * yh_dir_y_f + facing_dx * yh_dir_x_f)
    facing_toward_bp = (facing_dy * bp_dir_y_f + facing_dx * bp_dir_x_f)

    # Nearest putdown neighbor direction (for agent to know which way to go)
    best_pd_idx = jnp.argmin(jnp.array([yh_up_eff, yh_dn_eff, yh_lt_eff, yh_rt_eff]))
    # Best putdown position coordinates
    pd_y_candidates = jnp.array([yh_up_y.astype(jnp.float32), yh_dn_y.astype(jnp.float32),
                                   yh_y_i.astype(jnp.float32), yh_y_i.astype(jnp.float32)])
    pd_x_candidates = jnp.array([yh_x_i.astype(jnp.float32), yh_x_i.astype(jnp.float32),
                                   yh_lt_x.astype(jnp.float32), yh_rt_x.astype(jnp.float32)])
    best_pd_y = pd_y_candidates[best_pd_idx]
    best_pd_x = pd_x_candidates[best_pd_idx]
    best_pd_rel_y = (best_pd_y - agent_y) / H_f
    best_pd_rel_x = (best_pd_x - agent_x) / W_f

    # Is agent AT the best putdown position (standing there, facing hex)?
    at_best_pd = jnp.logical_and(
        jnp.abs(agent_y - best_pd_y) < 0.5,
        jnp.abs(agent_x - best_pd_x) < 0.5
    ).astype(jnp.float32)

    # Facing toward hex from putdown position
    facing_toward_yh_from_pd = (facing_dy * jnp.sign(yh_y - best_pd_y) + facing_dx * jnp.sign(yh_x - best_pd_x))

    obs = jnp.concatenate([
        jnp.array([norm_agent_y, norm_agent_x], dtype=jnp.float32),           # 2
        dir_one_hot.astype(jnp.float32),                                        # 4
        jnp.array([pocket_tile_norm, pocket_color_norm,
                   holding_green_ball, pocket_empty], dtype=jnp.float32),      # 4
        jnp.array([bp_norm_y, bp_norm_x, bp_rel_y, bp_rel_x,
                   bp_dist, bp_exists], dtype=jnp.float32),                    # 6
        jnp.array([yh_norm_y, yh_norm_x, yh_rel_y, yh_rel_x,
                   yh_dist, yh_exists], dtype=jnp.float32),                    # 6
        jnp.array([gb_exists, gb_to_yh_dist], dtype=jnp.float32),             # 2
        jnp.array([front_tile_id, front_tile_color,
                   front_is_blue_pyramid, front_is_yellow_hex,
                   front_is_floor, front_is_wall], dtype=jnp.float32),        # 6
        jnp.array([eff_rel_y, eff_rel_x, eff_dist], dtype=jnp.float32),       # 3
        jnp.array([adjacent_to_bp, adjacent_to_yh, can_complete], dtype=jnp.float32),  # 3
        jnp.array([front_adjacent_to_yh, should_putdown], dtype=jnp.float32), # 2
        jnp.array([directly_adjacent_to_yh, ready_to_complete], dtype=jnp.float32),  # 2
        jnp.array([yh_dir_y, yh_dir_x, bp_dir_y, bp_dir_x], dtype=jnp.float32),  # 4
        jnp.array([min_dist_to_putdown, dist_to_pd_when_holding], dtype=jnp.float32),  # 2
        jnp.array([facing_toward_yh, facing_toward_bp], dtype=jnp.float32),   # 2
        jnp.array([best_pd_rel_y, best_pd_rel_x, at_best_pd], dtype=jnp.float32),  # 3
        jnp.array([facing_toward_yh_from_pd], dtype=jnp.float32),             # 1
        jnp.array([phase_pick, phase_place, step_norm], dtype=jnp.float32),   # 3
    ])
    return obs  # total: 55 elements


def compute_reward(state, action, next_state):
    H = state.grid.shape[0]
    W = state.grid.shape[1]
    H_f = jnp.maximum(H - 1, 1).astype(jnp.float32)
    W_f = jnp.maximum(W - 1, 1).astype(jnp.float32)
    max_dist = H_f + W_f

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    # Agent positions
    agent_y = state.agent.position[0].astype(jnp.float32)
    agent_x = state.agent.position[1].astype(jnp.float32)
    next_agent_y = next_state.agent.position[0].astype(jnp.float32)
    next_agent_x = next_state.agent.position[1].astype(jnp.float32)

    # Pocket states
    was_holding_green_ball = jnp.logical_and(
        state.agent.pocket[0] == BALL,
        state.agent.pocket[1] == GREEN
    )
    now_holding_green_ball = jnp.logical_and(
        next_state.agent.pocket[0] == BALL,
        next_state.agent.pocket[1] == GREEN
    )
    was_pocket_empty = (state.agent.pocket[0] == EMPTY)
    now_pocket_empty = (next_state.agent.pocket[0] == EMPTY)

    # Blue pyramid on grid (current state)
    bp_mask = jnp.logical_and(
        state.grid[:, :, 0] == PYRAMID,
        state.grid[:, :, 1] == BLUE
    )
    bp_count = jnp.sum(bp_mask).astype(jnp.float32)
    bp_y = jnp.sum(yy * bp_mask) / jnp.maximum(bp_count, 1.0)
    bp_x = jnp.sum(xx * bp_mask) / jnp.maximum(bp_count, 1.0)

    # Yellow hex location (current state)
    yh_mask = jnp.logical_and(
        state.grid[:, :, 0] == HEX,
        state.grid[:, :, 1] == YELLOW
    )
    yh_count = jnp.sum(yh_mask).astype(jnp.float32)
    yh_y = jnp.sum(yy * yh_mask) / jnp.maximum(yh_count, 1.0)
    yh_x = jnp.sum(xx * yh_mask) / jnp.maximum(yh_count, 1.0)

    # Yellow hex in next state
    next_yh_mask = jnp.logical_and(
        next_state.grid[:, :, 0] == HEX,
        next_state.grid[:, :, 1] == YELLOW
    )
    next_yh_count = jnp.sum(next_yh_mask).astype(jnp.float32)
    next_yh_y = jnp.sum(yy * next_yh_mask) / jnp.maximum(next_yh_count, 1.0)
    next_yh_x = jnp.sum(xx * next_yh_mask) / jnp.maximum(next_yh_count, 1.0)

    # Green ball on ground in next state
    next_gb_mask = jnp.logical_and(
        next_state.grid[:, :, 0] == BALL,
        next_state.grid[:, :, 1] == GREEN
    )
    next_gb_count = jnp.sum(next_gb_mask).astype(jnp.float32)
    next_gb_y = jnp.sum(yy * next_gb_mask) / jnp.maximum(next_gb_count, 1.0)
    next_gb_x = jnp.sum(xx * next_gb_mask) / jnp.maximum(next_gb_count, 1.0)

    # Next state bp
    next_bp_mask = jnp.logical_and(
        next_state.grid[:, :, 0] == PYRAMID,
        next_state.grid[:, :, 1] == BLUE
    )
    next_bp_count = jnp.sum(next_bp_mask).astype(jnp.float32)
    next_bp_y = jnp.sum(yy * next_bp_mask) / jnp.maximum(next_bp_count, 1.0)
    next_bp_x = jnp.sum(xx * next_bp_mask) / jnp.maximum(next_bp_count, 1.0)

    reward = jnp.float32(0.0)

    # =========================================================================
    # PHASE 1: Navigate to and pick up the blue pyramid
    # Dense shaping: approach blue pyramid when pocket empty and bp on grid
    # =========================================================================
    dist_to_bp_cur = (jnp.abs(agent_y - bp_y) + jnp.abs(agent_x - bp_x)) / max_dist
    dist_to_bp_next = (jnp.abs(next_agent_y - next_bp_y) + jnp.abs(next_agent_x - next_bp_x)) / max_dist
    approach_bp = (dist_to_bp_cur - dist_to_bp_next) * jnp.float32(1.0)

    phase1_shaping = jnp.where(
        jnp.logical_and(was_pocket_empty, bp_count > 0.5),
        approach_bp,
        jnp.float32(0.0)
    )
    reward = reward + phase1_shaping

    # Milestone: picked up the blue pyramid -> now holding green ball
    just_picked_up = jnp.logical_and(was_pocket_empty, now_holding_green_ball)
    pickup_bonus = jnp.where(just_picked_up, jnp.float32(2.0), jnp.float32(0.0))
    reward = reward + pickup_bonus

    # Penalty for picking up wrong object
    just_picked_up_something = jnp.logical_and(was_pocket_empty, ~now_pocket_empty)
    picked_up_wrong = jnp.logical_and(just_picked_up_something, ~now_holding_green_ball)
    wrong_pickup_penalty = jnp.where(picked_up_wrong, jnp.float32(-1.0), jnp.float32(0.0))
    reward = reward + wrong_pickup_penalty

    # =========================================================================
    # PHASE 2: Navigate toward putdown position (floor adjacent to yellow hex)
    # while holding green ball.
    # Use closest floor-neighbor of hex as shaping target
    # =========================================================================
    yh_y_i = yh_y.astype(jnp.int32)
    yh_x_i = yh_x.astype(jnp.int32)
    yh_up_y = jnp.clip(yh_y_i - 1, 0, H - 1)
    yh_dn_y = jnp.clip(yh_y_i + 1, 0, H - 1)
    yh_lt_x = jnp.clip(yh_x_i - 1, 0, W - 1)
    yh_rt_x = jnp.clip(yh_x_i + 1, 0, W - 1)

    yh_up_is_floor = (state.grid[yh_up_y, yh_x_i, 0] == FLOOR).astype(jnp.float32)
    yh_dn_is_floor = (state.grid[yh_dn_y, yh_x_i, 0] == FLOOR).astype(jnp.float32)
    yh_lt_is_floor = (state.grid[yh_y_i, yh_lt_x, 0] == FLOOR).astype(jnp.float32)
    yh_rt_is_floor = (state.grid[yh_y_i, yh_rt_x, 0] == FLOOR).astype(jnp.float32)

    large = max_dist * 10.0

    # Current state: distance to each floor neighbor of hex
    cur_up_dist = jnp.abs(agent_y - yh_up_y.astype(jnp.float32)) + jnp.abs(agent_x - yh_x_i.astype(jnp.float32))
    cur_dn_dist = jnp.abs(agent_y - yh_dn_y.astype(jnp.float32)) + jnp.abs(agent_x - yh_x_i.astype(jnp.float32))
    cur_lt_dist = jnp.abs(agent_y - yh_y_i.astype(jnp.float32)) + jnp.abs(agent_x - yh_lt_x.astype(jnp.float32))
    cur_rt_dist = jnp.abs(agent_y - yh_y_i.astype(jnp.float32)) + jnp.abs(agent_x - yh_rt_x.astype(jnp.float32))

    cur_up_eff = jnp.where(yh_up_is_floor > 0.5, cur_up_dist, large)
    cur_dn_eff = jnp.where(yh_dn_is_floor > 0.5, cur_dn_dist, large)
    cur_lt_eff = jnp.where(yh_lt_is_floor > 0.5, cur_lt_dist, large)
    cur_rt_eff = jnp.where(yh_rt_is_floor > 0.5, cur_rt_dist, large)

    cur_min_dist_to_pd = jnp.minimum(
        jnp.minimum(cur_up_eff, cur_dn_eff),
        jnp.minimum(cur_lt_eff, cur_rt_eff)
    ) / max_dist

    # Next state: distance to each floor neighbor of hex
    next_up_dist = jnp.abs(next_agent_y - yh_up_y.astype(jnp.float32)) + jnp.abs(next_agent_x - yh_x_i.astype(jnp.float32))
    next_dn_dist = jnp.abs(next_agent_y - yh_dn_y.astype(jnp.float32)) + jnp.abs(next_agent_x - yh_x_i.astype(jnp.float32))
    next_lt_dist = jnp.abs(next_agent_y - yh_y_i.astype(jnp.float32)) + jnp.abs(next_agent_x - yh_lt_x.astype(jnp.float32))
    next_rt_dist = jnp.abs(next_agent_y - yh_y_i.astype(jnp.float32)) + jnp.abs(next_agent_x - yh_rt_x.astype(jnp.float32))

    next_up_eff = jnp.where(yh_up_is_floor > 0.5, next_up_dist, large)
    next_dn_eff = jnp.where(yh_dn_is_floor > 0.5, next_dn_dist, large)
    next_lt_eff = jnp.where(yh_lt_is_floor > 0.5, next_lt_dist, large)
    next_rt_eff = jnp.where(yh_rt_is_floor > 0.5, next_rt_dist, large)

    next_min_dist_to_pd = jnp.minimum(
        jnp.minimum(next_up_eff, next_dn_eff),
        jnp.minimum(next_lt_eff, next_rt_eff)
    ) / max_dist

    # Approach to putdown position (floor adjacent to hex)
    approach_pd = (cur_min_dist_to_pd - next_min_dist_to_pd) * jnp.float32(1.5)

    phase2_shaping = jnp.where(
        was_holding_green_ball,
        approach_pd,
        jnp.float32(0.0)
    )
    reward = reward + phase2_shaping

    # =========================================================================
    # BONUS: Reward for being at putdown position AND facing the hex
    # This helps agent learn to orient correctly before putting down
    # =========================================================================
    # Check if agent is at a valid putdown position in next state
    next_agent_y_i = next_state.agent.position[0].astype(jnp.int32)
    next_agent_x_i = next_state.agent.position[1].astype(jnp.int32)

    # Check if next agent position is a floor neighbor of hex
    next_at_up = jnp.logical_and(
        next_agent_y_i == yh_up_y,
        next_agent_x_i == yh_x_i
    )
    next_at_dn = jnp.logical_and(
        next_agent_y_i == yh_dn_y,
        next_agent_x_i == yh_x_i
    )
    next_at_lt = jnp.logical_and(
        next_agent_y_i == yh_y_i,
        next_agent_x_i == yh_lt_x
    )
    next_at_rt = jnp.logical_and(
        next_agent_y_i == yh_y_i,
        next_agent_x_i == yh_rt_x
    )

    next_at_pd_up = jnp.logical_and(next_at_up, yh_up_is_floor > 0.5)
    next_at_pd_dn = jnp.logical_and(next_at_dn, yh_dn_is_floor > 0.5)
    next_at_pd_lt = jnp.logical_and(next_at_lt, yh_lt_is_floor > 0.5)
    next_at_pd_rt = jnp.logical_and(next_at_rt, yh_rt_is_floor > 0.5)

    next_at_any_pd = jnp.logical_or(
        jnp.logical_or(next_at_pd_up, next_at_pd_dn),
        jnp.logical_or(next_at_pd_lt, next_at_pd_rt)
    )

    # Check if front tile in next state is the yellow hex (agent facing hex from putdown pos)
    next_dy = DIRECTIONS[next_state.agent.direction][0]
    next_dx = DIRECTIONS[next_state.agent.direction][1]
    next_front_y = jnp.clip(next_agent_y_i + next_dy, 0, H - 1)
    next_front_x = jnp.clip(next_agent_x_i + next_dx, 0, W - 1)
    next_front_is_yh = jnp.logical_and(
        next_state.grid[next_front_y, next_front_x, 0] == HEX,
        next_state.grid[next_front_y, next_front_x, 1] == YELLOW
    )

    # Ready to putdown: holding ball, at putdown position, facing hex
    ready_to_putdown_next = jnp.logical_and(
        jnp.logical_and(now_holding_green_ball, next_at_any_pd),
        next_front_is_yh
    )

    # Check current state for same condition
    cur_agent_y_i = state.agent.position[0].astype(jnp.int32)
    cur_agent_x_i = state.agent.position[1].astype(jnp.int32)

    cur_at_up = jnp.logical_and(cur_agent_y_i == yh_up_y, cur_agent_x_i == yh_x_i)
    cur_at_dn = jnp.logical_and(cur_agent_y_i == yh_dn_y, cur_agent_x_i == yh_x_i)
    cur_at_lt = jnp.logical_and(cur_agent_y_i == yh_y_i, cur_agent_x_i == yh_lt_x)
    cur_at_rt = jnp.logical_and(cur_agent_y_i == yh_y_i, cur_agent_x_i == yh_rt_x)

    cur_at_pd_up = jnp.logical_and(cur_at_up, yh_up_is_floor > 0.5)
    cur_at_pd_dn = jnp.logical_and(cur_at_dn, yh_dn_is_floor > 0.5)
    cur_at_pd_lt = jnp.logical_and(cur_at_lt, yh_lt_is_floor > 0.5)
    cur_at_pd_rt = jnp.logical_and(cur_at_rt, yh_rt_is_floor > 0.5)

    cur_at_any_pd = jnp.logical_or(
        jnp.logical_or(cur_at_pd_up, cur_at_pd_dn),
        jnp.logical_or(cur_at_pd_lt, cur_at_pd_rt)
    )

    cur_dy = DIRECTIONS[state.agent.direction][0]
    cur_dx = DIRECTIONS[state.agent.direction][1]
    cur_front_y = jnp.clip(cur_agent_y_i + cur_dy, 0, H - 1)
    cur_front_x = jnp.clip(cur_agent_x_i + cur_dx, 0, W - 1)
    cur_front_is_yh = jnp.logical_and(
        state.grid[cur_front_y, cur_front_x, 0] == HEX,
        state.grid[cur_front_y, cur_front_x, 1] == YELLOW
    )

    cur_ready_to_putdown = jnp.logical_and(
        jnp.logical_and(was_holding_green_ball, cur_at_any_pd),
        cur_front_is_yh
    )

    # Bonus for transitioning INTO ready-to-putdown state
    just_entered_ready = jnp.logical_and(~cur_ready_to_putdown, ready_to_putdown_next)
    ready_bonus = jnp.where(just_entered_ready, jnp.float32(1.0), jnp.float32(0.0))
    reward = reward + ready_bonus

    # =========================================================================
    # PHASE 3: Place the green ball near the yellow hex
    # SUCCESS CONDITION: was holding green ball, now pocket empty, ball near hex
    # =========================================================================
    placed_green_ball = jnp.logical_and(
        was_holding_green_ball,
        now_pocket_empty
    )

    # Check where the ball was placed relative to the hex
    gb_to_yh_raw = jnp.abs(next_gb_y - next_yh_y) + jnp.abs(next_gb_x - next_yh_x)

    # Placed near hex (within 1 step = adjacent)
    placed_near_hex = jnp.logical_and(
        placed_green_ball,
        gb_to_yh_raw <= 1.5
    )
    completion_bonus = jnp.where(placed_near_hex, jnp.float32(20.0), jnp.float32(0.0))
    reward = reward + completion_bonus

    # Penalty for dropping far from hex - discourages random putdown
    placed_far = jnp.logical_and(placed_green_ball, gb_to_yh_raw > 1.5)
    far_drop_penalty = jnp.where(placed_far, jnp.float32(-3.0), jnp.float32(0.0))
    reward = reward + far_drop_penalty

    # Small step penalty for efficiency
    step_penalty = jnp.float32(-0.01)
    reward = reward + step_penalty

    return reward.astype(jnp.float32)
