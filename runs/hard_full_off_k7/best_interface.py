"""
Best MDP Interface — evolved by LIMEN

Task:         Pick up the blue pyramid (transforms to green ball), place near yellow hex.
Success rate: 51%
Obs dim:      107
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

# Direction deltas: Up, Right, Down, Left
DIRECTIONS = jnp.array([(-1, 0), (0, 1), (1, 0), (0, -1)], dtype=jnp.int32)


def get_observation(state):
    H, W = state.grid.shape[:2]
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    # Agent position and direction
    agent_y_raw = state.agent.position[0].astype(jnp.float32)
    agent_x_raw = state.agent.position[1].astype(jnp.float32)
    agent_y = agent_y_raw / (H_f - 1)
    agent_x = agent_x_raw / (W_f - 1)
    dir_oh = jax.nn.one_hot(state.agent.direction, 4)

    # Pocket info
    pocket_tile_oh = jax.nn.one_hot(state.agent.pocket[0].astype(jnp.int32), 13)
    pocket_color_oh = jax.nn.one_hot(state.agent.pocket[1].astype(jnp.int32), 12)
    pocket_empty = (state.agent.pocket[0] == 0).astype(jnp.float32)
    holding_green_ball = ((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)).astype(jnp.float32)

    # Blue pyramid location
    bp_mask = (state.grid[:, :, 0] == PYRAMID) & (state.grid[:, :, 1] == BLUE)
    bp_count = jnp.sum(bp_mask).astype(jnp.float32)
    bp_y_raw = jnp.sum(yy * bp_mask) / jnp.maximum(bp_count, 1.0)
    bp_x_raw = jnp.sum(xx * bp_mask) / jnp.maximum(bp_count, 1.0)
    bp_norm_y = bp_y_raw / (H_f - 1)
    bp_norm_x = bp_x_raw / (W_f - 1)
    bp_exists = jnp.minimum(bp_count, 1.0)

    # Yellow hex location
    yh_mask = (state.grid[:, :, 0] == HEX) & (state.grid[:, :, 1] == YELLOW)
    yh_count = jnp.sum(yh_mask).astype(jnp.float32)
    yh_y_raw = jnp.sum(yy * yh_mask) / jnp.maximum(yh_count, 1.0)
    yh_x_raw = jnp.sum(xx * yh_mask) / jnp.maximum(yh_count, 1.0)
    yh_norm_y = yh_y_raw / (H_f - 1)
    yh_norm_x = yh_x_raw / (W_f - 1)
    yh_exists = jnp.minimum(yh_count, 1.0)

    # Green ball on ground (after placement)
    gb_mask = (state.grid[:, :, 0] == BALL) & (state.grid[:, :, 1] == GREEN)
    gb_count = jnp.sum(gb_mask).astype(jnp.float32)
    gb_y_raw = jnp.sum(yy * gb_mask) / jnp.maximum(gb_count, 1.0)
    gb_x_raw = jnp.sum(xx * gb_mask) / jnp.maximum(gb_count, 1.0)
    gb_norm_y = gb_y_raw / (H_f - 1)
    gb_norm_x = gb_x_raw / (W_f - 1)
    gb_on_ground = jnp.minimum(gb_count, 1.0)

    # Relative vectors (signed, normalized)
    rel_bp_y = (bp_y_raw - agent_y_raw) / jnp.maximum(H_f, 1.0)
    rel_bp_x = (bp_x_raw - agent_x_raw) / jnp.maximum(W_f, 1.0)
    rel_yh_y = (yh_y_raw - agent_y_raw) / jnp.maximum(H_f, 1.0)
    rel_yh_x = (yh_x_raw - agent_x_raw) / jnp.maximum(W_f, 1.0)
    rel_gb_y = (gb_y_raw - agent_y_raw) / jnp.maximum(H_f, 1.0)
    rel_gb_x = (gb_x_raw - agent_x_raw) / jnp.maximum(W_f, 1.0)

    # Manhattan distances (raw, normalized)
    max_dist = H_f + W_f
    dist_to_bp = (jnp.abs(agent_y_raw - bp_y_raw) + jnp.abs(agent_x_raw - bp_x_raw)) / max_dist
    dist_to_yh = (jnp.abs(agent_y_raw - yh_y_raw) + jnp.abs(agent_x_raw - yh_x_raw)) / max_dist
    dist_gb_to_yh = (jnp.abs(gb_y_raw - yh_y_raw) + jnp.abs(gb_x_raw - yh_x_raw)) / max_dist
    dist_bp_to_yh = (jnp.abs(bp_y_raw - yh_y_raw) + jnp.abs(bp_x_raw - yh_x_raw)) / max_dist

    # Front tile info
    dy = DIRECTIONS[state.agent.direction][0]
    dx = DIRECTIONS[state.agent.direction][1]
    front_y = jnp.clip(state.agent.position[0].astype(jnp.int32) + dy, 0, H - 1)
    front_x = jnp.clip(state.agent.position[1].astype(jnp.int32) + dx, 0, W - 1)
    front_tile_id = state.grid[front_y, front_x, 0]
    front_tile_color = state.grid[front_y, front_x, 1]
    front_tile_oh = jax.nn.one_hot(front_tile_id.astype(jnp.int32), 13)
    front_color_oh = jax.nn.one_hot(front_tile_color.astype(jnp.int32), 12)
    front_is_blue_pyramid = ((front_tile_id == PYRAMID) & (front_tile_color == BLUE)).astype(jnp.float32)
    front_is_yellow_hex = ((front_tile_id == HEX) & (front_tile_color == YELLOW)).astype(jnp.float32)
    front_is_floor = (front_tile_id == FLOOR).astype(jnp.float32)

    # Phase indicators (explicit task phase)
    phase_pickup = ((bp_exists > 0) & (holding_green_ball == 0)).astype(jnp.float32)
    phase_place = (holding_green_ball > 0).astype(jnp.float32)
    phase_done = ((gb_on_ground > 0) & (holding_green_ball == 0) & (bp_exists == 0)).astype(jnp.float32)

    # Action-relevant signals
    can_pickup_now = (front_is_blue_pyramid * pocket_empty).astype(jnp.float32)
    
    # For placement: agent should be adjacent to yellow hex, facing it or facing floor next to it
    dist_to_yh_raw = jnp.abs(agent_y_raw - yh_y_raw) + jnp.abs(agent_x_raw - yh_x_raw)
    adj_to_yh = (dist_to_yh_raw <= 2.0).astype(jnp.float32)
    
    # Ideal placement: agent is adjacent to hex and facing floor (can putdown in front)
    good_placement_pos = (holding_green_ball * adj_to_yh * front_is_floor).astype(jnp.float32)
    
    # Distance from placed ball to hex (key success metric)
    gb_yh_dist_raw = jnp.abs(gb_y_raw - yh_y_raw) + jnp.abs(gb_x_raw - yh_x_raw)
    gb_near_yh_1 = (gb_yh_dist_raw <= 1.0).astype(jnp.float32)
    gb_near_yh_2 = (gb_yh_dist_raw <= 2.0).astype(jnp.float32)

    # Step progress
    step_progress = state.step_num.astype(jnp.float32) / 255.0

    # 4 directional views: check tiles adjacent to agent (for spatial awareness)
    # This helps the agent understand local surroundings beyond just front tile
    adj_tiles = []
    for d in range(4):
        adj_dy = DIRECTIONS[d][0]
        adj_dx = DIRECTIONS[d][1]
        adj_y = jnp.clip(state.agent.position[0].astype(jnp.int32) + adj_dy, 0, H - 1)
        adj_x = jnp.clip(state.agent.position[1].astype(jnp.int32) + adj_dx, 0, W - 1)
        adj_tile = state.grid[adj_y, adj_x, 0]
        adj_color = state.grid[adj_y, adj_x, 1]
        is_bp = ((adj_tile == PYRAMID) & (adj_color == BLUE)).astype(jnp.float32)
        is_yh = ((adj_tile == HEX) & (adj_color == YELLOW)).astype(jnp.float32)
        is_floor = (adj_tile == FLOOR).astype(jnp.float32)
        adj_tiles.extend([is_bp, is_yh, is_floor])
    adj_tiles_arr = jnp.array(adj_tiles, dtype=jnp.float32)  # 12 features

    # Relative direction to blue pyramid (unit-ish vector)
    bp_dy = bp_y_raw - agent_y_raw
    bp_dx = bp_x_raw - agent_x_raw
    bp_dist_raw = jnp.sqrt(bp_dy**2 + bp_dx**2 + 1e-8)
    bp_dir_y = bp_dy / bp_dist_raw
    bp_dir_x = bp_dx / bp_dist_raw

    # Relative direction to yellow hex
    yh_dy = yh_y_raw - agent_y_raw
    yh_dx = yh_x_raw - agent_x_raw
    yh_dist_raw = jnp.sqrt(yh_dy**2 + yh_dx**2 + 1e-8)
    yh_dir_y = yh_dy / yh_dist_raw
    yh_dir_x = yh_dx / yh_dist_raw

    # Alignment: is agent facing toward the target?
    # Agent facing direction as unit vector
    face_dy = DIRECTIONS[state.agent.direction][0].astype(jnp.float32)
    face_dx = DIRECTIONS[state.agent.direction][1].astype(jnp.float32)
    
    # Dot product: how well aligned is agent direction with target direction
    align_to_bp = face_dy * bp_dir_y + face_dx * bp_dir_x  # -1 to 1
    align_to_yh = face_dy * yh_dir_y + face_dx * yh_dir_x  # -1 to 1

    obs = jnp.concatenate([
        jnp.array([agent_y, agent_x], dtype=jnp.float32),                          # 2
        dir_oh,                                                                      # 4
        pocket_tile_oh,                                                              # 13
        pocket_color_oh,                                                             # 12
        jnp.array([pocket_empty, holding_green_ball], dtype=jnp.float32),           # 2
        jnp.array([bp_norm_y, bp_norm_x, bp_exists], dtype=jnp.float32),            # 3
        jnp.array([rel_bp_y, rel_bp_x, dist_to_bp], dtype=jnp.float32),             # 3
        jnp.array([bp_dir_y, bp_dir_x, align_to_bp], dtype=jnp.float32),            # 3
        jnp.array([yh_norm_y, yh_norm_x, yh_exists], dtype=jnp.float32),            # 3
        jnp.array([rel_yh_y, rel_yh_x, dist_to_yh], dtype=jnp.float32),             # 3
        jnp.array([yh_dir_y, yh_dir_x, align_to_yh], dtype=jnp.float32),            # 3
        jnp.array([gb_norm_y, gb_norm_x, gb_on_ground], dtype=jnp.float32),         # 3
        jnp.array([rel_gb_y, rel_gb_x, dist_gb_to_yh], dtype=jnp.float32),          # 3
        jnp.array([dist_bp_to_yh], dtype=jnp.float32),                              # 1
        front_tile_oh,                                                               # 13
        front_color_oh,                                                              # 12
        jnp.array([front_is_blue_pyramid, front_is_yellow_hex, front_is_floor], dtype=jnp.float32),  # 3
        jnp.array([phase_pickup, phase_place, phase_done], dtype=jnp.float32),      # 3
        jnp.array([can_pickup_now, good_placement_pos, adj_to_yh], dtype=jnp.float32),  # 3
        jnp.array([gb_near_yh_1, gb_near_yh_2], dtype=jnp.float32),                # 2
        adj_tiles_arr,                                                               # 12
        jnp.array([step_progress], dtype=jnp.float32),                              # 1
    ])

    return obs.astype(jnp.float32)


def compute_reward(state, action, next_state):
    H, W = state.grid.shape[:2]
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    # ---- Current state ----
    bp_mask_s = (state.grid[:, :, 0] == PYRAMID) & (state.grid[:, :, 1] == BLUE)
    bp_count_s = jnp.sum(bp_mask_s).astype(jnp.float32)
    bp_y_s = jnp.sum(yy * bp_mask_s) / jnp.maximum(bp_count_s, 1.0)
    bp_x_s = jnp.sum(xx * bp_mask_s) / jnp.maximum(bp_count_s, 1.0)

    yh_mask_s = (state.grid[:, :, 0] == HEX) & (state.grid[:, :, 1] == YELLOW)
    yh_count_s = jnp.sum(yh_mask_s).astype(jnp.float32)
    yh_y_s = jnp.sum(yy * yh_mask_s) / jnp.maximum(yh_count_s, 1.0)
    yh_x_s = jnp.sum(xx * yh_mask_s) / jnp.maximum(yh_count_s, 1.0)

    agent_y_s = state.agent.position[0].astype(jnp.float32)
    agent_x_s = state.agent.position[1].astype(jnp.float32)

    holding_gb_s = ((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)).astype(jnp.float32)

    dist_agent_bp_s = jnp.abs(agent_y_s - bp_y_s) + jnp.abs(agent_x_s - bp_x_s)
    dist_agent_yh_s = jnp.abs(agent_y_s - yh_y_s) + jnp.abs(agent_x_s - yh_x_s)

    # ---- Next state ----
    bp_mask_ns = (next_state.grid[:, :, 0] == PYRAMID) & (next_state.grid[:, :, 1] == BLUE)
    bp_count_ns = jnp.sum(bp_mask_ns).astype(jnp.float32)

    yh_mask_ns = (next_state.grid[:, :, 0] == HEX) & (next_state.grid[:, :, 1] == YELLOW)
    yh_count_ns = jnp.sum(yh_mask_ns).astype(jnp.float32)
    yh_y_ns = jnp.sum(yy * yh_mask_ns) / jnp.maximum(yh_count_ns, 1.0)
    yh_x_ns = jnp.sum(xx * yh_mask_ns) / jnp.maximum(yh_count_ns, 1.0)

    gb_mask_ns = (next_state.grid[:, :, 0] == BALL) & (next_state.grid[:, :, 1] == GREEN)
    gb_count_ns = jnp.sum(gb_mask_ns).astype(jnp.float32)
    gb_y_ns = jnp.sum(yy * gb_mask_ns) / jnp.maximum(gb_count_ns, 1.0)
    gb_x_ns = jnp.sum(xx * gb_mask_ns) / jnp.maximum(gb_count_ns, 1.0)

    agent_y_ns = next_state.agent.position[0].astype(jnp.float32)
    agent_x_ns = next_state.agent.position[1].astype(jnp.float32)

    holding_gb_ns = ((next_state.agent.pocket[0] == BALL) & (next_state.agent.pocket[1] == GREEN)).astype(jnp.float32)

    dist_agent_bp_ns = jnp.abs(agent_y_ns - bp_y_s) + jnp.abs(agent_x_ns - bp_x_s)
    dist_agent_yh_ns = jnp.abs(agent_y_ns - yh_y_ns) + jnp.abs(agent_x_ns - yh_x_ns)
    dist_gb_yh_ns = jnp.abs(gb_y_ns - yh_y_ns) + jnp.abs(gb_x_ns - yh_x_ns)

    # ---- Key events ----
    just_picked_up = ((bp_count_s > 0) & (bp_count_ns == 0) & (holding_gb_ns > 0)).astype(jnp.float32)

    gb_on_ground_ns = (gb_count_ns > 0).astype(jnp.float32)
    just_placed = (holding_gb_s * (1.0 - holding_gb_ns) * gb_on_ground_ns).astype(jnp.float32)

    # Success thresholds
    near_hex_1 = (dist_gb_yh_ns <= 1.0).astype(jnp.float32)
    near_hex_2 = (dist_gb_yh_ns <= 2.0).astype(jnp.float32)
    near_hex_3 = (dist_gb_yh_ns <= 3.0).astype(jnp.float32)

    success = just_placed * near_hex_1

    # ---- Dense shaping ----
    # Phase 0: approach blue pyramid
    in_phase0_s = ((bp_count_s > 0) & (holding_gb_s == 0)).astype(jnp.float32)
    in_phase0_ns = ((bp_count_ns > 0) & (holding_gb_ns == 0)).astype(jnp.float32)
    approach_bp = in_phase0_s * in_phase0_ns * (dist_agent_bp_s - dist_agent_bp_ns) * 0.2

    # Phase 1: approach yellow hex while holding green ball
    approach_yh = holding_gb_s * holding_gb_ns * (dist_agent_yh_s - dist_agent_yh_ns) * 0.2

    # Bonus for being adjacent to hex while holding (encourages getting into position)
    adj_to_yh_s = (dist_agent_yh_s <= 2.0).astype(jnp.float32)
    adj_to_yh_ns = (dist_agent_yh_ns <= 2.0).astype(jnp.float32)
    very_close_to_yh_ns = (dist_agent_yh_ns <= 1.0).astype(jnp.float32)
    
    # Reward for transitioning INTO adjacency while holding (milestone-like)
    entered_adj_zone = holding_gb_ns * (1.0 - adj_to_yh_s) * adj_to_yh_ns
    
    # Continuous proximity bonus while holding and adjacent
    holding_adj_bonus = holding_gb_ns * adj_to_yh_ns * 0.05
    holding_very_close_bonus = holding_gb_ns * very_close_to_yh_ns * 0.1

    # Penalty for putting down far from hex (strong signal)
    placed_far = just_placed * (1.0 - near_hex_3)
    placed_medium = just_placed * near_hex_3 * (1.0 - near_hex_2)
    placed_close = just_placed * near_hex_2 * (1.0 - near_hex_1)

    # ---- Reward assembly ----
    reward = jnp.float32(0.0)

    # Milestone: pick up blue pyramid (large bonus to ensure agent learns this)
    reward = reward + just_picked_up * 5.0

    # Dense approach shaping
    reward = reward + approach_bp
    reward = reward + approach_yh

    # Proximity bonuses while holding
    reward = reward + entered_adj_zone * 1.0  # bonus for entering adjacency zone
    reward = reward + holding_adj_bonus
    reward = reward + holding_very_close_bonus

    # Graded success rewards (larger to push through the 44% plateau)
    reward = reward + success * 30.0                   # tight success
    reward = reward + placed_close * 10.0              # placed within 2
    reward = reward + placed_medium * 3.0              # placed within 3

    # Strong penalty for placing far from hex
    reward = reward - placed_far * 3.0

    return reward.astype(jnp.float32)
