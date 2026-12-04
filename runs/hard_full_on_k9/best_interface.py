"""
Best MDP Interface — evolved by LIMEN

Task:         Pick up the blue pyramid (transforms to green ball), place near yellow hex.
Success rate: 85%
Obs dim:      50
Generation:   4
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

DIRECTIONS = jnp.array([(-1, 0), (0, 1), (1, 0), (0, -1)], dtype=jnp.int32)


def get_observation(state):
    H, W = state.grid.shape[:2]
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    agent_y = state.agent.position[0].astype(jnp.float32)
    agent_x = state.agent.position[1].astype(jnp.float32)
    norm_ay = agent_y / jnp.maximum(H_f - 1, 1.0)
    norm_ax = agent_x / jnp.maximum(W_f - 1, 1.0)
    dir_oh = jax.nn.one_hot(state.agent.direction, 4)

    # Pocket
    holding_green_ball = ((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    holding_blue_pyr = ((state.agent.pocket[0] == PYRAMID) & (state.agent.pocket[1] == BLUE)).astype(jnp.float32)
    holding_target = jnp.maximum(holding_green_ball, holding_blue_pyr)
    pocket_empty = (state.agent.pocket[0] == 0).astype(jnp.float32)
    pocket_tile_norm = state.agent.pocket[0].astype(jnp.float32) / 12.0
    pocket_color_norm = state.agent.pocket[1].astype(jnp.float32) / 11.0

    # Blue pyramid on grid
    bp_mask = (state.grid[:, :, 0] == PYRAMID) & (state.grid[:, :, 1] == BLUE)
    bp_count = jnp.sum(bp_mask).astype(jnp.float32)
    bp_y = jnp.sum(yy * bp_mask).astype(jnp.float32) / jnp.maximum(bp_count, 1.0)
    bp_x = jnp.sum(xx * bp_mask).astype(jnp.float32) / jnp.maximum(bp_count, 1.0)
    bp_exists = jnp.minimum(bp_count, 1.0)
    bp_norm_y = bp_y / jnp.maximum(H_f - 1, 1.0)
    bp_norm_x = bp_x / jnp.maximum(W_f - 1, 1.0)
    bp_rel_y = (bp_y - agent_y) / jnp.maximum(H_f - 1, 1.0)
    bp_rel_x = (bp_x - agent_x) / jnp.maximum(W_f - 1, 1.0)
    bp_dist = (jnp.abs(bp_y - agent_y) + jnp.abs(bp_x - agent_x)) / jnp.maximum(H_f + W_f - 2, 1.0)

    # Yellow hex on grid
    yh_mask = (state.grid[:, :, 0] == HEX) & (state.grid[:, :, 1] == YELLOW)
    yh_count = jnp.sum(yh_mask).astype(jnp.float32)
    yh_y = jnp.sum(yy * yh_mask).astype(jnp.float32) / jnp.maximum(yh_count, 1.0)
    yh_x = jnp.sum(xx * yh_mask).astype(jnp.float32) / jnp.maximum(yh_count, 1.0)
    yh_exists = jnp.minimum(yh_count, 1.0)
    yh_norm_y = yh_y / jnp.maximum(H_f - 1, 1.0)
    yh_norm_x = yh_x / jnp.maximum(W_f - 1, 1.0)
    yh_rel_y = (yh_y - agent_y) / jnp.maximum(H_f - 1, 1.0)
    yh_rel_x = (yh_x - agent_x) / jnp.maximum(W_f - 1, 1.0)
    yh_dist = (jnp.abs(yh_y - agent_y) + jnp.abs(yh_x - agent_x)) / jnp.maximum(H_f + W_f - 2, 1.0)

    # Adjacent to yellow hex (Manhattan distance)
    dist_to_hex_raw = jnp.abs(agent_y - yh_y) + jnp.abs(agent_x - yh_x)
    adj_to_hex = (dist_to_hex_raw <= 1.0).astype(jnp.float32)
    # Normalized distance to hex (useful for phase 2)
    dist_to_hex_norm = dist_to_hex_raw / jnp.maximum(H_f + W_f - 2, 1.0)

    # Front tile
    dy = DIRECTIONS[state.agent.direction, 0]
    dx = DIRECTIONS[state.agent.direction, 1]
    fy = jnp.clip(state.agent.position[0].astype(jnp.int32) + dy, 0, H - 1)
    fx = jnp.clip(state.agent.position[1].astype(jnp.int32) + dx, 0, W - 1)
    front_tile = state.grid[fy, fx, 0].astype(jnp.float32) / 12.0
    front_color = state.grid[fy, fx, 1].astype(jnp.float32) / 11.0
    front_is_bp = ((state.grid[fy, fx, 0] == PYRAMID) & (state.grid[fy, fx, 1] == BLUE)).astype(jnp.float32)
    front_is_yh = ((state.grid[fy, fx, 0] == HEX) & (state.grid[fy, fx, 1] == YELLOW)).astype(jnp.float32)
    front_is_floor = (state.grid[fy, fx, 0] == FLOOR).astype(jnp.float32)
    front_dist_to_hex = jnp.abs(fy.astype(jnp.float32) - yh_y) + jnp.abs(fx.astype(jnp.float32) - yh_x)
    front_near_hex = (front_dist_to_hex <= 1.5).astype(jnp.float32)
    front_floor_near_hex = (front_is_floor * front_near_hex)
    # Is front tile immediately adjacent to hex (dist == 1)?
    front_adj_hex = (front_dist_to_hex <= 1.0).astype(jnp.float32)
    front_floor_adj_hex = (front_is_floor * front_adj_hex)

    # Facing toward blue pyramid
    dir_to_bp_y = bp_y - agent_y
    dir_to_bp_x = bp_x - agent_x
    facing_dy = DIRECTIONS[state.agent.direction, 0].astype(jnp.float32)
    facing_dx = DIRECTIONS[state.agent.direction, 1].astype(jnp.float32)
    dot_bp = (facing_dy * dir_to_bp_y + facing_dx * dir_to_bp_x)
    facing_bp = (dot_bp > 0.0).astype(jnp.float32) * bp_exists

    # Facing toward yellow hex
    dir_to_yh_y = yh_y - agent_y
    dir_to_yh_x = yh_x - agent_x
    dot_yh = (facing_dy * dir_to_yh_y + facing_dx * dir_to_yh_x)
    facing_yh = (dot_yh > 0.0).astype(jnp.float32) * yh_exists

    # Green ball on ground
    gb_mask = (state.grid[:, :, 0] == BALL) & (state.grid[:, :, 1] == GREEN)
    gb_count = jnp.sum(gb_mask).astype(jnp.float32)
    gb_y = jnp.sum(yy * gb_mask).astype(jnp.float32) / jnp.maximum(gb_count, 1.0)
    gb_x = jnp.sum(xx * gb_mask).astype(jnp.float32) / jnp.maximum(gb_count, 1.0)
    gb_on_ground = jnp.minimum(gb_count, 1.0)
    gb_dist_to_hex_raw = jnp.abs(gb_y - yh_y) + jnp.abs(gb_x - yh_x)
    gb_dist_to_hex = gb_dist_to_hex_raw / jnp.maximum(H_f + W_f - 2, 1.0)
    gb_near_hex = (gb_on_ground * (gb_dist_to_hex_raw <= 1.5).astype(jnp.float32))

    # Phase signals
    phase0 = (bp_exists * (1.0 - holding_target))  # need to pick up blue pyramid
    phase1 = holding_target                          # holding target, go near hex and drop
    task_done = gb_near_hex * (1.0 - holding_target)  # task complete

    # Action hints
    should_pickup = (front_is_bp * pocket_empty)
    should_putdown = (holding_target * front_floor_near_hex)
    # Urgent putdown: holding target AND adjacent to hex AND front is floor
    urgent_putdown = (holding_target * adj_to_hex * front_is_floor)

    # Distance to "drop zone" (adjacent to hex while holding)
    # When holding, guide agent to get adjacent to hex
    dist_to_drop_zone = jnp.maximum(
        (dist_to_hex_raw - 1.0) / jnp.maximum(H_f + W_f - 2, 1.0),
        0.0
    ) * holding_target

    # Relative position from green ball to hex (when placed)
    gb_rel_to_hex_y = (gb_y - yh_y) / jnp.maximum(H_f - 1, 1.0) * gb_on_ground
    gb_rel_to_hex_x = (gb_x - yh_x) / jnp.maximum(W_f - 1, 1.0) * gb_on_ground

    step_norm = state.step_num.astype(jnp.float32) / 255.0

    obs = jnp.concatenate([
        jnp.array([norm_ay, norm_ax]),                   # 2
        dir_oh,                                           # 4
        jnp.array([pocket_tile_norm, pocket_color_norm]), # 2
        jnp.array([holding_green_ball, holding_blue_pyr, holding_target, pocket_empty]),  # 4
        jnp.array([bp_norm_y, bp_norm_x, bp_rel_y, bp_rel_x, bp_dist, bp_exists]),       # 6
        jnp.array([yh_norm_y, yh_norm_x, yh_rel_y, yh_rel_x, yh_dist, yh_exists]),      # 6
        jnp.array([adj_to_hex, dist_to_hex_norm]),        # 2
        jnp.array([front_tile, front_color]),             # 2
        jnp.array([front_is_bp, front_is_yh, front_is_floor, front_near_hex, front_floor_near_hex]),  # 5
        jnp.array([front_adj_hex, front_floor_adj_hex]),  # 2
        jnp.array([facing_bp, facing_yh]),               # 2
        jnp.array([gb_on_ground, gb_dist_to_hex, gb_near_hex]),  # 3
        jnp.array([gb_rel_to_hex_y, gb_rel_to_hex_x]),   # 2
        jnp.array([phase0, phase1, task_done]),           # 3
        jnp.array([should_pickup, should_putdown, urgent_putdown]),  # 3
        jnp.array([dist_to_drop_zone]),                   # 1
        jnp.array([step_norm]),                           # 1
    ])
    return obs.astype(jnp.float32)


def compute_reward(state, action, next_state):
    H, W = state.grid.shape[:2]
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)
    max_dist = H_f + W_f - 2.0

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    # Current state
    ay = state.agent.position[0].astype(jnp.float32)
    ax = state.agent.position[1].astype(jnp.float32)

    bp_mask = (state.grid[:, :, 0] == PYRAMID) & (state.grid[:, :, 1] == BLUE)
    bp_count = jnp.sum(bp_mask).astype(jnp.float32)
    bp_y = jnp.sum(yy * bp_mask).astype(jnp.float32) / jnp.maximum(bp_count, 1.0)
    bp_x = jnp.sum(xx * bp_mask).astype(jnp.float32) / jnp.maximum(bp_count, 1.0)
    bp_exists = bp_count > 0

    yh_mask = (state.grid[:, :, 0] == HEX) & (state.grid[:, :, 1] == YELLOW)
    yh_count = jnp.sum(yh_mask).astype(jnp.float32)
    yh_y = jnp.sum(yy * yh_mask).astype(jnp.float32) / jnp.maximum(yh_count, 1.0)
    yh_x = jnp.sum(xx * yh_mask).astype(jnp.float32) / jnp.maximum(yh_count, 1.0)

    holding_cur = ((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)) | \
                  ((state.agent.pocket[0] == PYRAMID) & (state.agent.pocket[1] == BLUE))

    gb_mask_cur = (state.grid[:, :, 0] == BALL) & (state.grid[:, :, 1] == GREEN)
    gb_count_cur = jnp.sum(gb_mask_cur).astype(jnp.float32)
    gb_y_cur = jnp.sum(yy * gb_mask_cur).astype(jnp.float32) / jnp.maximum(gb_count_cur, 1.0)
    gb_x_cur = jnp.sum(xx * gb_mask_cur).astype(jnp.float32) / jnp.maximum(gb_count_cur, 1.0)

    # Next state
    nay = next_state.agent.position[0].astype(jnp.float32)
    nax = next_state.agent.position[1].astype(jnp.float32)

    holding_next = ((next_state.agent.pocket[0] == BALL) & (next_state.agent.pocket[1] == GREEN)) | \
                   ((next_state.agent.pocket[0] == PYRAMID) & (next_state.agent.pocket[1] == BLUE))

    gb_mask_next = (next_state.grid[:, :, 0] == BALL) & (next_state.grid[:, :, 1] == GREEN)
    gb_count_next = jnp.sum(gb_mask_next).astype(jnp.float32)
    gb_y_next = jnp.sum(yy * gb_mask_next).astype(jnp.float32) / jnp.maximum(gb_count_next, 1.0)
    gb_x_next = jnp.sum(xx * gb_mask_next).astype(jnp.float32) / jnp.maximum(gb_count_next, 1.0)

    # === Events ===
    just_picked_up = (~holding_cur) & holding_next
    just_dropped = holding_cur & (~holding_next)

    # Success: green ball on ground near hex (not held)
    placed_dist = jnp.abs(gb_y_next - yh_y) + jnp.abs(gb_x_next - yh_x)
    ball_on_ground_next = (gb_count_next > 0) & (~holding_next)
    placed_near_hex = ball_on_ground_next & (placed_dist <= 1.5)

    # Was already placed near hex (to avoid repeated success bonus)
    cur_placed_dist = jnp.abs(gb_y_cur - yh_y) + jnp.abs(gb_x_cur - yh_x)
    ball_on_ground_cur = (gb_count_cur > 0) & (~holding_cur)
    already_placed_near = ball_on_ground_cur & (cur_placed_dist <= 1.5)

    new_success = placed_near_hex & (~already_placed_near)

    # === Reward components ===

    # 1. SUCCESS BONUS - large, one-time, must dominate
    success_bonus = jax.lax.select(new_success, jnp.float32(10.0), jnp.float32(0.0))

    # 2. PICKUP BONUS - one-time, only when pyramid existed on grid
    pickup_bonus = jax.lax.select(
        just_picked_up & bp_exists,
        jnp.float32(2.0),
        jnp.float32(0.0)
    )

    # 3. DROP PENALTY - penalize dropping far from hex (stronger than before)
    drop_far = just_dropped & (~placed_near_hex)
    drop_far_penalty = jax.lax.select(drop_far, jnp.float32(-3.0), jnp.float32(0.0))

    # 4. APPROACH SHAPING - potential-based, phase-gated
    # Phase 1: approach blue pyramid
    dist_to_bp_cur = jnp.abs(ay - bp_y) + jnp.abs(ax - bp_x)
    dist_to_bp_next = jnp.abs(nay - bp_y) + jnp.abs(nax - bp_x)
    approach_bp = (dist_to_bp_cur - dist_to_bp_next) / jnp.maximum(max_dist, 1.0)

    # Phase 2: approach yellow hex (when holding)
    # Use distance-to-drop-zone shaping: guide to adjacent position
    dist_to_adj_cur = jnp.maximum(jnp.abs(ay - yh_y) + jnp.abs(ax - yh_x) - 1.0, 0.0)
    dist_to_adj_next = jnp.maximum(jnp.abs(nay - yh_y) + jnp.abs(nax - yh_x) - 1.0, 0.0)
    approach_adj = (dist_to_adj_cur - dist_to_adj_next) / jnp.maximum(max_dist, 1.0)

    phase1_active = (~holding_cur) & bp_exists
    phase2_active = holding_cur

    shaping = jax.lax.select(
        phase1_active,
        approach_bp * 1.0,
        jax.lax.select(
            phase2_active,
            approach_adj * 1.5,  # stronger shaping for phase 2 to overcome failures
            jnp.float32(0.0)
        )
    )

    # 5. WRONG PICKUP PENALTY
    holding_wrong_cur = (state.agent.pocket[0] != 0) & (~holding_cur)
    holding_wrong_next = (next_state.agent.pocket[0] != 0) & (~holding_next)
    just_picked_wrong = (~holding_wrong_cur) & holding_wrong_next
    wrong_pickup_penalty = jax.lax.select(just_picked_wrong, jnp.float32(-1.0), jnp.float32(0.0))

    # 6. MILESTONE: first time adjacent to hex while holding (one-time)
    adj_cur = (jnp.abs(ay - yh_y) + jnp.abs(ax - yh_x) <= 1.0)
    adj_next = (jnp.abs(nay - yh_y) + jnp.abs(nax - yh_x) <= 1.0)
    just_reached_adj = holding_next & adj_next & (~adj_cur)
    adj_milestone = jax.lax.select(just_reached_adj, jnp.float32(2.0), jnp.float32(0.0))

    # 7. PUTDOWN NEAR HEX BONUS: reward the actual putdown action when adjacent to hex
    # This directly rewards the final action needed for success
    # action == 4 is PUTDOWN
    is_putdown = (action == 4).astype(jnp.bool_)
    putdown_near_hex = is_putdown & just_dropped & adj_cur
    putdown_near_hex_bonus = jax.lax.select(putdown_near_hex, jnp.float32(1.0), jnp.float32(0.0))

    total = success_bonus + pickup_bonus + drop_far_penalty + shaping + wrong_pickup_penalty + adj_milestone + putdown_near_hex_bonus

    return total.astype(jnp.float32)
