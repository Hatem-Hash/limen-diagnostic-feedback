"""
Best MDP Interface — evolved by LIMEN

Task:         Pick up the blue pyramid (transforms to green ball), place near yellow hex.
Success rate: 65%
Obs dim:      43
Generation:   2
Iteration:    30
Mode:         full
"""

import jax
import jax.numpy as jnp

# Tile IDs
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
EMPTY_COLOR = 0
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
    max_dist = H_f + W_f - 2.0

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    # Agent position and direction
    agent_y = state.agent.position[0].astype(jnp.float32) / (H_f - 1)
    agent_x = state.agent.position[1].astype(jnp.float32) / (W_f - 1)
    dir_oh = jax.nn.one_hot(state.agent.direction, 4)

    # Pocket info
    pocket_tile_norm = state.agent.pocket[0].astype(jnp.float32) / 12.0
    pocket_color_norm = state.agent.pocket[1].astype(jnp.float32) / 11.0
    pocket_empty = (state.agent.pocket[0] == 0).astype(jnp.float32)
    holding_green_ball = ((state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)).astype(jnp.float32)
    holding_blue_pyramid = ((state.agent.pocket[0] == PYRAMID) & (state.agent.pocket[1] == BLUE)).astype(jnp.float32)
    holding_anything = (state.agent.pocket[0] != 0).astype(jnp.float32)

    # Blue pyramid location
    blue_pyr_mask = (state.grid[:, :, 0] == PYRAMID) & (state.grid[:, :, 1] == BLUE)
    blue_pyr_count = jnp.sum(blue_pyr_mask).astype(jnp.float32)
    blue_pyr_y = jnp.sum(yy * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)
    blue_pyr_x = jnp.sum(xx * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)
    blue_pyr_norm_y = blue_pyr_y / (H_f - 1)
    blue_pyr_norm_x = blue_pyr_x / (W_f - 1)
    blue_pyr_exists = jnp.minimum(blue_pyr_count, 1.0)

    # Yellow hex location
    yellow_hex_mask = (state.grid[:, :, 0] == HEX) & (state.grid[:, :, 1] == YELLOW)
    yellow_hex_count = jnp.sum(yellow_hex_mask).astype(jnp.float32)
    yellow_hex_y = jnp.sum(yy * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)
    yellow_hex_x = jnp.sum(xx * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)
    yellow_hex_norm_y = yellow_hex_y / (H_f - 1)
    yellow_hex_norm_x = yellow_hex_x / (W_f - 1)
    yellow_hex_exists = jnp.minimum(yellow_hex_count, 1.0)

    # Green ball location (on the grid, if placed)
    green_ball_mask = (state.grid[:, :, 0] == BALL) & (state.grid[:, :, 1] == GREEN)
    green_ball_count = jnp.sum(green_ball_mask).astype(jnp.float32)
    green_ball_y = jnp.sum(yy * green_ball_mask).astype(jnp.float32) / jnp.maximum(green_ball_count, 1.0)
    green_ball_x = jnp.sum(xx * green_ball_mask).astype(jnp.float32) / jnp.maximum(green_ball_count, 1.0)
    green_ball_norm_y = green_ball_y / (H_f - 1)
    green_ball_norm_x = green_ball_x / (W_f - 1)
    green_ball_on_grid = jnp.minimum(green_ball_count, 1.0)

    # Distances (normalized)
    dist_to_pyr = (jnp.abs(state.agent.position[0].astype(jnp.float32) - blue_pyr_y) +
                   jnp.abs(state.agent.position[1].astype(jnp.float32) - blue_pyr_x)) / max_dist
    dist_to_hex = (jnp.abs(state.agent.position[0].astype(jnp.float32) - yellow_hex_y) +
                   jnp.abs(state.agent.position[1].astype(jnp.float32) - yellow_hex_x)) / max_dist
    dist_ball_to_hex = (jnp.abs(green_ball_y - yellow_hex_y) +
                        jnp.abs(green_ball_x - yellow_hex_x)) / max_dist

    # Relative vectors (normalized)
    rel_to_pyr_y = (blue_pyr_y - state.agent.position[0].astype(jnp.float32)) / (H_f - 1)
    rel_to_pyr_x = (blue_pyr_x - state.agent.position[1].astype(jnp.float32)) / (W_f - 1)
    rel_to_hex_y = (yellow_hex_y - state.agent.position[0].astype(jnp.float32)) / (H_f - 1)
    rel_to_hex_x = (yellow_hex_x - state.agent.position[1].astype(jnp.float32)) / (W_f - 1)
    rel_ball_to_hex_y = (yellow_hex_y - green_ball_y) / (H_f - 1)
    rel_ball_to_hex_x = (yellow_hex_x - green_ball_x) / (W_f - 1)

    # Front tile info
    dy = DIRECTIONS[state.agent.direction][0]
    dx = DIRECTIONS[state.agent.direction][1]
    front_y = jnp.clip(state.agent.position[0].astype(jnp.int32) + dy, 0, H - 1)
    front_x = jnp.clip(state.agent.position[1].astype(jnp.int32) + dx, 0, W - 1)
    front_tile_id = state.grid[front_y, front_x, 0].astype(jnp.float32) / 12.0
    front_tile_color = state.grid[front_y, front_x, 1].astype(jnp.float32) / 11.0
    front_is_blue_pyr = ((state.grid[front_y, front_x, 0] == PYRAMID) &
                          (state.grid[front_y, front_x, 1] == BLUE)).astype(jnp.float32)
    front_is_yellow_hex = ((state.grid[front_y, front_x, 0] == HEX) &
                            (state.grid[front_y, front_x, 1] == YELLOW)).astype(jnp.float32)
    front_is_floor = (state.grid[front_y, front_x, 0] == FLOOR).astype(jnp.float32)

    # Phase indicators
    # Phase 0: need to pick up blue pyramid (pyramid exists on grid, not holding green ball)
    phase_pickup = (blue_pyr_exists * (1.0 - holding_green_ball)).astype(jnp.float32)
    # Phase 1: holding green ball, need to place near hex
    phase_carry = holding_green_ball
    # Phase 2: success (green ball on grid near hex)
    dist_ball_to_hex_raw = (jnp.abs(green_ball_y - yellow_hex_y) +
                            jnp.abs(green_ball_x - yellow_hex_x))
    ball_near_hex = (green_ball_on_grid * (dist_ball_to_hex_raw <= 1.5).astype(jnp.float32))

    # Agent proximity to hex (useful for knowing when to putdown)
    dist_agent_to_hex_raw = (jnp.abs(state.agent.position[0].astype(jnp.float32) - yellow_hex_y) +
                             jnp.abs(state.agent.position[1].astype(jnp.float32) - yellow_hex_x))
    agent_adj_to_hex = (dist_agent_to_hex_raw <= 1.5).astype(jnp.float32)
    agent_near_hex = (dist_agent_to_hex_raw <= 2.5).astype(jnp.float32)

    # Ready to place: holding green ball AND adjacent to hex
    ready_to_place = holding_green_ball * agent_adj_to_hex

    # Front tile is floor (can putdown there)
    front_floor_near_hex_dist = (jnp.abs(front_y.astype(jnp.float32) - yellow_hex_y) +
                                  jnp.abs(front_x.astype(jnp.float32) - yellow_hex_x))
    front_floor_near_hex = ((state.grid[front_y, front_x, 0] == FLOOR) &
                             (front_floor_near_hex_dist <= 1.5)).astype(jnp.float32)

    # Step progress
    step_norm = state.step_num.astype(jnp.float32) / 255.0

    obs = jnp.array([
        agent_y, agent_x,                                        # 2
        dir_oh[0], dir_oh[1], dir_oh[2], dir_oh[3],             # 4
        pocket_tile_norm, pocket_color_norm,                     # 2
        pocket_empty, holding_green_ball, holding_blue_pyramid,  # 3
        holding_anything,                                        # 1
        blue_pyr_norm_y, blue_pyr_norm_x, blue_pyr_exists,      # 3
        yellow_hex_norm_y, yellow_hex_norm_x, yellow_hex_exists, # 3
        green_ball_norm_y, green_ball_norm_x, green_ball_on_grid,# 3
        rel_to_pyr_y, rel_to_pyr_x,                             # 2
        rel_to_hex_y, rel_to_hex_x,                             # 2
        rel_ball_to_hex_y, rel_ball_to_hex_x,                   # 2
        dist_to_pyr, dist_to_hex, dist_ball_to_hex,             # 3
        front_tile_id, front_tile_color,                         # 2
        front_is_blue_pyr, front_is_yellow_hex, front_is_floor,  # 3
        front_floor_near_hex,                                    # 1
        phase_pickup, phase_carry, ball_near_hex,                # 3
        agent_adj_to_hex, agent_near_hex, ready_to_place,        # 3
        step_norm,                                               # 1
    ], dtype=jnp.float32)

    return obs


def compute_reward(state, action, next_state):
    """
    Structurally different reward design to break the pickup/drop loop.
    
    Key insight: The agent is doing 9 pickups per episode because the potential-based
    shaping gives ~2.0 reward each time it picks up the pyramid (phase0->phase1 jump).
    
    New design:
    1. NO reward for pickup itself - only reward for NET progress toward goal
    2. Dense shaping based on the MINIMUM distance to completion (not phase-based potential)
    3. Large success bonus that dominates everything
    4. Explicit penalty structure that makes dropping the ball costly
    
    The key: reward is based on the CURRENT best path to completion,
    not on phase transitions that can be repeated.
    """
    H, W = state.grid.shape[:2]
    H_f = jnp.float32(H)
    W_f = jnp.float32(W)
    max_dist = H_f + W_f - 2.0

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    def get_state_features(s):
        """Extract key positions and states from a state."""
        yellow_hex_mask = (s.grid[:, :, 0] == HEX) & (s.grid[:, :, 1] == YELLOW)
        yellow_hex_count = jnp.sum(yellow_hex_mask).astype(jnp.float32)
        yellow_hex_y = jnp.sum(yy * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)
        yellow_hex_x = jnp.sum(xx * yellow_hex_mask).astype(jnp.float32) / jnp.maximum(yellow_hex_count, 1.0)

        blue_pyr_mask = (s.grid[:, :, 0] == PYRAMID) & (s.grid[:, :, 1] == BLUE)
        blue_pyr_count = jnp.sum(blue_pyr_mask).astype(jnp.float32)
        blue_pyr_y = jnp.sum(yy * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)
        blue_pyr_x = jnp.sum(xx * blue_pyr_mask).astype(jnp.float32) / jnp.maximum(blue_pyr_count, 1.0)

        green_ball_mask = (s.grid[:, :, 0] == BALL) & (s.grid[:, :, 1] == GREEN)
        green_ball_count = jnp.sum(green_ball_mask).astype(jnp.float32)
        green_ball_y = jnp.sum(yy * green_ball_mask).astype(jnp.float32) / jnp.maximum(green_ball_count, 1.0)
        green_ball_x = jnp.sum(xx * green_ball_mask).astype(jnp.float32) / jnp.maximum(green_ball_count, 1.0)

        holding_green = (s.agent.pocket[0] == BALL) & (s.agent.pocket[1] == GREEN)
        holding_blue_pyr = (s.agent.pocket[0] == PYRAMID) & (s.agent.pocket[1] == BLUE)

        return (yellow_hex_y, yellow_hex_x, yellow_hex_count,
                blue_pyr_y, blue_pyr_x, blue_pyr_count,
                green_ball_y, green_ball_x, green_ball_count,
                holding_green, holding_blue_pyr)

    (hex_y, hex_x, hex_count,
     pyr_y, pyr_x, pyr_count,
     ball_y, ball_x, ball_count,
     holding_green, holding_blue_pyr) = get_state_features(state)

    (next_hex_y, next_hex_x, next_hex_count,
     next_pyr_y, next_pyr_x, next_pyr_count,
     next_ball_y, next_ball_x, next_ball_count,
     next_holding_green, next_holding_blue_pyr) = get_state_features(next_state)

    agent_y = state.agent.position[0].astype(jnp.float32)
    agent_x = state.agent.position[1].astype(jnp.float32)
    next_agent_y = next_state.agent.position[0].astype(jnp.float32)
    next_agent_x = next_state.agent.position[1].astype(jnp.float32)

    # =========================================================================
    # SUCCESS CHECK
    # =========================================================================
    # Ball is on grid and near hex in next state
    next_dist_ball_to_hex = (jnp.abs(next_ball_y - next_hex_y) +
                              jnp.abs(next_ball_x - next_hex_x))
    ball_near_hex_next = (next_ball_count >= 1.0) & (next_dist_ball_to_hex <= 1.5)

    # Was holding green ball, now placed it (transition: holding -> not holding)
    was_holding_green = holding_green
    now_holding_green = next_holding_green
    just_placed = was_holding_green & (~now_holding_green)
    success = just_placed & ball_near_hex_next

    # Large success bonus
    success_reward = success.astype(jnp.float32) * 20.0

    # =========================================================================
    # PHASE-AWARE DENSE SHAPING (no phase transitions, just progress)
    # =========================================================================
    # The key insight: reward ONLY the relevant distance for the current phase
    # Phase 0 (pyramid exists, not holding green): reward approach to pyramid
    # Phase 1 (holding green ball): reward approach to hex
    # Phase 2 (ball on grid near hex): no shaping needed (success)

    # Current state distances
    dist_agent_to_pyr_curr = (jnp.abs(agent_y - pyr_y) + jnp.abs(agent_x - pyr_x))
    dist_agent_to_hex_curr = (jnp.abs(agent_y - hex_y) + jnp.abs(agent_x - hex_x))

    # Next state distances
    dist_agent_to_pyr_next = (jnp.abs(next_agent_y - pyr_y) + jnp.abs(next_agent_x - pyr_x))
    dist_agent_to_hex_next = (jnp.abs(next_agent_y - next_hex_y) + jnp.abs(next_agent_x - next_hex_x))

    # Phase 0 shaping: reward getting closer to pyramid (only when pyramid exists and not holding green)
    pyr_approach = (dist_agent_to_pyr_curr - dist_agent_to_pyr_next) / max_dist
    phase0_active = (pyr_count >= 1.0) & (~holding_green)
    phase0_shaping = pyr_approach * phase0_active.astype(jnp.float32) * 0.5

    # Phase 1 shaping: reward getting closer to hex (only when holding green ball)
    hex_approach = (dist_agent_to_hex_curr - dist_agent_to_hex_next) / max_dist
    phase1_shaping = hex_approach * holding_green.astype(jnp.float32) * 1.0

    # =========================================================================
    # PICKUP MILESTONE: fires ONCE when blue pyramid is first picked up
    # (pyramid disappears from grid, green ball appears in pocket)
    # This is naturally once-per-episode since pyramid disappears after pickup
    # =========================================================================
    # Transition: pyramid was on grid, now it's gone AND agent holds green ball
    pyr_disappeared = (pyr_count >= 1.0) & (next_pyr_count < 1.0)
    just_picked_up_pyr = pyr_disappeared & next_holding_green
    pickup_milestone = just_picked_up_pyr.astype(jnp.float32) * 3.0

    # =========================================================================
    # ANTI-FARMING PENALTY: penalize dropping the green ball NOT near the hex
    # This discourages the pickup/drop loop
    # =========================================================================
    # Agent was holding green ball, now dropped it, but NOT near hex
    just_dropped_green = was_holding_green & (~now_holding_green) & (~success)
    # If they dropped it, check where it landed
    next_dist_ball_to_hex_raw = (jnp.abs(next_ball_y - next_hex_y) +
                                  jnp.abs(next_ball_x - next_hex_x))
    dropped_far_from_hex = just_dropped_green & (next_dist_ball_to_hex_raw > 1.5)
    drop_penalty = dropped_far_from_hex.astype(jnp.float32) * (-2.0)

    total_reward = (success_reward +
                    phase0_shaping +
                    phase1_shaping +
                    pickup_milestone +
                    drop_penalty)

    return total_reward.astype(jnp.float32)
