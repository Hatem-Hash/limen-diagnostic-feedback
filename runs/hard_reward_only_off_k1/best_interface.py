"""
Best MDP Interface — evolved by LIMEN

Task:         Pick up the blue pyramid (transforms to green ball), place near yellow hex.
Success rate: 4%
Obs dim:      347
Generation:   2
Iteration:    30
Mode:         reward_only
"""

import jax
import jax.numpy as jnp

def compute_reward(state, action, next_state):
    PYRAMID = 5
    BALL = 3
    HEX = 11
    BLUE = 3
    GREEN = 2
    YELLOW = 5

    H = next_state.grid.shape[0]
    W = next_state.grid.shape[1]

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    agent_y = next_state.agent.position[0].astype(jnp.float32)
    agent_x = next_state.agent.position[1].astype(jnp.float32)
    prev_agent_y = state.agent.position[0].astype(jnp.float32)
    prev_agent_x = state.agent.position[1].astype(jnp.float32)

    # ---- Locate blue pyramid ----
    bp_mask_s = (state.grid[:, :, 0] == PYRAMID) & (state.grid[:, :, 1] == BLUE)
    bp_count_s = jnp.sum(bp_mask_s).astype(jnp.float32)
    bp_y_s = jnp.sum(yy * bp_mask_s).astype(jnp.float32) / jnp.maximum(bp_count_s, 1.0)
    bp_x_s = jnp.sum(xx * bp_mask_s).astype(jnp.float32) / jnp.maximum(bp_count_s, 1.0)

    bp_mask_ns = (next_state.grid[:, :, 0] == PYRAMID) & (next_state.grid[:, :, 1] == BLUE)
    bp_count_ns = jnp.sum(bp_mask_ns).astype(jnp.float32)
    bp_y_ns = jnp.sum(yy * bp_mask_ns).astype(jnp.float32) / jnp.maximum(bp_count_ns, 1.0)
    bp_x_ns = jnp.sum(xx * bp_mask_ns).astype(jnp.float32) / jnp.maximum(bp_count_ns, 1.0)

    pyr_y = jax.lax.select(bp_count_s > 0, bp_y_s, bp_y_ns)
    pyr_x = jax.lax.select(bp_count_s > 0, bp_x_s, bp_x_ns)

    # ---- Locate yellow hex ----
    yh_mask_s = (state.grid[:, :, 0] == HEX) & (state.grid[:, :, 1] == YELLOW)
    yh_count_s = jnp.sum(yh_mask_s).astype(jnp.float32)
    yh_y_s = jnp.sum(yy * yh_mask_s).astype(jnp.float32) / jnp.maximum(yh_count_s, 1.0)
    yh_x_s = jnp.sum(xx * yh_mask_s).astype(jnp.float32) / jnp.maximum(yh_count_s, 1.0)

    yh_mask_ns = (next_state.grid[:, :, 0] == HEX) & (next_state.grid[:, :, 1] == YELLOW)
    yh_count_ns = jnp.sum(yh_mask_ns).astype(jnp.float32)
    yh_y_ns = jnp.sum(yy * yh_mask_ns).astype(jnp.float32) / jnp.maximum(yh_count_ns, 1.0)
    yh_x_ns = jnp.sum(xx * yh_mask_ns).astype(jnp.float32) / jnp.maximum(yh_count_ns, 1.0)

    hex_y = jax.lax.select(yh_count_s > 0, yh_y_s, yh_y_ns)
    hex_x = jax.lax.select(yh_count_s > 0, yh_x_s, yh_x_ns)

    # ---- Pocket state ----
    holding_gb = (next_state.agent.pocket[0] == BALL) & (next_state.agent.pocket[1] == GREEN)
    holding_gb_f = holding_gb.astype(jnp.float32)

    prev_holding_gb = (state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)
    prev_holding_gb_f = prev_holding_gb.astype(jnp.float32)

    just_picked_up = (~prev_holding_gb) & holding_gb
    just_picked_up_f = just_picked_up.astype(jnp.float32)

    just_placed = prev_holding_gb & (~holding_gb)
    just_placed_f = just_placed.astype(jnp.float32)

    not_holding_f = (1.0 - holding_gb_f)

    # ---- Distances ----
    dist_pyr_prev = jnp.abs(prev_agent_y - pyr_y) + jnp.abs(prev_agent_x - pyr_x)
    dist_pyr_next = jnp.abs(agent_y - pyr_y) + jnp.abs(agent_x - pyr_x)

    dist_hex_prev = jnp.abs(prev_agent_y - hex_y) + jnp.abs(prev_agent_x - hex_x)
    dist_hex_next = jnp.abs(agent_y - hex_y) + jnp.abs(agent_x - hex_x)

    # ====================================================================
    # STRUCTURALLY DIFFERENT REWARD DESIGN
    # 
    # Key insight: Previous designs all used the same basic structure.
    # New approach: Use a PROGRESS SCORE that maps the entire task to [0,1]
    # and reward its increase. This provides a single unified gradient.
    #
    # Progress stages:
    # 0.0 - 0.33: Phase 1 (approach pyramid), linearly increasing
    # 0.33 - 0.66: Phase 2 (approach hex while holding), linearly increasing  
    # 0.66 - 1.0: Phase 3 (ball placed near hex), binary
    #
    # The agent gets rewarded proportionally to progress increase each step.
    # Large bonuses at phase transitions to overcome exploration barriers.
    # ====================================================================

    max_d = jnp.float32(H + W - 2)

    # Phase 1 sub-progress: how close to pyramid (0 to 1)
    # When agent is at pyramid: dist=0, progress=1.0
    # When at max dist: progress=0.0
    pyr_progress = jnp.maximum(0.0, 1.0 - dist_pyr_next / jnp.maximum(max_d, 1.0))

    # Phase 2 sub-progress: how close to hex while holding (0 to 1)
    hex_progress = jnp.maximum(0.0, 1.0 - dist_hex_next / jnp.maximum(max_d, 1.0))

    # Phase 3: ball placed near hex
    gb_mask_ns = (next_state.grid[:, :, 0] == BALL) & (next_state.grid[:, :, 1] == GREEN)
    gb_count_ns = jnp.sum(gb_mask_ns).astype(jnp.float32)
    gb_y_ns = jnp.sum(yy * gb_mask_ns).astype(jnp.float32) / jnp.maximum(gb_count_ns, 1.0)
    gb_x_ns = jnp.sum(xx * gb_mask_ns).astype(jnp.float32) / jnp.maximum(gb_count_ns, 1.0)

    dist_ball_to_hex = jnp.abs(gb_y_ns - hex_y) + jnp.abs(gb_x_ns - hex_x)
    placed_adj = (dist_ball_to_hex <= 1.0).astype(jnp.float32)
    placed_near = (dist_ball_to_hex <= 2.0).astype(jnp.float32)

    # Compute current total progress score
    # Phase 1 contributes up to 0.33 (not holding)
    # Phase 2 contributes 0.33-0.66 (holding, approaching hex)
    # Phase 3 contributes 0.66-1.0 (placed near hex)
    phase1_score = pyr_progress * 0.33 * not_holding_f
    phase2_score = (0.33 + hex_progress * 0.33) * holding_gb_f
    phase3_score = (0.66 + placed_near * 0.34) * just_placed_f  # only on placement step

    # The current progress is the maximum of applicable phases
    # When not holding: phase1 score
    # When holding: phase2 score (already includes the 0.33 offset)
    current_progress = jax.lax.select(
        holding_gb,
        phase2_score,
        phase1_score
    )

    # Previous progress for shaping
    pyr_progress_prev = jnp.maximum(0.0, 1.0 - dist_pyr_prev / jnp.maximum(max_d, 1.0))
    hex_progress_prev = jnp.maximum(0.0, 1.0 - dist_hex_prev / jnp.maximum(max_d, 1.0))

    phase1_score_prev = pyr_progress_prev * 0.33 * (1.0 - prev_holding_gb_f)
    phase2_score_prev = (0.33 + hex_progress_prev * 0.33) * prev_holding_gb_f

    prev_progress = jax.lax.select(
        prev_holding_gb,
        phase2_score_prev,
        phase1_score_prev
    )

    # Dense progress shaping reward
    progress_delta = (current_progress - prev_progress) * 10.0

    # ---- Large milestone bonuses ----
    # Pickup bonus: huge reward for picking up the pyramid
    pickup_bonus = just_picked_up_f * 10.0

    # Completion reward: place near hex
    completion_reward = just_placed_f * (
        placed_adj * 30.0 +
        (placed_near - placed_adj) * 20.0 +
        (1.0 - placed_near) * (-5.0)
    )

    # ---- Action-specific bonuses ----
    is_putdown = jax.lax.select(action == 4, jnp.float32(1.0), jnp.float32(0.0))
    is_pickup_action = jax.lax.select(action == 3, jnp.float32(1.0), jnp.float32(0.0))

    # Encourage PICKUP when facing pyramid
    DIRECTIONS = jnp.array([[-1, 0], [0, 1], [1, 0], [0, -1]])
    dy = DIRECTIONS[state.agent.direction][0].astype(jnp.float32)
    dx = DIRECTIONS[state.agent.direction][1].astype(jnp.float32)
    front_y = jnp.clip(prev_agent_y + dy, 0, H - 1).astype(jnp.int32)
    front_x = jnp.clip(prev_agent_x + dx, 0, W - 1).astype(jnp.int32)
    front_is_pyr = ((state.grid[front_y, front_x, 0] == PYRAMID) &
                    (state.grid[front_y, front_x, 1] == BLUE)).astype(jnp.float32)

    # Bonus for pickup action when facing blue pyramid
    pickup_action_bonus = is_pickup_action * front_is_pyr * (1.0 - prev_holding_gb_f) * 3.0

    # Encourage PUTDOWN when adjacent to hex while holding
    adj_to_hex_prev = (dist_hex_prev <= 2.0).astype(jnp.float32)
    putdown_bonus = is_putdown * prev_holding_gb_f * adj_to_hex_prev * 5.0

    # Penalty for dropping far from hex
    bad_drop = just_placed_f * (1.0 - placed_near) * (-5.0)

    # ---- Persistent proximity bonus when holding and near hex ----
    # Encourages the agent to stay near hex when holding (before putdown)
    near_hex_holding = holding_gb_f * jnp.maximum(0.0, 1.0 - dist_hex_next / 3.0) * 0.5

    # ---- Penalty for time wasted ----
    # Small step penalty to encourage efficiency
    step_penalty = -0.01

    total = (
        progress_delta
        + pickup_bonus
        + pickup_action_bonus
        + completion_reward
        + putdown_bonus
        + bad_drop
        + near_hex_holding
        + step_penalty
    )

    return total.astype(jnp.float32)
