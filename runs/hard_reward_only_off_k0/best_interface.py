"""
Best MDP Interface — evolved by LIMEN

Task:         Pick up the blue pyramid (transforms to green ball), place near yellow hex.
Success rate: 9%
Obs dim:      347
Generation:   1
Iteration:    30
Mode:         reward_only
"""

import jax
import jax.numpy as jnp

def compute_reward(state, action, next_state):
    # Tile and color constants
    PYRAMID = 5
    BALL = 3
    HEX = 11
    BLUE = 3
    GREEN = 2
    YELLOW = 5
    PUTDOWN = 4

    H = state.grid.shape[0]
    W = state.grid.shape[1]
    max_dist = jnp.float32(H + W)

    ys = jnp.arange(H)
    xs = jnp.arange(W)
    yy, xx = jnp.meshgrid(ys, xs, indexing='ij')

    # ---- Locate objects ----
    # Blue pyramid in CURRENT state (before action)
    bp_mask = (state.grid[:, :, 0] == PYRAMID) & (state.grid[:, :, 1] == BLUE)
    bp_count = jnp.sum(bp_mask).astype(jnp.float32)
    bp_y = jnp.sum(yy * bp_mask).astype(jnp.float32) / jnp.maximum(bp_count, 1.0)
    bp_x = jnp.sum(xx * bp_mask).astype(jnp.float32) / jnp.maximum(bp_count, 1.0)
    bp_exists = bp_count > 0.0

    # Yellow hex — stable across both states
    yh_mask_s = (state.grid[:, :, 0] == HEX) & (state.grid[:, :, 1] == YELLOW)
    yh_mask_ns = (next_state.grid[:, :, 0] == HEX) & (next_state.grid[:, :, 1] == YELLOW)
    yh_count_s = jnp.sum(yh_mask_s).astype(jnp.float32)
    yh_count_ns = jnp.sum(yh_mask_ns).astype(jnp.float32)
    yh_y_s = jnp.sum(yy * yh_mask_s).astype(jnp.float32) / jnp.maximum(yh_count_s, 1.0)
    yh_x_s = jnp.sum(xx * yh_mask_s).astype(jnp.float32) / jnp.maximum(yh_count_s, 1.0)
    yh_y_ns = jnp.sum(yy * yh_mask_ns).astype(jnp.float32) / jnp.maximum(yh_count_ns, 1.0)
    yh_x_ns = jnp.sum(xx * yh_mask_ns).astype(jnp.float32) / jnp.maximum(yh_count_ns, 1.0)
    # Prefer current state hex position; fallback to next state
    hex_y = jax.lax.select(yh_count_s > 0.0, yh_y_s, yh_y_ns)
    hex_x = jax.lax.select(yh_count_s > 0.0, yh_x_s, yh_x_ns)
    hex_exists = (yh_count_s > 0.0) | (yh_count_ns > 0.0)

    # ---- Agent positions ----
    ay_prev = state.agent.position[0].astype(jnp.float32)
    ax_prev = state.agent.position[1].astype(jnp.float32)
    ay_next = next_state.agent.position[0].astype(jnp.float32)
    ax_next = next_state.agent.position[1].astype(jnp.float32)

    # ---- Pocket states ----
    prev_holding_gb = (state.agent.pocket[0] == BALL) & (state.agent.pocket[1] == GREEN)
    next_holding_gb = (next_state.agent.pocket[0] == BALL) & (next_state.agent.pocket[1] == GREEN)
    prev_holding_bp = (state.agent.pocket[0] == PYRAMID) & (state.agent.pocket[1] == BLUE)
    next_holding_bp = (next_state.agent.pocket[0] == PYRAMID) & (next_state.agent.pocket[1] == BLUE)
    prev_pocket_empty = (state.agent.pocket[0] == 0)
    next_pocket_empty = (next_state.agent.pocket[0] == 0)
    prev_holding_any = ~prev_pocket_empty
    next_holding_any = ~next_pocket_empty

    # Combined: holding item for delivery (green ball OR blue pyramid)
    prev_holding_item = prev_holding_gb | prev_holding_bp
    next_holding_item = next_holding_gb | next_holding_bp

    # ---- Distances ----
    # Agent to blue pyramid
    d_agent_bp_prev = jnp.abs(ay_prev - bp_y) + jnp.abs(ax_prev - bp_x)
    d_agent_bp_next = jnp.abs(ay_next - bp_y) + jnp.abs(ax_next - bp_x)

    # Agent to hex
    d_agent_hex_prev = jnp.abs(ay_prev - hex_y) + jnp.abs(ax_prev - hex_x)
    d_agent_hex_next = jnp.abs(ay_next - hex_y) + jnp.abs(ax_next - hex_x)

    # ---- POTENTIAL-BASED REWARD (F = gamma * phi(s') - phi(s)) ----
    # phi(s) = task progress potential
    # Phase 0 (no item): phi = -dist_to_pyramid / max_dist  (in [−1, 0])
    # Phase 1 (holding item): phi = 1.0 − dist_to_hex / max_dist  (in [0, 1])
    # Phase 2 (placed near hex): phi = 2.0 (terminal bonus)

    # Green ball on grid in next state
    gb_mask_ns = (next_state.grid[:, :, 0] == BALL) & (next_state.grid[:, :, 1] == GREEN)
    gb_count_ns = jnp.sum(gb_mask_ns).astype(jnp.float32)
    gb_y_ns = jnp.sum(yy * gb_mask_ns).astype(jnp.float32) / jnp.maximum(gb_count_ns, 1.0)
    gb_x_ns = jnp.sum(xx * gb_mask_ns).astype(jnp.float32) / jnp.maximum(gb_count_ns, 1.0)
    d_ball_hex = jnp.abs(gb_y_ns - hex_y) + jnp.abs(gb_x_ns - hex_x)

    # Success: was holding green ball, now empty, green ball placed near hex
    placed_near_hex = (
        prev_holding_gb &
        next_pocket_empty &
        (gb_count_ns > 0.0) &
        (d_ball_hex <= 1.0)
    )

    # Potential function for current state
    def phi(holding_item_, holding_gb_, pocket_empty_, d_bp_, d_hex_, gb_count_, d_ball_hex_):
        # Phase 2: successfully placed
        p2 = jnp.float32(2.0)
        # Phase 1: holding item, navigate to hex
        p1 = 1.0 - d_hex_ / max_dist
        # Phase 0: not holding, navigate to pyramid
        p0 = -d_bp_ / max_dist

        # Determine which phase
        phase = jax.lax.select(holding_item_, p1, p0)
        # Override with p2 if placed
        placed_ = pocket_empty_ & (gb_count_ > 0.0) & (d_ball_hex_ <= 1.0)
        return jax.lax.select(placed_, p2, phase)

    # Green ball on grid in current state
    gb_mask_s = (state.grid[:, :, 0] == BALL) & (state.grid[:, :, 1] == GREEN)
    gb_count_s = jnp.sum(gb_mask_s).astype(jnp.float32)
    gb_y_s = jnp.sum(yy * gb_mask_s).astype(jnp.float32) / jnp.maximum(gb_count_s, 1.0)
    gb_x_s = jnp.sum(xx * gb_mask_s).astype(jnp.float32) / jnp.maximum(gb_count_s, 1.0)
    d_ball_hex_s = jnp.abs(gb_y_s - hex_y) + jnp.abs(gb_x_s - hex_x)

    phi_s = phi(prev_holding_item, prev_holding_gb, prev_pocket_empty,
                d_agent_bp_prev, d_agent_hex_prev, gb_count_s, d_ball_hex_s)
    phi_ns = phi(next_holding_item, next_holding_gb, next_pocket_empty,
                 d_agent_bp_next, d_agent_hex_next, gb_count_ns, d_ball_hex)

    # Potential-based shaping: F = phi(s') - phi(s) (gamma=1 for simplicity)
    shaping_reward = phi_ns - phi_s

    # ---- SPARSE MILESTONE REWARDS ----
    # Milestone 1: picked up the blue pyramid (transformed to green ball)
    pickup_reward = jax.lax.select(
        ~prev_holding_item & next_holding_item,
        jnp.float32(3.0),
        jnp.float32(0.0)
    )

    # Milestone 2: successfully placed near hex
    placement_reward = jax.lax.select(
        placed_near_hex,
        jnp.float32(10.0),
        jnp.float32(0.0)
    )

    # ---- PENALTY for wrong putdown (discourage dropping far from hex) ----
    wrong_putdown = (
        prev_holding_item &
        next_pocket_empty &
        (gb_count_ns > 0.0) &
        (d_ball_hex > 1.0)
    )
    wrong_putdown_penalty = jax.lax.select(
        wrong_putdown,
        jnp.float32(-3.0),
        jnp.float32(0.0)
    )

    # ---- DENSE SHAPING: approach pyramid when not holding ----
    approach_pyramid = jax.lax.select(
        bp_exists & ~prev_holding_any,
        (d_agent_bp_prev - d_agent_bp_next) * 0.5,
        jnp.float32(0.0)
    )

    # ---- DENSE SHAPING: approach hex when holding item ----
    approach_hex = jax.lax.select(
        hex_exists & prev_holding_item,
        (d_agent_hex_prev - d_agent_hex_next) * 0.5,
        jnp.float32(0.0)
    )

    # ---- BONUS: adjacent to hex while holding item ----
    adjacent_bonus = jax.lax.select(
        hex_exists & next_holding_item & (d_agent_hex_next <= 1.0),
        jnp.float32(0.5),
        jnp.float32(0.0)
    )

    total_reward = (
        shaping_reward * 2.0 +
        pickup_reward +
        placement_reward +
        wrong_putdown_penalty +
        approach_pyramid +
        approach_hex +
        adjacent_bonus
    )

    return total_reward.astype(jnp.float32)
