"""Deterministic rules: behaviour summary (metrics["diag"]) -> prompt text.

Every warning states what was measured and what it *suggests*; none names a definite cause,
and the LLM chooses the revision. Wording only mentions components the mode lets it change.
Thresholds live in diag.settings.THRESHOLDS (calibrated on the pilot and frozen before the searches).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from diag import settings

@dataclass
class Warning_:
    code: str
    title: str
    text: str


def _pct(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def _num(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.3g}"


def _count(x) -> str:
    """Event counts are integers for one seed but averages over the full-training seeds."""
    return str(int(x)) if float(x).is_integer() else f"{x:.1f}"


def _fix_hint(mode: str, reward_hint: str, obs_hint: str) -> str:
    if mode == "reward_only":
        return reward_hint
    return f"{reward_hint} {obs_hint}".strip()


def behaviour_summary(d: Dict[str, Any]) -> str:
    acts = d.get("action_share") or {}
    act_txt = ", ".join(f"{k} {v:.0%}" for k, v in sorted(acts.items(), key=lambda kv: -kv[1]))
    seeds = f", per training seed, averaged over {int(d['seeds'])} seeds" if d.get("seeds") else ""
    progress = (f"- Task progress: held the goal object in {_pct(d['funnel_held_goal_object'])} of episodes -> "
                f"in position to place it next to the target in {_pct(d['funnel_placing_position'])} "
                f"(for how often it succeeds, use the parent's success rate shown above).\n")
    return (
        f"Recorded {int(d['episodes'])} episodes of the trained agent (up to {int(d['horizon'])} steps each){seeds}:\n"
        + progress +
        f"- Per episode: {d['pickups_per_episode']:.1f} pickups ({d['target_pickups_per_episode']:.1f} of the goal object), "
        f"{d['drops_per_episode']:.1f} drops; picked up a distractor in {_pct(d['distractor_episode_share'])} and the target itself in {_pct(d.get('wrong_object_target_episode_share'))} of episodes.\n"
        f"- Actions: {act_txt}.\n"
        f"- Generated reward: non-zero on {_pct(d['reward_nonzero_share'])} of steps; mean on ordinary steps "
        f"{_num(d['reward_mean_other_step'])}, on goal-object pickups {_num(d['reward_mean_target_pickup'])}, "
        f"on the task-completing step {_num(d['reward_mean_success_step'])}; episode return "
        f"{_num(d['return_mean_success'])} when completed vs {_num(d['return_mean_fail'])} when not."
    )


def diagnose(d: Dict[str, Any], mode: str) -> List[Warning_]:
    """Return triggered warnings, most important first (capped by max_warnings)."""
    t = settings.THRESHOLDS
    out: List[Warning_] = []
    low = d["success_long"] < t["low_success"]
    other_med = d.get("reward_median_other_step")
    other_mean = d.get("reward_mean_other_step")

    # D2: a key event happens but the reward does not pay for it (semantic/API error?)
    if d["n_target_pickups"] >= t["min_events"] and d["reward_mean_target_pickup"] is not None \
            and other_med is not None and d["reward_mean_target_pickup"] <= other_med + 1e-6:
        out.append(Warning_("D2", "Reward does not respond to a key event",
            f"The agent picked up the goal object {_count(d['n_target_pickups'])} times, but the reward on those steps "
            f"({_num(d['reward_mean_target_pickup'])}) was no higher than on ordinary steps ({_num(other_med)}). "
            "A pickup condition in the reward may never be true, e.g. wrong tile/colour IDs, wrong state field, "
            "or a check on the wrong time step."))
    if d["n_successes"] >= t["min_events"] and d["reward_mean_success_step"] is not None \
            and other_mean is not None and d["reward_mean_success_step"] <= other_mean + 1e-6:
        out.append(Warning_("D2", "Reward does not respond to task completion",
            f"The task was completed {_count(d['n_successes'])} times, but the reward on the completing step "
            f"({_num(d['reward_mean_success_step'])}) was no higher than on ordinary steps ({_num(other_mean)})."))

    # D3: milestone farming (repeatable pickup/drop paid every time)
    paid_pickup = d.get("reward_mean_pickup") is not None and other_mean is not None \
        and d["reward_mean_pickup"] > other_mean + 1e-6
    if d["pickups_per_episode"] > t["farming_pickups_per_ep"] and paid_pickup:
        out.append(Warning_("D3", "Repeated pickup/drop loop",
            f"The agent picks objects up {d['pickups_per_episode']:.1f} times and drops them "
            f"{d['drops_per_episode']:.1f} times per episode, and pickups are rewarded "
            f"({_num(d['reward_mean_pickup'])} vs {_num(other_mean)} on ordinary steps). "
            "The bonus may be collectable repeatedly instead of once."))

    # D4: reward without progress (flooding): a failed episode earns, from ordinary steps alone,
    # a large share of what completing the task pays.
    rs, rf = d.get("return_mean_success"), d.get("return_mean_fail")
    net = d.get("fail_ordinary_net_reward")
    payoff = d.get("reward_mean_success_step") or d.get("reward_max_event_step")
    if rs is not None and rf is not None and d["n_successes"] >= t["min_events"] and rf >= rs:
        out.append(Warning_("D4", "Failing pays as much as succeeding",
            f"Episodes that failed earned {_num(rf)} reward on average vs {_num(rs)} for completed ones."))
    elif net is not None and payoff and payoff > 0 and net > t["flood_ratio"] * payoff:
        out.append(Warning_("D4", "Reward earned without task progress",
            f"A failed episode collects {_num(net)} net reward from ordinary steps (no pickup, placement or "
            f"completion), compared with {_num(payoff)} for the most rewarding task event. Per-step or "
            "holding bonuses may be worth more than finishing."))

    # D7: weak or absent signal
    nz = d.get("reward_nonzero_share")
    if low and nz is not None and (nz < t["weak_nonzero_share"] or (d.get("reward_step_std") or 0) < 1e-6):
        out.append(Warning_("D7", "Almost no learning signal",
            f"The generated reward was non-zero on only {_pct(nz)} of steps (step std {_num(d.get('reward_step_std'))}) "
            "and the task was almost never completed."))

    # D6: degenerate behaviour
    acts = d.get("action_share") or {}
    nonfwd = {k: v for k, v in acts.items() if k != "forward"}
    top = max(nonfwd.items(), key=lambda kv: kv[1]) if nonfwd else (None, 0.0)
    er = d.get("entropy_ratio")
    if top[1] > t["degenerate_action_share"] or acts.get("forward", 0) > t["degenerate_forward_share"]:
        name, val = (top if top[1] > t["degenerate_action_share"] else ("forward", acts.get("forward", 0)))
        out.append(Warning_("D6", "Repetitive behaviour",
            f"The agent chose '{name}' on {val:.0%} of steps. The reward may pay for this action pattern."))
    elif low and er is not None and er > t["near_random_entropy"]:
        out.append(Warning_("D6", "Policy stayed close to random",
            f"Action entropy after training is {er:.0%} of the maximum, so the agent did not settle on any behaviour. "
            + _fix_hint(mode, "The reward may not distinguish good from bad actions.",
                        "Or the observation may not expose what the agent needs to act on.")))

    # D5: solves it, but too slowly for the evaluation limit
    gap = d["success_long"] - d["success_short"]
    if d["success_long"] >= t["slow_min_success"] and gap >= t["slow_gap"]:
        out.append(Warning_("D5", "Completes the task, but too slowly",
            f"Given {int(d['horizon'])} steps the agent completes the task in {_pct(d['success_long'])} of episodes, "
            f"but only {_pct(d['success_short'])} within the {int(d['eval_max_steps'])}-step limit used for scoring. "
            "Efficiency, not ability, is limiting the score."))

    # D8: wrong objects (distractors, or the target itself instead of the goal object)
    if d["distractor_episode_share"] >= t["distractor_episode_share"]:
        out.append(Warning_("D8", "Distracted by other objects",
            f"The agent picked up an object that is neither the goal object nor the target in "
            f"{_pct(d['distractor_episode_share'])} of episodes."))
    if d.get("wrong_object_target_episode_share", 0) >= t["distractor_episode_share"]:
        out.append(Warning_("D8", "Picks up the target instead of the goal object",
            f"The agent picked up the target object (which must stay in place) in "
            f"{_pct(d['wrong_object_target_episode_share'])} of episodes."))

    return out[: t["max_warnings"]]


FAILURE_MODES_BLOCK = """\
## Common Failure Modes to Avoid (XLand-MiniGrid)
1. Reward flooding: per-step or "while holding" bonuses that can be collected without finishing the task.
2. Milestone farming: pickup/drop bonuses that can be collected again by dropping and re-picking.
3. Semantic errors: wrong tile/colour IDs, `grid[y, x]` order, or checking the wrong state; the code runs but the reward never fires.
4. Success needs PUTDOWN with the goal object next to the target; carrying it there is not enough.
5. Episodes are scored within a step limit, so a slow solution scores as a failure.
6. Shaping too small to matter next to other terms, or too large so it dominates completion."""


def failure_modes_block(mode: str) -> str:
    """The fixed list of common failure modes, the same in every prompt of our version."""
    return FAILURE_MODES_BLOCK


def render(metrics: Optional[Dict[str, Any]], mode: str) -> str:
    """Full prompt section for a parent: measured behaviour + triggered warnings + fixed block."""
    parts = []
    d = (metrics or {}).get("diag")
    if d and "recording_error" not in d:
        # Framing line; screening-only parents are marked.
        header = ("## Behaviour Diagnostics for Parent\n\n"
                  "The success rate above says how well this parent scored. This section describes "
                  "what its trained agent actually did, in separately recorded episodes.")
        if d.get("training_stage") == "screening":
            header += (
                " (This parent only had the short screening training, so part of what is described "
                "below may reflect limited training rather than the interface itself.)")
        parts.append(header + "\n\n" + behaviour_summary(d))
        warns = diagnose(d, mode)
        if warns:
            parts.append("Diagnosed issues (measured patterns; they suggest, not prove, a cause):\n" + "\n".join(
                f"- [{w.code}] {w.title}: {w.text}" for w in warns))
        # A measured problem takes precedence over LIMEN's random focus hint.
        parts.append("Where these measurements point to a specific problem, address that first.")
    parts.append(failure_modes_block(mode))
    return "\n\n".join(parts)
