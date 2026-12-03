"""Build the pilot's known-answer interfaces for hard_rule_chain.

Every variant keeps the paper's observation for that task and swaps in a reward with one
deliberate, known flaw, so we know in advance which warning *should* fire.
good.py is the paper's evolved interface unchanged (no warning should fire once trained).

Usage (from workspace root): LIMEN/.venv/Scripts/python.exe pilot/make_interfaces.py
"""

import os

# Per task: (goal object as held/placed, target it must end up next to). Hard's goal object is the
# green ball the blue pyramid turns into when picked up.
TASKS = {
    "hard_rule_chain": ("(BALL, GREEN)", "(HEX, YELLOW)"),
}

COMMON = '''
def _events(state, next_state):
    H, W = state.grid.shape[:2]
    yy, xx = jnp.meshgrid(jnp.arange(H), jnp.arange(W), indexing='ij')
    gs = (state.grid[:, :, 0] == TARGET[0]) & (state.grid[:, :, 1] == TARGET[1])
    gs_y = jnp.sum(yy * gs) / jnp.maximum(jnp.sum(gs), 1)
    gs_x = jnp.sum(xx * gs) / jnp.maximum(jnp.sum(gs), 1)

    def placed(s):
        m = (s.grid[:, :, 0] == GOAL[0]) & (s.grid[:, :, 1] == GOAL[1])
        n = jnp.sum(m)
        y = jnp.sum(yy * m) / jnp.maximum(n, 1)
        x = jnp.sum(xx * m) / jnp.maximum(n, 1)
        return (n > 0) & (jnp.abs(y - gs_y) + jnp.abs(x - gs_x) <= 1.0)

    def holding_goal(s):
        return (s.agent.pocket[0] == GOAL[0]) & (s.agent.pocket[1] == GOAL[1])

    def holding_any(s):
        return s.agent.pocket[0] != 0

    return dict(
        success=(~placed(state)) & placed(next_state),
        pick_goal=(~holding_goal(state)) & holding_goal(next_state),
        pick_any=(~holding_any(state)) & holding_any(next_state),
        drop_any=holding_any(state) & (~holding_any(next_state)),
    )
'''

REWARDS = {
    # D7 expected: almost always zero, and the agent rarely succeeds at short budgets.
    "sparse": "    e = _events(state, next_state)\n"
              "    return jnp.where(e['success'], 1.0, 0.0)\n",
    # D3 expected: every pickup is paid and dropping is free, so pick-drop loops pay.
    "farm": "    e = _events(state, next_state)\n"
            "    return jnp.where(e['pick_goal'], 1.0, 0.0) + jnp.where(e['success'], 1.0, 0.0)\n",
    # D4 expected: failing games collect a per-step wage far above the task payoff.
    "flood": "    e = _events(state, next_state)\n"
             "    return 0.1 + jnp.where(e['success'], 1.0, 0.0)\n",
    # D8 expected: picking up any object pays, so distractors are as good as the goal object.
    "distractor": "    e = _events(state, next_state)\n"
                  "    return jnp.where(e['pick_any'], 1.0, 0.0) + jnp.where(e['success'], 1.0, 0.0)\n",
    # D2 expected: the goal pickup pays, but finishing the task pays nothing extra.
    "unpaid_success": "    e = _events(state, next_state)\n"
                      "    return jnp.where(e['pick_goal'], 1.0, 0.0)\n",
}

for task, (goal, target) in TASKS.items():
    src = open(f"LIMEN/examples/evolved_interfaces/{task}.py").read()
    obs_part = src[: src.index("def compute_reward")]
    out = os.path.join("pilot/interfaces", task)
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "good.py"), "w").write(src)
    header = f"\nGOAL = {goal}\nTARGET = {target}\n"
    for name, body in REWARDS.items():
        code = obs_part + header + COMMON + "\n\ndef compute_reward(state, action, next_state):\n" + body
        open(os.path.join(out, f"{name}.py"), "w").write(code)
    print("wrote", task, ["good"] + list(REWARDS))
