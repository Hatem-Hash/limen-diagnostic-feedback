"""Load a design (LLM code) for a given mode exactly as LIMEN's evaluator does.

Mirrors `CascadeEvaluator._get_required_functions` and the per-mode overrides in
`CascadeEvaluator.evaluate` (limen/evaluator.py), so scripts outside the search (final retrain,
replay checks) treat reward-only and obs-only designs the same way the search did.
"""

from limen.interface import MDPInterface

REQUIRED = {"full": ["get_observation", "compute_reward"], "random": ["get_observation", "compute_reward"],
            "reward_only": ["compute_reward"], "obs_only": ["get_observation"], "default": []}


def load_interface(code, mode, adapter):
    iface = MDPInterface.from_code(code, required_functions=REQUIRED.get(mode, ["get_observation", "compute_reward"]))
    if mode == "reward_only":
        iface.get_observation = adapter.get_default_obs_fn()
    elif mode == "obs_only":
        iface.compute_reward = adapter.get_default_reward_fn()
    return iface
