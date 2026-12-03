"""Run-wide settings for the diagnostics add-on (set by diag.run or by test scripts)."""

import os

# Show the diagnostics section (and the fixed failure-mode block) in evolutionary prompts.
# False = baseline arm: behaviour is still recorded and stored, but never shown to the LLM.
SHOW_IN_PROMPT = False

# Episodes in the behaviour-recording rollout after each training run.
EPISODES = 50

# Offset added to the training seed for the recording rollout. LIMEN uses seed+99999 for its
# fitness episodes; a different offset keeps the recording independent of the fitness score.
SEED_OFFSET = 77777

# Trigger values, calibrated on the Hard known-answer pilot and FROZEN on 2026-10-22 (git tag rules-frozen);
# do not change them while the study runs.
THRESHOLDS = {
    "min_events": 5,              # events needed before judging how an event is rewarded
    "farming_pickups_per_ep": 3.0,
    "flood_ratio": 0.5,               # failed-episode ordinary-step net reward vs task payoff
    "slow_gap": 0.15,             # success(long horizon) - success(fitness horizon)
    "slow_min_success": 0.10,
    "degenerate_action_share": 0.5,   # any single non-forward action
    "degenerate_forward_share": 0.9,
    "near_random_entropy": 0.95,      # mean entropy / log(num_actions)
    "weak_nonzero_share": 0.01,
    "low_success": 0.05,
    "distractor_episode_share": 0.30,
    "max_warnings": 3,
}

# Where training runs when the adapter is "xminigrid_diag_remote" (run_experiment.py --gpu modal):
#   "modal" = the deployed worker (modal_app/worker.py); "local" = in this process (tests only).
GPU_EXECUTOR = "modal"
MODAL_APP = os.environ.get("LIMEN_MODAL_APP", "limen-diag-worker")  # set per search through LIMEN_MODAL_APP
MODAL_APP_L4 = "limen-diag-worker"  # L4-only worker
# L4 first: when MODAL_APP is another worker (the L4-then-A10 fallback), each call first waits this
# long for an L4 on MODAL_APP_L4, then is cancelled and sent to MODAL_APP. 0 = straight to MODAL_APP.
L4_FIRST_S = 10 * 60
EXPORT_PLATFORMS = ("cuda",)   # tests running the program locally use ("cpu", "cuda")
REMOTE_OUTAGE_WAIT_S = 2 * 3600  # keep retrying a Modal outage this long, then stop the search (resume later)
# Polling a Modal call (diag/adapter.py _spawn_and_poll, 10-29): one poll waits up to REMOTE_POLL_S; a poll hung
# past its deadline REMOTE_STUCK_POLLS times in a row exits with REMOTE_LOST_EXIT (run_batch.py resumes).
REMOTE_POLL_S = 240
REMOTE_POLL_GRACE_S = 90      # extra time a poll (or the spawn) may take before it counts as hung
REMOTE_STUCK_POLLS = 2
REMOTE_CALL_MAX_S = 50 * 60
REMOTE_LOST_EXIT = 75
MAX_CONSECUTIVE_LLM_ERRORS = 3   # this many failed LLM rounds in a row stops the search (diag/run_log.py)
