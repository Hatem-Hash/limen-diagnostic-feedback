"""Behavioural diagnostics add-on for LIMEN (term project).

Lives outside the LIMEN package and plugs in through LIMEN's own hooks:
  * diag.adapter   - XLand adapter that also records a behaviour rollout after training
  * diag.rollout   - the JAX recording rollout and its summary statistics
  * diag.diagnostics - deterministic rules: behaviour summary -> warnings
  * diag.prompts   - PromptBuilder subclass that adds the diagnostics section
  * diag.run_experiment - runner wrapping LIMEN's run.py with an on/off switch
  * diag.remote_train - the GPU path: the PC builds the training program, the GPU only trains it
  * diag.run_log  - our log of every prompt and every evaluation
  * diag.settings - the switch, the frozen thresholds and the GPU settings
"""
