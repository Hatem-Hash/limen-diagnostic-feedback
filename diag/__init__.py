"""Behavioural diagnostics add-on for LIMEN (term project).

Lives outside the LIMEN package and plugs in through LIMEN's own hooks:
  * diag.adapter   - XLand adapter that also records a behaviour rollout after training
  * diag.rollout   - the JAX recording rollout and its summary statistics
  * diag.diagnostics - deterministic rules: behaviour summary -> warnings
  * diag.prompts   - PromptBuilder subclass that adds the diagnostics section
  * diag.run       - runner wrapping LIMEN's run.py with an on/off switch
"""
