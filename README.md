# Diagnostic feedback for LIMEN (XLand-MiniGrid, Hard task)

This is the code for the term paper. LIMEN is an evolutionary search in which an LLM writes the reward and observation code (a "design") for a reinforcement-learning agent. Our addition records how the trained agent behaves after every training run and, in our version, shows the LLM the measurements and the warnings they set off. Both versions record the same measurements, but only ours shows them.

## What is here

| Folder | Contents |
|---|---|
| `LIMEN/` | LIMEN at commit `cf0b44d` ([github.com/Lossfunk/LIMEN](https://github.com/Lossfunk/LIMEN)), unmodified |
| `diag/` | Our addition: the behaviour recording, the warnings (D2–D8), the prompt section, and the search runner (`run_experiment.py`) |
| `experiments/` | The task config (`hard_rule_chain.yaml`), the batch runner for the searches, and the final retrain |
| `modal_app/` | The Modal GPU worker the searches train on, and the calibration job |
| `bridge/` | A local server that answers LIMEN's LLM calls through Claude Code (a Claude subscription) |
| `pilot/` | The calibration: six designs with a known flaw, and the checks run before the searches |
| `analysis/` | The scripts behind every number and figure in the paper |
| `figures/` | The results figures (HTML, drawn from the output of `analysis/fig2_data.py`) |
| `smoke/` | Free checks at a tiny CPU budget |
| `env/` | Package versions, and the GPU worker's requirements |
| `runs/`, `pilot/results/` | The data: the 28 stored searches and the calibration results (see `DATA_README.md`) |

## How the code works

LIMEN's code is not changed. `diag/run_experiment.py` starts LIMEN's own `run.py` with two of its parts replaced by ours: the training adapter, which also records behaviour, and the prompt builder, which adds our section. The switch `--diagnostics on|off` decides whether the section is shown; everything else is the same in both versions.

**One round of a search** (30 rounds per search):

| Step | Where |
|---|---|
| LIMEN picks a parent design from its archive and builds the prompt | `LIMEN/limen/` |
| Ours only: the section with the parent's measurements and warnings is added to the prompt | `diag/prompts.py`, `diag/diagnostics.py` |
| The LLM writes the child design | LIMEN, through `bridge/claude_code_bridge.py` |
| The child is trained as in stock LIMEN, on a Modal GPU | `diag/adapter.py`, `diag/remote_train.py`, `modal_app/worker.py` |
| The trained agent plays 50 recorded games, and the measurements are stored with the design | `diag/rollout.py` |
| Every prompt and every evaluation is logged | `diag/run_log.py` |

**Where the paper's terms are in the code:**

| In the paper | In the code |
|---|---|
| The measurements | `summarize()` in `diag/rollout.py` |
| The warnings D2–D8 | `diagnose()` in `diag/diagnostics.py` |
| Their thresholds, frozen after the calibration | `THRESHOLDS` in `diag/settings.py` |
| Our section as the LLM saw it (Appendix B) | `render()` in `diag/diagnostics.py` |
| The section is always shown, unlike LIMEN's other feedback | `diag/prompts.py` |
| Search k uses seed 42 + k, and the order of the two versions alternates | `experiments/run_batch.py` |
| Budgets: 30 rounds, 3M steps for screening and 5M for full training | `experiments/hard_rule_chain.yaml` |
| The final retrain: 6M steps on seeds 1000–1009 | `experiments/final_retrain.py` |
| The six designs with a known flaw (calibration) | `pilot/interfaces/hard_rule_chain/` |
| The permutation test | `analysis/primary_result.py` |

## Setup

You need Python 3.10. The commands below are for Windows PowerShell and are run from this folder. On Linux or macOS, use `LIMEN/.venv/bin/python` in their place.

```powershell
pip install uv
uv python install 3.10
uv venv --python 3.10 LIMEN/.venv
uv pip install --python LIMEN/.venv/Scripts/python.exe -r requirements.txt
uv pip install --python LIMEN/.venv/Scripts/python.exe --no-deps -e LIMEN
$py = "LIMEN/.venv/Scripts/python.exe"
```

- **`requirements.txt`** pins every package at the versions of LIMEN's commit date, including jax 0.6.2, flax 0.10.7 and xminigrid 0.9.3. LIMEN itself doesn't pin them, and newer jax needs Python 3.12.
- **`Failed to import warp`:** this message may appear when the code starts. It comes from an optional brax backend and can be ignored.

## Data

The data are the stored searches, included here in `runs/` and `pilot/results/`; no external dataset is used. `DATA_README.md` describes every file.

## 1. Reproduce the paper's numbers and figures (free)

These scripts read the stored data only. They involve no training, no LLM and no GPU. Each one prints its results, and most also write a JSON file to `analysis/results/`.

| Command | What it gives | Where in the paper |
|---|---|---|
| `& $py -X utf8 analysis/primary_result.py` | Final-retrain success per version, the permutation test, the intervals, and the share of searches reaching 50% | Results: Main Outcomes, Where the Gain Comes From |
| `& $py -X utf8 analysis/reward_only_result.py` | The same for the reward-only searches (H1) | Results: Main Outcomes |
| `& $py -X utf8 analysis/secondary_results.py` | The test within stretches of runs, the speed test, crashes, child against parent, prompt length and tokens, lost rounds | Results; Methodology (deviations) |
| `& $py -X utf8 analysis/trust_measures.py --by-version` | How often the warned problems appear in each version, and the searches needed for a working design | Results: Where the Gain Comes From, How the LLM Used the Diagnoses |
| `& $py -X utf8 analysis/warning_examples.py` | Per warning, how often the problem was gone in the child, and one example each | Results: How the LLM Used the Diagnoses; Appendix D |
| `& $py -X utf8 analysis/case_study_lineage.py` | The line of designs that led to each search's best design | The case-study figure |
| `& $py -X utf8 analysis/k0_overfix.py` | The children of the warned design in search k0 | Discussion: When the Diagnoses Might Hurt; Appendix C |
| `& $py -X utf8 analysis/exploration_check.py` | How often the LLM gave the agent a local view of the grid | Discussion: Reward-Only Against the Full Interface |
| `& $py -X utf8 analysis/fig2_data.py` | The data for the results figures | Results figures |

To see the figures, run `fig2_data.py` first, then open `figures/fig_results_full.html`, `fig_results_full_qq.html` and `fig_results_reward.html` in a browser.

## 2. Check the pipeline (free, a few minutes on a CPU)

These checks train for only a few thousand steps, so every success rate is 0%. They confirm that the code runs and matches stock LIMEN; they say nothing about results.

| Command | What it checks |
|---|---|
| `& $py smoke/t1_diag_identity.py hard_rule_chain full` | Training through our recording adapter gives the same numbers as stock LIMEN |
| `& $py smoke/t5_remote_identity.py hard_rule_chain` | The GPU path gives the same numbers as training in one process. In this path the PC builds the training program and the worker trains it; here the worker runs locally. |
| `& $py smoke/t3_diag_stub_loop.py on` | Three rounds of a full search with a fake local LLM, including a crash and a resume. It prints how many prompts carried our section. |

## 3. Re-run the experiment (paid)

This needs a [Modal](https://modal.com) account for the GPUs (run `modal setup` once), and the Claude Code CLI (`claude`) signed in to a Claude subscription for the LLM (`claude-sonnet-4-6`). For scale, one search used about $1.35–1.6 of GPU time.

1. **Deploy the GPU workers.** They cost nothing while idle. The first one uses an L4; the second is the fallback that takes an A10 when no L4 is free.
   ```powershell
   LIMEN/.venv/Scripts/modal.exe deploy modal_app/worker.py
   $env:LIMEN_WORKER_APP = "limen-diag-worker-fb"; $env:LIMEN_WORKER_GPUS = "L4,A10"
   LIMEN/.venv/Scripts/modal.exe deploy modal_app/worker.py
   ```
2. **Start the LLM bridge** in its own terminal:
   ```powershell
   LIMEN/.venv/Scripts/python.exe bridge/claude_code_bridge.py --port 8765 --log bridge/logs/calls.jsonl
   ```
3. **Run the calibration.** It trains the six known-flaw designs and records which warnings fire.
   ```powershell
   LIMEN/.venv/Scripts/modal.exe run modal_app/pilot_gpu.py::pilot --task hard_rule_chain --seeds 1 --budget screening
   & $py pilot/freeze_tests.py
   ```
4. **Run the searches and their final retrains.** Both versions run for each k, and search k uses seed 42 + k. The results are written to `runs/`, in the same layout as the data. Rename the stored `runs/` folder first, as the batch skips searches that are already complete.
   ```powershell
   $env:LIMEN_MODAL_APP = "limen-diag-worker-fb"
   & $py experiments/run_batch.py --ks 0 1 2 3 4 5 6 7 8 9 --mode full
   & $py experiments/run_batch.py --ks 0 1 2 --mode reward_only
   ```

The LLM's output isn't seeded, so a re-run produces new designs, and its numbers will differ from the paper's in detail.
