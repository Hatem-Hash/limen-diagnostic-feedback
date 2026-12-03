"""Data for the results figures: per-search final-retrain success and best-so-far by round.

(a) final-retrain success of each search's best design (10 seeds), Hard full k0-k9 and reward-only k0-k2.
(b) best in-search (short-training screening) success so far by round, Hard full, per search and mean.
    The QQ variant of Fig. 2(b) plots the two versions' mean curves against each other (one point per round).
Writes analysis/results/fig2_data.json and figures/fig2_data.js (read by figures/fig_results_*.html).

Usage: LIMEN/.venv/Scripts/python.exe -X utf8 analysis/fig2_data.py
"""
import json
import os
import statistics as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def load(task, arm, k):
    d = os.path.join(ROOT, "runs", f"hard_{task}_{arm}_k{k}")
    final = 100 * json.load(open(os.path.join(d, "final_retrain.json")))["success_mean"]
    rounds = {}
    for line in open(os.path.join(d, "evolution_trace.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        s = (r.get("child_metrics") or {}).get("success_rate")
        if s is not None:
            rounds[r["iteration"]] = max(rounds.get(r["iteration"], 0.0), 100 * s)
    best, run = [], 0.0
    for i in range(1, 31):
        run = max(run, rounds.get(i, 0.0))
        best.append(round(run, 2))
    return {"k": k, "final": round(final, 2), "best": best}


out = {}
for task, n in (("full", 10), ("reward_only", 3)):
    out[task] = {}
    for arm in ("off", "on"):
        s = [load(task, arm, k) for k in range(n)]
        out[task][arm] = {"searches": s,
                          "mean_final": round(st.mean(x["final"] for x in s), 2),
                          "mean_best": [round(st.mean(x["best"][i] for x in s), 2) for i in range(30)]}
        print(task, arm, "finals", [x["final"] for x in s], "mean", out[task][arm]["mean_final"],
              "mean best r5/r30", out[task][arm]["mean_best"][4], out[task][arm]["mean_best"][29])

os.makedirs(os.path.join(ROOT, "analysis", "results"), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, "analysis", "results", "fig2_data.json"), "w"), indent=1)
with open(os.path.join(ROOT, "figures", "fig2_data.js"), "w") as f:
    f.write("window.FIG2 = " + json.dumps(out) + ";\n")
