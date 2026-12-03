"""H1 result: Hard reward-only, original vs ours, at its final n (3 + 3, k0-k2).

Same planned analysis as primary_result.py: final-retrain success of each search's best
design (10 seeds), one-sided permutation test over all C(6,3) = 20 relabellings (fixed sequence: tested
because H2 passed), Welch 80/90% intervals, same-seed pairs, the 50% shape, best-so-far by round.
Also data completeness: usable rounds and the best design's position among them (lost-round check).

Usage: LIMEN/.venv/Scripts/python.exe -X utf8 analysis/reward_only_result.py
"""
import itertools
import json
import os
import re
import statistics as st

from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
KS = range(3)
LEVEL = 50.0
NAME = {"off": "original", "on": "ours"}


def norm(code):
    return re.sub(r"\s+", "", code or "")


def load(arm, k):
    d = os.path.join(ROOT, "runs", f"hard_reward_only_{arm}_k{k}")
    fr = json.load(open(os.path.join(d, "final_retrain.json")))
    trace = sorted((json.loads(l) for l in open(os.path.join(d, "evolution_trace.jsonl"), encoding="utf-8")),
                   key=lambda r: r["iteration"])
    rounds = {}
    for r in trace:
        s = (r.get("child_metrics") or {}).get("success_rate")
        if s is not None:
            rounds[r["iteration"]] = max(rounds.get(r["iteration"], 0.0), 100 * s)
    best, run = [], 0.0
    for i in range(1, 31):
        run = max(run, rounds.get(i, 0.0))
        best.append(run)
    first = next((i for i in range(1, 31) if best[i - 1] >= LEVEL), 30)
    text = open(os.path.join(d, "best_interface.py"), encoding="utf-8").read()
    code = norm(re.sub(r'^\s*"""[\s\S]*?"""', "", text, count=1))
    m = [(n, r) for n, r in enumerate(trace, 1) if norm(r.get("child_code")) == code]
    pos, it = (max(m, key=lambda x: (x[1].get("child_metrics") or {}).get("success_rate") or 0)[0],
               None) if m else (None, None)
    if m:
        it = trace[pos - 1]["iteration"]
    return {"final": 100 * fr["success_mean"], "sd_seeds": 100 * fr.get("success_sd", 0), "best": best,
            "first": first, "usable": len({r["iteration"] for r in trace}), "best_pos": pos, "best_iter": it,
            "in_search_best": max(rounds.values()) if rounds else 0.0, "round1": rounds.get(1)}


data = {a: [load(a, k) for k in KS] for a in ("off", "on")}
fin = {a: [x["final"] for x in data[a]] for a in data}
out = {}
for a in ("off", "on"):
    v = fin[a]
    print(f"{NAME[a]:8s} n={len(v)} mean {st.mean(v):.1f} SD {st.stdev(v):.1f} per k {[round(x, 1) for x in v]}")
    print(f"{'':8s} seed SD per search {[round(x['sd_seeds'], 1) for x in data[a]]}; in-search best "
          f"{[round(x['in_search_best'], 1) for x in data[a]]}; round 1 {[x['round1'] for x in data[a]]}")
    print(f"{'':8s} usable rounds {[x['usable'] for x in data[a]]}; best design at usable position "
          f"{[x['best_pos'] for x in data[a]]} (iteration {[x['best_iter'] for x in data[a]]})")

d = st.mean(fin["on"]) - st.mean(fin["off"])
pool = fin["off"] + fin["on"]
n = len(fin["on"])
combos = list(itertools.combinations(range(len(pool)), n))
ge = sum(1 for idx in combos
         if st.mean([pool[i] for i in idx]) - st.mean([pool[i] for i in range(len(pool)) if i not in idx]) >= d - 1e-9)
p = ge / len(combos)
print(f"\ndifference ours - original: {d:+.1f} points; one-sided permutation p = {ge}/{len(combos)} = {p:.3f}")
out.update(diff=d, p=p, relabellings=len(combos))
va, vb = st.variance(fin["on"]) / n, st.variance(fin["off"]) / n
se = (va + vb) ** 0.5
if se > 0:
    df = (va + vb) ** 2 / (va ** 2 / (n - 1) + vb ** 2 / (n - 1))
    for c in (0.80, 0.90):
        t = stats.t.ppf(0.5 + c / 2, df)
        print(f"Welch two-sided {int(c * 100)}% interval: [{d - t * se:+.1f}, {d + t * se:+.1f}]")
        out[f"welch{int(c * 100)}"] = [d - t * se, d + t * se]
pairs = [b - a for a, b in zip(fin["off"], fin["on"])]
print(f"paired (same seed k): diffs {[round(x, 1) for x in pairs]}")
for a in ("off", "on"):
    print(f"{NAME[a]:8s} reached 50%: {sum(x >= LEVEL for x in fin[a])} of {len(fin[a])}; first round >= 50% in "
          f"search (never = 30): {[x['first'] for x in data[a]]}")
print("\nbest score in the search so far, mean over searches:")
for a in ("off", "on"):
    print(f"{NAME[a]:8s}", "  ".join(f"r{r}: {st.mean(x['best'][r - 1] for x in data[a]):.0f}" for r in (1, 5, 10, 15, 20, 25, 30)))
out["searches"] = data
os.makedirs(os.path.join(ROOT, "analysis", "results"), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, "analysis", "results", "reward_only_result.json"), "w"), indent=1)
