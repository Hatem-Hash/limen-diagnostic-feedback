"""Primary result, Hard full, original vs ours, at the final n.

Per version: final-retrain success of each search's best design (10 seeds), the planned one-sided
permutation test (all relabellings), Welch 80/90% intervals, and the exploratory "shape" measures:
share reaching 50% (Boschloo), mean among those, first round reaching 50% in the search
(restricted mean, never = 30), and best-so-far by round.

Usage: LIMEN/.venv/Scripts/python.exe analysis/primary_result.py
"""
import itertools
import json
import os
import random
import statistics as st

from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
KS = range(10)  # final n = 10 per version (k0-k9)
LEVEL = 50.0


def load(arm, k):
    d = os.path.join(ROOT, "runs", f"hard_full_{arm}_k{k}")
    final = 100 * json.load(open(os.path.join(d, "final_retrain.json")))["success_mean"]
    rounds = {}
    for line in open(os.path.join(d, "evolution_trace.jsonl")):
        r = json.loads(line)
        m = r.get("child_metrics") or {}
        if "success_rate" in m:
            rounds[r["iteration"]] = max(rounds.get(r["iteration"], 0), 100 * m["success_rate"])
    best, run = [], 0.0
    for i in range(1, 31):
        run = max(run, rounds.get(i, 0.0))
        best.append(run)
    first = next((i for i in range(1, 31) if best[i - 1] >= LEVEL), 30)
    return final, best, first


data = {arm: [load(arm, k) for k in KS] for arm in ("off", "on")}
fin = {a: [x[0] for x in data[a]] for a in data}
name = {"off": "original", "on": "ours"}

for a in ("off", "on"):
    v = fin[a]
    print(f"{name[a]:8s} n={len(v)} mean {st.mean(v):.1f} SD {st.stdev(v):.1f} median {st.median(v):.1f}  "
          f"sorted {sorted(round(x, 1) for x in v)}")
    print(f"{'':8s} per k: {[round(x, 1) for x in v]}")

d = st.mean(fin["on"]) - st.mean(fin["off"])
pool = fin["off"] + fin["on"]
n = len(fin["on"])
ge = sum(1 for idx in itertools.combinations(range(len(pool)), n)
         if st.mean([pool[i] for i in idx]) - st.mean([pool[i] for i in range(len(pool)) if i not in idx]) >= d - 1e-9)
tot = sum(1 for _ in itertools.combinations(range(len(pool)), n))
print(f"\ndifference ours - original: {d:+.1f} points; one-sided permutation p = {ge}/{tot} = {ge / tot:.3f}")
va, vb = st.variance(fin["on"]) / n, st.variance(fin["off"]) / n
se = (va + vb) ** 0.5
df = (va + vb) ** 2 / (va ** 2 / (n - 1) + vb ** 2 / (n - 1))
for c in (0.80, 0.90):
    t = stats.t.ppf(0.5 + c / 2, df)
    print(f"Welch two-sided {int(c * 100)}% interval: [{d - t * se:+.1f}, {d + t * se:+.1f}]")
pairs = [b - a for a, b in zip(fin["off"], fin["on"])]
print(f"paired (same seed k): ours ahead in {sum(p > 0 for p in pairs)} of {len(pairs)}; diffs {[round(p, 1) for p in pairs]}")

print(f"\nshape (level {LEVEL:.0f}%, fixed in advance):")
for a in ("off", "on"):
    v = fin[a]
    hi = [x for x in v if x >= LEVEL]
    random.seed(0)
    boots = sorted(st.mean(random.choices(hi, k=len(hi))) for _ in range(10000)) if len(hi) > 1 else [0]
    firsts = [x[2] for x in data[a]]
    print(f"{name[a]:8s} reached 50%: {len(hi)} of {len(v)}; mean among them {st.mean(hi):.1f} "
          f"(bootstrap 90% [{boots[500]:.1f}, {boots[9499]:.1f}]); mean among the rest "
          f"{st.mean([x for x in v if x < LEVEL]):.1f}; below 20%: {sum(x < 20 for x in v)}; "
          f"first round >= 50% in search (never = 30): mean {st.mean(firsts):.1f}")
tab = [[sum(x >= LEVEL for x in fin["on"]), sum(x < LEVEL for x in fin["on"])],
       [sum(x >= LEVEL for x in fin["off"]), sum(x < LEVEL for x in fin["off"])]]
print(f"Boschloo one-sided p (ours share > original share): {stats.boschloo_exact(tab, alternative='greater').pvalue:.3f}")

print("\nbest score in the search so far, mean over searches (in-search screening scores):")
for a in ("off", "on"):
    print(f"{name[a]:8s}", "  ".join(f"r{r}: {st.mean(x[1][r - 1] for x in data[a]):.0f}" for r in (5, 10, 15, 20, 25, 30)))
