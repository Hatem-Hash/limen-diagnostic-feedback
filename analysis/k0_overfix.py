"""Ours k0 (Hard full): what the children of the D4-warned parent did (Discussion B, Appendix C).

For every round whose parent was shown D4 (v1 rules, as the LLM saw them): parent and child success (in-search),
the share of steps with non-zero generated reward, and the child's net reward from ordinary steps in a failed game.
Stored runs only (free). Usage: LIMEN/.venv/Scripts/python.exe -X utf8 analysis/k0_overfix.py
"""
import json, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from diag import diagnostics  # noqa: E402

d = os.path.join(ROOT, "runs", "hard_full_on_k0")
tr = [json.loads(l) for l in open(os.path.join(d, "evolution_trace.jsonl"), encoding="utf-8")]
best = max((e for e in tr if (e.get("child_metrics") or {}).get("success_rate") is not None),
           key=lambda e: (e["child_metrics"]["success_rate"], -e["iteration"]))
print("best design: round", best["iteration"], "in-search", best["child_metrics"]["success_rate"])
rows = []
for e in tr:
    pm, cm = e.get("parent_metrics") or {}, e.get("child_metrics") or {}
    pdg = pm.get("diag")
    if not pdg or "recording_error" in pdg:
        continue
    codes = [w.code for w in diagnostics.diagnose(pdg, "full")]
    if "D4" not in codes:
        continue
    cd = cm.get("diag") or {}
    rows.append((e["iteration"], e["parent_id"][:8], codes, pm.get("success_rate"), cm.get("success_rate"),
                 pdg.get("reward_nonzero_share"), cd.get("reward_nonzero_share"), cd.get("return_mean_fail")))
for r in rows:
    it, pid, codes, ps, cs, pn, cn, cf = r
    f = lambda x, m=100: "-" if x is None else f"{m * x:.0f}"
    print(f"round {it:2d} parent {pid} warnings {codes} success {f(ps)} -> {f(cs)}  nonzero {f(pn)}% -> {f(cn)}%  "
          f"child fail-return {'-' if cf is None else round(cf, 2)}")
drops = [(pn - cn) for _, _, _, _, _, pn, cn, _ in rows if pn is not None and cn is not None]
print("children:", len(rows), " with drop >= 0.70:", sum(x >= 0.70 for x in drops), " drops:", sorted(round(x, 2) for x in drops))
