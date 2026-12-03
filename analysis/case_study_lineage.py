"""Lineage of each search's best design in ours (Hard full): for every step, the parent's in-search success, the
warnings shown to the LLM (v1 rules, at most 3) and the child's. Used to pick the paper's case study.

Usage: LIMEN/.venv/Scripts/python.exe -X utf8 analysis/case_study_lineage.py
"""
import json, os, sys, re
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from diag import diagnostics
def norm(c): return "\n".join(l.rstrip() for l in c.strip().splitlines())
for arm in ("on",):
  for k in range(10):
    d = os.path.join(ROOT, "runs", f"hard_full_{arm}_k{k}")
    tr = [json.loads(l) for l in open(os.path.join(d, "evolution_trace.jsonl"), encoding="utf-8")]
    best = norm(re.sub(r'^\s*"""[\s\S]*?"""', "", open(os.path.join(d, "best_interface.py"), encoding="utf-8").read(), count=1))
    fin = json.load(open(os.path.join(d, "final_retrain.json")))["success_mean"]
    by_child = {e["child_id"]: e for e in tr}
    b = [e for e in tr if e.get("child_code") and norm(e["child_code"]) == best]
    if not b:
        print(f"k{k}: best not matched"); continue
    e = b[0]; chain = []
    while e:
        chain.append(e); e = by_child.get(e.get("parent_id"))
    chain.reverse()
    print(f"\nours k{k}: final {100*fin:.1f}%  lineage length {len(chain)}")
    for e in chain:
        pm, cm = e.get("parent_metrics") or {}, e.get("child_metrics") or {}
        ws = [w.code for w in diagnostics.diagnose(pm["diag"], "full")] if pm.get("diag") and "recording_error" not in pm["diag"] else []
        cw = [w.code for w in diagnostics.diagnose(cm["diag"], "full")] if cm.get("diag") and "recording_error" not in cm["diag"] else []
        ps = pm.get("success_rate"); cs = cm.get("success_rate")
        print(f"  round {e['iteration']:2d}: parent {'-' if ps is None else f'{100*ps:4.0f}'}% shown {ws} -> child {'-' if cs is None else f'{100*cs:4.0f}'}% fires {cw}")
