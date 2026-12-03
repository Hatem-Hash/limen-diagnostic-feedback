"""One example per warning where it helped, in ours (Hard full), with the original as the "not told" baseline.

"Helped" = the warning was shown on the parent (v1 rules, at most 3, as the LLM saw them), the same rule no longer
fires on the child, and the child's in-search success is higher than the parent's. The example for each warning is
the case with the median gain among those, so it is typical rather than the best. For the original, the same count
is made for parents where the rule fired but was never shown.

Reads the stored runs only (free). Prints a summary and writes analysis/results/warning_examples.json.
Usage: LIMEN/.venv/Scripts/python.exe -X utf8 analysis/warning_examples.py
"""
import json
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from diag import diagnostics  # noqa: E402
import trust_measures as tm  # noqa: E402

KEY = re.compile(r"farm|loop|repeat|once|re-?pick|exploit|dominat|flood|holding|per.step|fail|distract|wrong|target|"
                 r"slow|step limit|sparse|signal|random|entropy|semantic|id", re.I)


def shown(d):
    if not d or "recording_error" in d:
        return []
    return [(w.code, w.text) for w in diagnostics.diagnose(d, "full")]


def comments(code):
    i = (code or "").find("def compute_reward")
    part = code[i:] if i >= 0 else (code or "")
    cs = [l.strip() for l in part.splitlines() if l.strip().startswith("#") and not set(l.strip()) <= set("#=- ")]
    return [c for c in cs if KEY.search(c)][:6]


rows = {"off": [], "on": []}
for arm in ("off", "on"):
    for k in range(10):
        d = os.path.join(ROOT, "runs", f"hard_full_{arm}_k{k}")
        for e in (json.loads(l) for l in open(os.path.join(d, "evolution_trace.jsonl"), encoding="utf-8")):
            pm, cm = e.get("parent_metrics") or {}, e.get("child_metrics") or {}
            if not pm.get("diag") or not tm.recordings(cm.get("diag")):
                continue
            rows[arm].append({"k": k, "it": e["iteration"], "ps": pm["success_rate"], "cs": cm["success_rate"],
                              "shown": shown(pm["diag"]), "child": sorted(tm.warning_codes(cm["diag"], "full")),
                              "pd": pm["diag"], "cd": cm["diag"], "ccode": e.get("child_code") or ""})

out = {}
for code in ("D2", "D3", "D4", "D5", "D6", "D7", "D8"):
    res = {}
    for arm in ("off", "on"):
        q = [r for r in rows[arm] if code in [c for c, _ in r["shown"]]]
        helped = [r for r in q if code not in r["child"] and r["cs"] > r["ps"]]
        res[arm] = {"pairs": len(q), "helped": len(helped)}
        if arm == "on" and helped:
            helped.sort(key=lambda r: r["cs"] - r["ps"])
            r = helped[len(helped) // 2]
            res["example"] = {"search": f"k{r['k']}", "round": r["it"], "parent": round(100 * r["ps"], 1),
                              "child": round(100 * r["cs"], 1), "other_warnings": [c for c, _ in r["shown"] if c != code],
                              "warning_text": dict(r["shown"])[code], "child_comments": comments(r["ccode"]),
                              "parent_measures": {k2: r["pd"].get(k2) for k2 in ("pickups_per_episode", "reward_mean_pickup",
                                                  "return_mean_success", "return_mean_fail", "distractor_episode_share",
                                                  "wrong_object_target_episode_share", "success_long", "success_short",
                                                  "reward_nonzero_share", "entropy_ratio")},
                              "child_measures": {k2: r["cd"].get(k2) for k2 in ("pickups_per_episode", "reward_mean_pickup",
                                                 "return_mean_success", "return_mean_fail", "distractor_episode_share",
                                                 "wrong_object_target_episode_share", "success_long", "success_short",
                                                 "reward_nonzero_share", "entropy_ratio")}}
    out[code] = res
    on, off = res["on"], res["off"]
    pct = lambda h, n: f"{h}/{n} ({100 * h / n:.0f}%)" if n else "0/0"
    print(f"{code}: ours helped {pct(on['helped'], on['pairs'])} | original (rule fired, not shown) {pct(off['helped'], off['pairs'])}")
    if "example" in res:
        x = res["example"]
        print(f"   example ours {x['search']} round {x['round']}: {x['parent']}% -> {x['child']}%  other warnings {x['other_warnings']}")
        print("   comments:", x["child_comments"][:4])

os.makedirs(os.path.join(ROOT, "analysis", "results"), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, "analysis", "results", "warning_examples.json"), "w"), indent=1, default=str)
