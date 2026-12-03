"""Did the warnings narrow where the LLM looked? Hard full, both versions (stored runs only, free).

For every child design: does its observation have a local grid view around the agent (offsets like
arange(-R, R+1), or comments/names saying local view/window/patch/neighbourhood), and did the LLM change
the observation at all relative to the parent (whitespace-normalised get_observation differs)?
Usage: LIMEN/.venv/Scripts/python.exe -X utf8 analysis/exploration_check.py
"""
import json, os, re
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LOCAL = re.compile(r"arange\(\s*-\s*\w+|local[_ ]?(grid|view|window|patch|neighbo)|egocentric|(view|window|patch)_?(r|radius|size)\b", re.I)


def obs(code):
    code = code or ""
    i = code.find("def get_observation")
    if i < 0:
        return ""
    j = code.find("\ndef ", i + 1)
    return code[i:j if j > 0 else None]


for arm in ("off", "on"):
    per = []
    changed = total = 0
    for k in range(10):
        d = os.path.join(ROOT, "runs", f"hard_full_{arm}_k{k}")
        tr = [json.loads(l) for l in open(os.path.join(d, "evolution_trace.jsonl"), encoding="utf-8")]
        n_local, first = 0, None
        for e in tr:
            o = obs(e.get("child_code"))
            if LOCAL.search(o):
                n_local += 1
                first = first or e["iteration"]
            po = obs(e.get("parent_code"))
            if o and po:
                total += 1
                changed += re.sub(r"\s+", "", o) != re.sub(r"\s+", "", po)
        best = obs(open(os.path.join(d, "best_interface.py"), encoding="utf-8", errors="replace").read())
        fr = json.load(open(os.path.join(d, "final_retrain.json")))["success_mean"]
        per.append((k, n_local, len(tr), first, bool(LOCAL.search(best)), 100 * fr))
    print(arm)
    for k, n, t, f, b, fr in per:
        print(f"  k{k}: local-view designs {n:2d}/{t}  first round {f}  best has one: {b}  retrain {fr:.1f}")
    print(f"  searches with any local view: {sum(n > 0 for _, n, *_ in per)}/10; best design has one: {sum(b for *_, b, _ in per)}/10")
    print(f"  children that changed the observation: {changed}/{total} ({100 * changed / total:.0f}%)")
