"""Secondary and process outcomes, Hard full, original vs ours, at the final n.

Free: reads stored search data only. Hard full k0-k9 of both versions.
Reward-only is read by reward_only_result.py.

Computes, per version (and per search where the search is the unit):
  - data completeness: usable rounds (designs in LIMEN's trace), rounds lost and their cause (from LIMEN's log);
  - speed: first round whose best-so-far in-search score reaches 50% (never = 30), one-sided permutation test
    over all relabellings (ours earlier);
  - round-1 success (same prompt in both versions: a sanity check);
  - within-period check of H2: the planned permutation test with labels swapped only inside periods
    (k0: old path; k1-k3: one GPU call per design, L4; k4-k9: L4 first with A10 fallback);
  - sensitivity to lost rounds: position of each search's best design among its usable designs;
  - crash rate, screening pass rate, child beats parent (pooled and as a per-search mean);
  - LLM calls, tokens and prompt characters per search; our section's share of the prompt;
  - children of good parents (>= 50%) with / without a warning, by search (how many lineages carry it);
  - versions: model, thresholds, feedback version, final-retrain GPU.

Usage: LIMEN/.venv/Scripts/python.exe -X utf8 analysis/secondary_results.py
Writes analysis/results/secondary_results.json and prints a summary.
"""
import itertools
import json
import os
import re
import statistics as st
import sys
from collections import Counter
from types import SimpleNamespace

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from analysis import trust_measures as tm  # noqa: E402
from diag import diagnostics  # noqa: E402

KS = range(10)
ARMS = ("off", "on")
NAME = {"off": "original", "on": "ours"}
LEVEL = 50.0
PERIODS = [(0,), (1, 2, 3), (4, 5, 6, 7, 8, 9)]
DIAG_HEAD = "## Behaviour Diagnostics for Parent"
FIXED_BLOCK = diagnostics.failure_modes_block("full")


def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def norm(code):
    return re.sub(r"\s+", "", code or "")


def lost_causes(rd):
    """ERROR lines in LIMEN's log that cost a design (Worker-failed lines follow the LLM errors, so skipped)."""
    c = Counter()
    p = os.path.join(rd, "evolution_errors.log")  # the ERROR lines of LIMEN's log
    if not os.path.exists(p):
        return c
    for line in open(p, encoding="utf-8", errors="replace"):
        if " ERROR " not in line or "Worker failed" in line or "Unclosed connection" in line:
            continue
        if "Short training failed" in line:
            if "circular import" in line or "tensorflow_probability" in line:
                c["PC import error at screening"] += 1
            else:
                c["GPU call error at screening"] += 1
        elif "limen.llm_client" in line:
            c["LLM error"] += 1
        else:
            c["other: " + line.split(" ERROR ", 1)[1][:60].strip()] += 1
    return c


def section_share(prompt):
    i_fb = prompt.find(FIXED_BLOCK[:80])
    if i_fb < 0:
        return None
    i_d = prompt.find(DIAG_HEAD)
    start = i_d if 0 <= i_d < i_fb else i_fb
    return (i_fb + len(FIXED_BLOCK) - start), len(prompt)


def search(arm, k, args):
    rd = os.path.join(ROOT, "runs", f"hard_full_{arm}_k{k}")
    trace = sorted(jl(os.path.join(rd, "evolution_trace.jsonl")), key=lambda r: r["iteration"])
    log = jl(os.path.join(rd, "our_log.jsonl"))
    fr = json.load(open(os.path.join(rd, "final_retrain.json")))
    ev = [x for x in log if x["event"] == "eval"]
    llm = [x for x in log if x["event"] == "llm"]
    starts = [x for x in log if x["event"] == "start"]

    its = [r["iteration"] for r in trace]
    rounds = {}
    for r in trace:
        s = (r.get("child_metrics") or {}).get("success_rate")
        if s is not None:
            rounds[r["iteration"]] = max(rounds.get(r["iteration"], 0.0), 100 * s)
    best_so_far, run = [], 0.0
    for i in range(1, 31):
        run = max(run, rounds.get(i, 0.0))
        best_so_far.append(run)
    first50 = next((i for i in range(1, 31) if best_so_far[i - 1] >= LEVEL), 30)

    # Best design's position among usable designs (matched by code; LIMEN's best_interface.py).
    # The saved file starts with a docstring header (task, success, iteration of saving); strip it first.
    best_text = open(os.path.join(rd, "best_interface.py"), encoding="utf-8").read()
    best_code = norm(re.sub(r'^\s*"""[\s\S]*?"""', "", best_text, count=1))
    matches = [(n, r) for n, r in enumerate(trace, 1) if norm(r.get("child_code")) == best_code]
    if matches:
        pos, rec = max(matches, key=lambda m: (m[1].get("child_metrics") or {}).get("success_rate") or 0)
        best_iter = rec["iteration"]
    else:
        pos = best_iter = None

    stages = Counter(x.get("stage") for x in ev)
    lost_pipeline = sum(1 for x in ev if x.get("stage") == "short_train" and x.get("success_rate") is None)
    pairs_cp = [(r["parent_metrics"]["success_rate"], r["child_metrics"]["success_rate"]) for r in trace
                if (r.get("parent_metrics") or {}).get("success_rate") is not None
                and (r.get("child_metrics") or {}).get("success_rate") is not None]

    shares = [section_share(x.get("prompt_user") or "") for x in llm if x.get("showed_diagnostics")
              or x.get("showed_failure_list")]
    shares = [s for s in shares if s]

    tmm = tm.search_measures(rd, args)
    good = [p for p in tmm["pairs"] if p["parent_success"] is not None and p["parent_success"] >= 0.5
            and p["child_success"] is not None]
    gw = [p["child_success"] - p["parent_success"] for p in good if p["parent_codes"]]
    gn = [p["child_success"] - p["parent_success"] for p in good if not p["parent_codes"]]

    return {
        "k": k, "final": 100 * fr["success_mean"], "final_gpu": fr.get("gpu"),
        "usable_rounds": len(set(its)), "missing_rounds": [i for i in range(1, 31) if i not in set(its)],
        "lost_causes": dict(lost_causes(rd)), "lost_pipeline_evals": lost_pipeline,
        "first50": first50, "best_by_round": best_so_far, "round1": rounds.get(1),
        "best_pos": pos, "best_iter": best_iter,
        "designs_written": len(ev), "crashed": stages.get("crashed", 0),
        "screen_pass": stages.get("full_train", 0), "screen_reject": stages.get("short_train_rejected", 0),
        "child_beats_parent": [c > p for p, c in pairs_cp],
        "llm_calls": len(llm), "crash_repairs": sum(bool(x.get("is_crash_repair")) for x in llm),
        "tok_in": sum(x.get("input_tokens") or 0 for x in llm), "tok_out": sum(x.get("output_tokens") or 0 for x in llm),
        "prompt_chars": [x.get("prompt_chars") for x in llm if x.get("prompt_chars")],
        "section_chars": [a for a, _ in shares], "section_share": [a / b for a, b in shares],
        "calls_with_diag": sum(bool(x.get("showed_diagnostics")) for x in llm),
        "good_parent_warned": gw, "good_parent_clean": gn,
        "models": sorted({x.get("model") for x in llm}),
        "thresholds": [json.dumps(s.get("thresholds"), sort_keys=True) for s in starts],
        "feedback": sorted({str(s.get("feedback")) for s in starts}),
        "shown": sorted({str(s.get("diagnostics_shown")) for s in starts}),
    }


def perm_p(a, b, stat, strata=None):
    """One-sided: share of relabellings with stat >= observed. a = original, b = ours (lists indexed by k)."""
    obs = stat(a, b)
    if strata is None:
        strata = [tuple(range(len(a)))]
    per = []
    for s in strata:
        pool = [a[k] for k in s] + [b[k] for k in s]
        per.append([(tuple(pool[i] for i in idx), tuple(pool[i] for i in range(len(pool)) if i not in idx))
                    for idx in itertools.combinations(range(len(pool)), len(s))])
    ge = tot = 0
    for combo in itertools.product(*per):
        bb = [x for ours, _ in combo for x in ours]
        aa = [x for _, orig in combo for x in orig]
        tot += 1
        ge += stat(aa, bb) >= obs - 1e-9
    return obs, ge, tot


def main():
    args = SimpleNamespace(in_usd=3.0, out_usd=15.0)
    S = {arm: [search(arm, k, args) for k in KS] for arm in ARMS}
    out = {"searches": S, "summary": {}}
    fin = {a: [s["final"] for s in S[a]] for a in ARMS}
    f50 = {a: [s["first50"] for s in S[a]] for a in ARMS}

    obs, ge, tot = perm_p(f50["off"], f50["on"], lambda a, b: st.mean(a) - st.mean(b))
    out["summary"]["speed_first50"] = {"original_mean": st.mean(f50["off"]), "ours_mean": st.mean(f50["on"]),
                                       "earlier_by": obs, "p_one_sided": ge / tot, "relabellings": tot}
    obs, ge, tot = perm_p(fin["off"], fin["on"], lambda a, b: st.mean(b) - st.mean(a), strata=PERIODS)
    out["summary"]["h2_within_periods"] = {"gain": obs, "p_one_sided": ge / tot, "relabellings": tot,
                                           "periods": [list(p) for p in PERIODS]}

    for a in ARMS:
        s = S[a]
        cbp = [x for q in s for x in q["child_beats_parent"]]
        gw = [x for q in s for x in q["good_parent_warned"]]
        gn = [x for q in s for x in q["good_parent_clean"]]
        trained = sum(q["screen_pass"] + q["screen_reject"] for q in s)
        out["summary"][NAME[a]] = {
            "usable_rounds_total": sum(q["usable_rounds"] for q in s),
            "rounds_lost": sum(30 - q["usable_rounds"] for q in s),
            "lost_causes": dict(sum((Counter(q["lost_causes"]) for q in s), Counter())),
            "round1_mean": st.mean([q["round1"] for q in s if q["round1"] is not None]),
            "best_pos_max": max(q["best_pos"] or 0 for q in s),
            "best_pos": [q["best_pos"] for q in s], "best_iter": [q["best_iter"] for q in s],
            "best_iter_mean": st.mean([q["best_iter"] for q in s if q["best_iter"]]),
            "designs_written": sum(q["designs_written"] for q in s),
            "crash_rate": sum(q["crashed"] for q in s) / sum(q["designs_written"] for q in s),
            "crashed": sum(q["crashed"] for q in s),
            "screen_pass_rate": sum(q["screen_pass"] for q in s) / trained, "screened": trained,
            "child_beats_parent_pooled": sum(cbp) / len(cbp), "child_parent_pairs": len(cbp),
            "child_beats_parent_search_mean": st.mean([sum(q["child_beats_parent"]) / len(q["child_beats_parent"])
                                                       for q in s if q["child_beats_parent"]]),
            "llm_calls_per_search": st.mean([q["llm_calls"] for q in s]),
            "tok_in_per_search_M": st.mean([q["tok_in"] for q in s]) / 1e6,
            "tok_out_per_search_M": st.mean([q["tok_out"] for q in s]) / 1e6,
            "prompt_chars_mean": st.mean([x for q in s for x in q["prompt_chars"]]),
            "section_chars_mean": st.mean([x for q in s for x in q["section_chars"]]) if any(q["section_chars"] for q in s) else None,
            "section_share_mean": st.mean([x for q in s for x in q["section_share"]]) if any(q["section_share"] for q in s) else None,
            "calls_with_diagnostics": sum(q["calls_with_diag"] for q in s),
            "good_parent_warned": {"pairs": len(gw), "mean_change": st.mean(gw) if gw else None,
                                   "searches": sum(1 for q in s if q["good_parent_warned"]),
                                   "pairs_by_search": {q["k"]: len(q["good_parent_warned"]) for q in s if q["good_parent_warned"]},
                                   "search_mean_of_means": st.mean([st.mean(q["good_parent_warned"]) for q in s if q["good_parent_warned"]]) if gw else None},
            "good_parent_clean": {"pairs": len(gn), "mean_change": st.mean(gn) if gn else None,
                                  "searches": sum(1 for q in s if q["good_parent_clean"]),
                                  "pairs_by_search": {q["k"]: len(q["good_parent_clean"]) for q in s if q["good_parent_clean"]},
                                  "search_mean_of_means": st.mean([st.mean(q["good_parent_clean"]) for q in s if q["good_parent_clean"]]) if gn else None},
            "models": sorted({m for q in s for m in q["models"]}),
            "threshold_sets": len({t for q in s for t in q["thresholds"]}),
            "feedback": sorted({f for q in s for f in q["feedback"]}),
            "final_gpu": dict(Counter(str(q["final_gpu"]) for q in s)),
        }
    out["summary"]["threshold_sets_all"] = len({t for a in ARMS for q in S[a] for t in q["thresholds"]})

    os.makedirs(os.path.join(ROOT, "analysis", "results"), exist_ok=True)
    path = os.path.join(ROOT, "analysis", "results", "secondary_results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["summary"], indent=1))
    for a in ARMS:
        print(NAME[a], "per k: usable", [q["usable_rounds"] for q in S[a]], "first50", f50[a],
              "round1", [q["round1"] for q in S[a]])
    print("saved", path)


if __name__ == "__main__":
    main()
