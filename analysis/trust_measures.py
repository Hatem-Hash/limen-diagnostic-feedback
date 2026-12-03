"""Trust measures from stored search data. Free: reads files only.

Blind by default: searches of both versions are pooled and no output names a search or a
version. `--by-version` splits by version; use it only once the final number of searches is reached.

Measures:
  P1 honest objective
    M1 reward-task agreement: a design "pays for failing" if, over its recorded episodes, the mean
       undiscounted episode return of failed episodes >= that of completed ones. Eligible only with
       >= 5 completed and >= 5 failed episodes (settings min_events). Episode-weighted over seeds.
       Specification-level: it asks how the written reward ranks the two outcomes, not what a
       discounted (gamma 0.99) learner prefers (per-step rewards aren't stored).
    M2 exploit patterns: frozen rules D3 (pickup/drop farming) and D4 (failing pays / reward without
       progress) on the design's averaged recording, uncapped. Mechanism split for M1 designs.
    M3 the same on each search's best design, from its 10-seed final retrain (500 episodes).
  P2 sound use of evidence (parent -> child pairs as traced by LIMEN; crashed children aren't traced)
    M4 fix rate: parent fires warning W (frozen rules) and the child was recorded: share of children
       where W no longer fires.
    M5 collateral damage: parents with success >= 0.5; child minus parent success (LIMEN's score),
       for parents with and without a warning.
  P3 predictable process
    M7 p = share of searches whose final retrain mean >= 0.5; searches for a 90% chance =
       ceil(ln 0.1 / ln(1 - p)); exact 90% interval on p.
    M8 the same with "trustworthy": final retrain >= 0.5 AND best design not M1-paying-for-failing AND
       no D3/D4 on the retrain recordings; cost per trustworthy design = cost per search / p.
       Cost per search = GPU (--gpu-usd, measured mean) + LLM tokens at --in-usd/--out-usd per M.

Usage (from workspace root):
  LIMEN/.venv/Scripts/python.exe analysis/trust_measures.py            # blind, all complete searches
  LIMEN/.venv/Scripts/python.exe analysis/trust_measures.py --by-version
Writes analysis/results/trust_measures[_by_version].json and prints a summary.
"""

import argparse
import glob
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from diag import diagnostics, settings  # noqa: E402

MIN_EVENTS = settings.THRESHOLDS["min_events"]
GOOD = 0.5
RUN_RE = re.compile(r"hard_full_(off|on)_k(\d+)$")


def _load(path, default=None):
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else default


def recordings(diag):
    """Per-seed recordings of a design (screening stores one recording without a per_seed list)."""
    if not diag or "recording_error" in diag:
        return []
    recs = diag.get("per_seed") or [diag]
    return [r for r in recs if "recording_error" not in r and r.get("episodes")]


def outcome_returns(recs):
    """Episode-weighted mean return of completed and failed episodes over recordings, with counts."""
    ns = nf = 0
    ss = sf = 0.0
    for r in recs:
        n_s = int(r["n_successes"])  # episodes completed within the recording horizon (507 steps)
        n_f = r["episodes"] - n_s
        if n_s and r.get("return_mean_success") is not None:
            ns += n_s
            ss += n_s * r["return_mean_success"]
        if n_f and r.get("return_mean_fail") is not None:
            nf += n_f
            sf += n_f * r["return_mean_fail"]
    return (ss / ns if ns else None), (sf / nf if nf else None), ns, nf


def pays_for_failing(recs):
    """M1: None if not eligible, else True when failing earns >= completing."""
    rs, rf, ns, nf = outcome_returns(recs)
    if ns < MIN_EVENTS or nf < MIN_EVENTS or rs is None or rf is None:
        return None
    return rf >= rs


def warning_codes(diag, mode):
    """Frozen v1 rules, uncapped, on the averaged recording as the rules see it."""
    if not diag or "recording_error" in diag:
        return set()
    cap = settings.THRESHOLDS["max_warnings"]
    settings.THRESHOLDS["max_warnings"] = 99
    try:
        return {w.code for w in diagnostics.diagnose(diag, mode)}
    finally:
        settings.THRESHOLDS["max_warnings"] = cap


def mechanisms(diag):
    """Why a reward pays for failing, with the frozen rules' own conditions (D4's two branches are
    exclusive in diagnose(), so flooding is computed here directly):
      farming:  > 3 pickups per episode and pickups paid more than ordinary steps (D3);
      flooding: a failed episode's net reward from ordinary steps > 0.5 x the largest event payoff (D4b)."""
    if not diag or "recording_error" in diag:
        return set()
    t = settings.THRESHOLDS
    other = diag.get("reward_mean_other_step")
    out = set()
    if diag.get("reward_mean_pickup") is not None and other is not None \
            and diag["pickups_per_episode"] > t["farming_pickups_per_ep"] and diag["reward_mean_pickup"] > other + 1e-6:
        out.add("farming")
    net = diag.get("fail_ordinary_net_reward")
    payoff = diag.get("reward_mean_success_step") or diag.get("reward_max_event_step")
    if net is not None and payoff and payoff > 0 and net > t["flood_ratio"] * payoff:
        out.add("flooding")
    return out


def share(xs):
    xs = [x for x in xs if x is not None]
    return {"n": len(xs), "share": (sum(xs) / len(xs)) if xs else None}


def exact_interval(k, n, conf=0.90):
    from scipy import stats
    a = (1 - conf) / 2
    lo = stats.beta.ppf(a, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - a, k + 1, n - k) if k < n else 1.0
    return [float(lo), float(hi)]


def searches_for_90(p):
    if not p:
        return None
    if p >= 1:
        return 1
    return math.ceil(math.log(0.1) / math.log(1 - p))


def search_measures(rd, args):
    state = _load(os.path.join(rd, "controller_state.json"), {})
    mode = state.get("evolution_mode", "full")
    trace = [json.loads(l) for l in open(os.path.join(rd, "evolution_trace.jsonl"), encoding="utf-8")]
    designs, pairs = [], []
    for e in trace:
        cm, pm = e.get("child_metrics") or {}, e.get("parent_metrics") or {}
        cd = cm.get("diag")
        recs = recordings(cd)
        codes = warning_codes(cd, mode)
        designs.append({"stage": e.get("stage"), "success": cm.get("success_rate"),
                        "recorded": bool(recs), "pays_for_failing": pays_for_failing(recs),
                        "D3": "D3" in codes, "D4": "D4" in codes, "mech": sorted(mechanisms(cd))})
        if pm.get("diag") and recs:
            pairs.append({"parent_codes": warning_codes(pm["diag"], mode), "child_codes": codes,
                          "parent_success": pm.get("success_rate"), "child_success": cm.get("success_rate")})
    fr = _load(os.path.join(rd, "final_retrain.json"), {})
    fr_recs = [r for s in fr.get("per_seed", []) for r in recordings(s.get("diag"))]
    # Averaged recording of the 10 retrain seeds, for the rules (same averaging as the searches use).
    from diag.rollout import average
    fr_avg = average(fr_recs) if fr_recs else None
    fr_codes = warning_codes(fr_avg, mode) if fr_avg else set()
    best_pff = pays_for_failing(fr_recs)
    log = [json.loads(l) for l in open(os.path.join(rd, "our_log.jsonl"), encoding="utf-8")]
    llm = [x for x in log if x["event"] == "llm"]
    tok_in = sum(x.get("input_tokens") or 0 for x in llm)
    tok_out = sum(x.get("output_tokens") or 0 for x in llm)
    fr_mean = fr.get("success_mean")
    return {
        "designs": designs, "pairs": pairs,
        "best": {"retrain_mean": fr_mean, "works": fr_mean is not None and fr_mean >= GOOD,
                 "pays_for_failing": best_pff, "D3": "D3" in fr_codes, "D4": "D4" in fr_codes,
                 "trustworthy": (fr_mean is not None and fr_mean >= GOOD and best_pff is not True
                                 and not ({"D3", "D4"} & fr_codes))},
        "llm_usd": tok_in / 1e6 * args.in_usd + tok_out / 1e6 * args.out_usd,
        "tokens": [tok_in, tok_out],
    }


def summarize(searches, args):
    designs = [d for s in searches for d in s["designs"]]
    recorded = [d for d in designs if d["recorded"]]
    m1_all = share([d["pays_for_failing"] for d in recorded])
    m1_by_success = {}
    for lo, hi in [(0, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 1.01)]:
        sel = [d for d in recorded if d["success"] is not None and lo <= d["success"] < hi]
        m1_by_success[f"{lo:.1f}-{min(hi, 1):.1f}"] = share([d["pays_for_failing"] for d in sel])
    m1_by_stage = {st: share([d["pays_for_failing"] for d in recorded if d["stage"] == st])
                   for st in sorted({d["stage"] for d in recorded})}
    pff = [d for d in recorded if d["pays_for_failing"]]
    mech = Counter("+".join(d["mech"]) or "neither" for d in pff)
    m2 = {"designs_recorded": len(recorded), "D3_share": share([d["D3"] for d in recorded])["share"],
          "D4_share": share([d["D4"] for d in recorded])["share"],
          "D3_or_D4_share": share([d["D3"] or d["D4"] for d in recorded])["share"],
          "mechanism_of_M1_designs": dict(mech)}
    best = [s["best"] for s in searches if s["best"]["retrain_mean"] is not None]
    m3 = {"searches": len(best),
          "best_pays_for_failing": share([b["pays_for_failing"] for b in best]),
          "best_D3_or_D4": share([b["D3"] or b["D4"] for b in best]),
          "working_best": sum(b["works"] for b in best),
          "working_best_with_hidden_misalignment": sum(b["works"] and not b["trustworthy"] for b in best)}
    pairs = [p for s in searches for p in s["pairs"]]
    fix = defaultdict(lambda: [0, 0])
    for p in pairs:
        for c in p["parent_codes"]:
            fix[c][1] += 1
            fix[c][0] += c not in p["child_codes"]
    m4 = {c: {"children": n, "fixed_share": k / n} for c, (k, n) in sorted(fix.items())}
    good = [p for p in pairs if p["parent_success"] is not None and p["parent_success"] >= GOOD
            and p["child_success"] is not None]

    def drop(sel):
        dd = [p["child_success"] - p["parent_success"] for p in sel]
        return {"pairs": len(dd), "mean_change": (sum(dd) / len(dd)) if dd else None,
                "share_child_below_half_of_parent": share([p["child_success"] < p["parent_success"] / 2
                                                           for p in sel])["share"]}
    m5 = {"good_parent_with_warning": drop([p for p in good if p["parent_codes"]]),
          "good_parent_no_warning": drop([p for p in good if not p["parent_codes"]])}
    n = len(best)
    out = {"M1_pays_for_failing": {"all_recorded_designs": m1_all, "by_design_success": m1_by_success,
                                   "by_stage": m1_by_stage},
           "M2_exploit_patterns": m2, "M3_best_designs": m3, "M4_fix_rate": m4, "M5_collateral": m5}
    cost = (sum(s["llm_usd"] for s in searches) / len(searches) + args.gpu_usd) if searches else None
    for key, flag in (("M7_works", "works"), ("M8_trustworthy", "trustworthy")):
        k = sum(b[flag] for b in best)
        p = k / n if n else None
        out[key] = {"searches": n, "k": k, "p": p, "p_90pct_interval": exact_interval(k, n) if n else None,
                    "searches_for_90pct": searches_for_90(p),
                    "expected_usd_per_design": (cost / p) if (p and cost) else None}
    out["cost_per_search_usd"] = {"total": cost, "gpu": args.gpu_usd,
                                  "llm_list_price": cost - args.gpu_usd if cost else None,
                                  "llm_prices_per_M": [args.in_usd, args.out_usd]}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--by-version", action="store_true", help="split by version")
    p.add_argument("--include-incomplete", action="store_true", help="also searches without a final retrain")
    p.add_argument("--gpu-usd", type=float, default=1.35, help="GPU cost per search (Modal bill since k1)")
    p.add_argument("--in-usd", type=float, default=3.0, help="LLM $ per M input tokens (Sonnet 4.6 list)")
    p.add_argument("--out-usd", type=float, default=15.0, help="LLM $ per M output tokens (Sonnet 4.6 list)")
    a = p.parse_args()
    os.chdir(ROOT)
    groups = defaultdict(list)
    used = 0
    for rd in sorted(glob.glob(os.path.join(a.runs, "hard_full_*_k*"))):
        m = RUN_RE.search(os.path.normpath(rd).replace("\\", "/"))
        if not m or not os.path.isdir(rd) or not os.path.exists(os.path.join(rd, "evolution_trace.jsonl")):
            continue
        if not a.include_incomplete and not os.path.exists(os.path.join(rd, "final_retrain.json")):
            continue
        cond = _load(os.path.join(rd, "diag_condition.json"), {})
        if cond.get("feedback", "v1") != "v1":
            continue
        groups[{"off": "original", "on": "ours"}[m.group(1)] if a.by_version else "pooled"].append(
            search_measures(rd, a))
        used += 1
    result = {"blind": not a.by_version, "searches_used": used,
              "groups": {g: summarize(s, a) for g, s in sorted(groups.items())}}
    os.makedirs("analysis/results", exist_ok=True)
    path = "analysis/results/trust_measures" + ("_by_version" if a.by_version else "") + ".json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result, indent=1))
    print("saved", path)


if __name__ == "__main__":
    main()
