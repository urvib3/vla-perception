"""Sweep success table -> the sweep entry in site/results.json (matrix + rows), plus McNemar vs raw.

  python ws_sweep_table.py [TAG/POLICY/SPLIT=sweep_v1/base/rand] [N=50]
Per task: seeds = the first N (by seed number) that EVERY method has an episode for (seeds the expert cannot solve are
skipped by the harness, so they never appear). A task with fewer than N shared seeds is shown with its current n and left out of the pooled numbers.
McNemar: exact two-sided binomial test on discordant pairs, per task and pooled over tasks.
"""
import json
import os
import sys
from math import comb

ROOT = "/scratch2/ubhuwani/robotwin/data/experiments/world_state/mask_eval"
SITE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "site", "results.json")
TASKS = ["click_bell", "hanging_mug", "place_mouse_pad", "put_object_cabinet", "turn_switch", "blocks_ranking_size",
         "move_stapler_pad", "stamp_seal", "open_microwave", "scan_object"]
TECHS = ["raw", "plain_bg", "dim", "tint", "box", "outline_labels", "grasp_dot", "goal_dot", "hide_done", "hide_distractors"]
EID = "ws-sweep-v1-pi05-robotwin-rand"


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main(tag="sweep_v1/base/rand", N=50):
    base = f"{ROOT}/{tag}"
    n, succ, pairs = {}, {t: {} for t in TECHS}, {t: [0, 0] for t in TECHS}  # pairs: [method-only, raw-only]
    per_task_p = {t: {} for t in TECHS}
    for task in TASKS:
        eps = {}
        for t in TECHS:
            f = f"{base}/{t}/{task}/episodes.jsonl"
            if not os.path.exists(f):
                break
            d = {}
            for r in map(json.loads, open(f)):
                d[r["seed"]] = bool(r["success"])  # last row wins (re-runs)
            eps[t] = d
        if len(eps) < len(TECHS):
            continue
        seeds = sorted(set.intersection(*[set(v) for v in eps.values()]))[:N]
        if not seeds:
            continue
        n[task] = len(seeds)
        for t in TECHS:
            succ[t][task] = sum(eps[t][s] for s in seeds)
            b = sum(eps[t][s] and not eps["raw"][s] for s in seeds)
            c = sum(eps["raw"][s] and not eps[t][s] for s in seeds)
            if len(seeds) == N:  # pooled stats only over tasks that have the full n
                pairs[t][0] += b; pairs[t][1] += c
            per_task_p[t][task] = round(mcnemar(b, c), 4)
    rows = [[t] + [f"{succ[t][k]}/{n[k]}" if k in n else "…" for k in TASKS] for t in TECHS]
    pooled_p = {t: round(mcnemar(*pairs[t]), 4) for t in TECHS}
    for t in TECHS:
        full = [k for k in n if n[k] == N]
        tot = sum(succ[t][k] for k in full); nn = sum(n[k] for k in full)
        print(f"{t:17s} pooled {tot}/{nn} = {100 * tot / max(nn, 1):.1f}%  better/worse vs raw {pairs[t][0]}/{pairs[t][1]}  p={pooled_p[t]}")
    print("n per task:", n)
    d = json.load(open(SITE))
    e = next(x for x in d["entries"] if x["id"] == EID)
    e["matrix"] = {"tasks": TASKS, "methods": TECHS, "n": n, "succ": succ, "p": per_task_p, "pooled_p": pooled_p,
                   "pairs": pairs}
    e["columns"] = ["method"] + TASKS
    e["rows"] = rows
    json.dump(d, open(SITE, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if a else "sweep_v1/base/rand", int(a[1]) if len(a) > 1 else 50)
