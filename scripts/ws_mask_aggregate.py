"""Masking prelim results: success per task x technique, paired change vs the baseline (raw, same split),
exact McNemar p on the seeds both arms finished.

  python ws_mask_aggregate.py TAG/SPLIT  ->  mask_eval/<TAG>/<SPLIT>/results_<date>.md (+ .json); never overwrites (adds _v2, _v3 ...)
"""
import datetime
import glob
import json
import os
import sys
from math import comb

BASE = "/scratch2/ubhuwani/robotwin/data/experiments/world_state/mask_eval"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ws_live import TECHNIQUES  # noqa: E402


def rows(path):
    by = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            by[r["seed"]] = bool(r["success"])
    return by


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main(tag):
    src = f"{BASE}/{tag}"
    tasks = sorted({os.path.basename(p) for p in glob.glob(f"{src}/*/*") if os.path.isdir(p)})
    techs = [t for t in TECHNIQUES if os.path.isdir(f"{src}/{t}")]
    R = {t: {k: rows(f"{src}/{k}/{t}/episodes.jsonl") for k in techs} for t in tasks}
    out = {"tag": tag, "cells": {}, "overall": {}}
    lines = [f"# Masking prelim results: {tag} ({datetime.date.today()})", "",
             "Cell = success % (n). Δ = paired change vs baseline in points; * p<0.05, ** p<0.01 (exact McNemar).", ""]
    lines.append("| task | " + " | ".join(techs) + " |")
    lines.append("|---" * (len(techs) + 1) + "|")
    tot = {k: [0, 0, 0, 0] for k in techs}  # pooled paired: n, succ, base_succ, (b, c) below
    disc = {k: [0, 0] for k in techs}
    for t in tasks:
        cells = []
        for k in techs:
            a = R[t][k]
            if not a:
                cells.append("–")
                continue
            base = "raw"
            b0 = R[t].get(base, {})
            common = sorted(set(a) & set(b0))
            s = f"{round(100 * sum(a.values()) / len(a))} ({len(a)})"
            if k != base and common:
                bb = sum(a[x] and not b0[x] for x in common)
                cc = sum(b0[x] and not a[x] for x in common)
                d = round(100 * (bb - cc) / len(common))
                p = mcnemar(bb, cc)
                s += f" Δ{d:+d}{'**' if p < 0.01 else '*' if p < 0.05 else ''}"
                disc[k][0] += bb
                disc[k][1] += cc
                tot[k][0] += len(common)
                out["cells"][f"{t}|{k}"] = {"n": len(a), "succ": sum(a.values()), "paired": len(common), "gain": bb,
                                            "loss": cc, "p": p}
            else:
                out["cells"][f"{t}|{k}"] = {"n": len(a), "succ": sum(a.values())}
            cells.append(s)
        lines.append(f"| {t} | " + " | ".join(cells) + " |")
    lines += ["", "## Pooled over tasks (paired seeds)", "", "| technique | paired n | Δ points | gains / losses | p |", "|---|---|---|---|---|"]
    for k in techs:
        n, (bb, cc) = tot[k][0], disc[k]
        if n:
            p = mcnemar(bb, cc)
            out["overall"][k] = {"n": n, "gain": bb, "loss": cc, "delta_pts": round(100 * (bb - cc) / n, 1), "p": p}
            lines.append(f"| {k} | {n} | {100 * (bb - cc) / n:+.1f} | {bb} / {cc} | {p:.3g} |")
    stem = f"{src}/results_{datetime.date.today()}"
    path, v = f"{stem}.md", 2
    while os.path.exists(path):
        path, v = f"{stem}_v{v}.md", v + 1
    open(path, "w").write("\n".join(lines) + "\n")
    json.dump(out, open(path[:-3] + ".json", "w"), indent=1)
    print("\n".join(lines))
    print("wrote", path)


if __name__ == "__main__":
    main(sys.argv[1])
