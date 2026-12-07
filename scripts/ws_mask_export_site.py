"""Masking prelim: build the viewer site from the eval recordings.

  python ws_mask_export_site.py TAG/SPLIT [SEEDS_PER_TASK=3] [N_MATCH=0: >0 = restrict to the first N seeds all techniques share]
  -> /scratch2/ubhuwani/robotwin/data/experiments/world_state/mask_site/<TAG>/
       index.html                        (copied from world_state/site/mask_viewer.html)
       data/summary.json                 success per task x technique (all seeds) + the exported seeds
       data/ep/<task>/<tech>/<seed>.json  per-step twin rows (every 2nd step), per-query live state + overlay record
       data/ep/<task>/<tech>/<seed>.jpg   sprite: every query's 3 edited camera images (head on top, wrists below), stacked
Exported seeds: the first SEEDS_PER_TASK seeds of the task's list, for EVERY technique, so techniques compare on the same scene.
View: cd <out> && python -m http.server  (fetch() needs http).
"""
import glob
import json
import os
import re
import shutil
import sys

import cv2
import numpy as np

BASE = "/scratch2/ubhuwani/robotwin/data/experiments/world_state/mask_eval"
OUTB = "/scratch2/ubhuwani/robotwin/data/experiments/world_state/mask_site"
PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "site", "mask_viewer.html")
SEEDS = "/scratch2/ubhuwani/robotwin/data/experiments/exp16/eval_seeds.json"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ws_live import CAMS, TECHNIQUES  # noqa: E402


def latest_rec(d, seed):
    fs = glob.glob(f"{d}/seed_{seed}.npz") + glob.glob(f"{d}/seed_{seed}.r*.npz")
    if not fs:
        return None
    return max(fs, key=lambda f: int(m.group(1)) if (m := re.search(r"\.r(\d+)\.npz$", f)) else 0)


def last_rows(path):
    by = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            by[r["seed"]] = r  # last attempt wins
    return by


def sprite(z):
    buf, off = z["jpeg"], z["offsets"]
    imgs = [cv2.imdecode(buf[off[i]:off[i + 1]], cv2.IMREAD_COLOR) for i in range(len(off) - 1)]
    frames = []
    for q in range(len(imgs) // len(CAMS)):
        h, lw, rw = imgs[3 * q:3 * q + 3]
        H, W = h.shape[:2]
        frames.append(np.vstack([h, np.hstack([cv2.resize(x, (W // 2, H // 2)) for x in (lw, rw)])]))
    return np.vstack(frames) if frames else None, (frames[0].shape[1], frames[0].shape[0]) if frames else (0, 0)


def main(tag, per_task=3, n_match=0):
    src, out = f"{BASE}/{tag}", f"{OUTB}/{tag}"
    os.makedirs(f"{out}/data/ep", exist_ok=True)
    seeds_all = json.load(open(SEEDS))
    summ = {"tag": tag, "techniques": [t for t in TECHNIQUES if os.path.isdir(f"{src}/{t}")], "tasks": [], "cells": {},
            "episodes": {}}
    tasks = sorted({os.path.basename(p) for p in glob.glob(f"{src}/*/*") if os.path.isdir(p)})
    for task in tasks:
        summ["tasks"].append(task)
        pick = seeds_all[task][:per_task]
        allrows = {t: last_rows(f"{src}/{t}/{task}/episodes.jsonl") for t in summ["techniques"]}
        if n_match:  # same seeds as ws_sweep_table.py: first n_match seeds every technique ran
            common = sorted(set.intersection(*[set(r) for r in allrows.values()]))[:n_match]
            allrows = {t: {s: r[s] for s in common} for t, r in allrows.items()}
            pick = common[:per_task]
        for tech in summ["techniques"]:
            d = f"{src}/{tech}/{task}"
            rows = allrows[tech]
            if not rows:
                continue
            summ["cells"][f"{task}|{tech}"] = {"n": len(rows), "succ": sum(r["success"] for r in rows.values()),
                                              "by_seed": {str(s): int(r["success"]) for s, r in rows.items()}}
            for s in pick:
                f = latest_rec(f"{d}/rec", s)
                if f is None:
                    continue
                z = np.load(f)
                m = json.loads(str(z["meta"]))
                img, (fw, fh) = sprite(z)
                od = f"{out}/data/ep/{task}/{tech}"
                os.makedirs(od, exist_ok=True)
                if img is not None:
                    cv2.imwrite(f"{od}/{s}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 78])
                ep = {k: m.get(k) for k in ("tech", "task", "seed", "instruction", "success", "cues", "edit_errors", "row_errors")}
                ep["display"] = m.get("scene", {}).get("display", {})
                ep["frame_w"], ep["frame_h"] = fw, fh
                ep["queries"] = [{"t": q["t"], "state": q.get("state"), "overlay": q.get("overlay"), "err": q.get("edit_error")}
                                 for q in m.get("queries", [])]
                ep["rows"] = m.get("rows", [])[::2]
                json.dump(ep, open(f"{od}/{s}.json", "w"), separators=(",", ":"))
                summ["episodes"].setdefault(task, {}).setdefault(tech, []).append(s)
    json.dump(summ, open(f"{out}/data/summary.json", "w"), indent=1)
    shutil.copy(PAGE, f"{out}/index.html")
    print("wrote", out, len(summ["cells"]), "cells")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], int(a[1]) if len(a) > 1 else 3, int(a[2]) if len(a) > 2 else 0)
