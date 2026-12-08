"""Live status for the dashboard -> one small JSON (read by site/index.html every minute).

  python site_live.py OUT.json [TAG/POLICY/SPLIT=sweep_v1/base/rand] [N=50]
Contents: time, perception SLURM jobs (names ws_*), and per task x method of the sweep: episodes run, successes, and the
size of the seed set shared by all methods (the n the results table uses). Cheap: squeue + line counts.
"""
import datetime
import json
import os
import subprocess
import sys

ROOT = "/scratch2/ubhuwani/robotwin/data/experiments/world_state/mask_eval"
TASKS = ["click_bell", "hanging_mug", "place_mouse_pad", "put_object_cabinet", "turn_switch", "blocks_ranking_size",
         "move_stapler_pad", "stamp_seal", "open_microwave", "scan_object"]
TECHS = ["raw", "plain_bg", "dim", "tint", "box", "outline_labels", "grasp_dot", "goal_dot", "hide_done", "hide_distractors"]


def jobs():
    try:
        out = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%i|%j|%T|%M|%l|%R"],
                             capture_output=True, text=True, timeout=60).stdout
    except Exception as e:  # squeue hiccup: report it instead of dying
        return [{"error": str(e)}]
    js = []
    for line in out.splitlines():
        i, name, st, el, lim, why = line.split("|", 5)
        if name.startswith("ws_"):
            js.append({"id": i, "name": name, "state": st, "elapsed": el, "limit": lim, "where": why})
    return js


def sweep(tag, N):
    base = f"{ROOT}/{tag}"
    cells, shared = {}, {}
    for task in TASKS:
        seeds = []
        for t in TECHS:
            f = f"{base}/{t}/{task}/episodes.jsonl"
            d = {}
            if os.path.exists(f):
                for line in open(f):
                    try:
                        r = json.loads(line)
                        d[r["seed"]] = bool(r["success"])
                    except Exception:
                        pass  # partially written last line
            cells[f"{task}|{t}"] = {"ran": len(d), "succ": sum(d.values())}
            seeds.append(set(d))
        shared[task] = min(N, len(set.intersection(*seeds))) if seeds else 0
    return cells, shared


def main(out, tag="sweep_v1/base/rand", N=50):
    cells, shared = sweep(tag, N)
    d = {"updated": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "tag": tag, "N": N,
         "jobs": jobs(), "cells": cells, "shared_n": shared,
         "tasks_complete": sum(v >= N for v in shared.values()), "tasks": len(TASKS)}
    tmp = out + ".tmp"
    json.dump(d, open(tmp, "w"), separators=(",", ":"))
    os.replace(tmp, out)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1] if len(a) > 1 else "sweep_v1/base/rand", int(a[2]) if len(a) > 2 else 50)
