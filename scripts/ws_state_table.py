"""World-state prelim: state text for every frame of the merged Exp 16 dataset (exp16_mt, 2500 episodes).

  python ws_state_table.py
  -> /scratch2/ubhuwani/robotwin/data/experiments/world_state/state_table.json.gz  {"<merged episode>": [text per frame]}
Refuses an episode whose replay seed or frame count does not match exp16_mt_episodes.json (printed; the table is not written
if any episode is missing or mismatched). Never overwrites.
"""
import gzip
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ws_common import state_text  # noqa: E402

EPI = "/scratch2/ubhuwani/robotwin/data/experiments/exp16/lerobot/exp16_mt_episodes.json"
POSES = "/scratch2/ubhuwani/robotwin/data/experiments/world_state/poses_v2"
OUT = "/scratch2/ubhuwani/robotwin/data/experiments/world_state/state_table_v2.json.gz"  # v1: any-finger held, attribute names


def main():
    assert not os.path.exists(OUT), f"{OUT} exists; not overwriting"
    table, bad, lens = {}, [], []
    for e in json.load(open(EPI)):
        p = f"{POSES}/{e['task']}/ep{e['task_episode']}.json.gz"
        if not os.path.exists(p):
            bad.append((e["episode"], "missing"))
            continue
        r = json.load(gzip.open(p, "rt"))
        # The replay records one extra trailing frame (debug: 292 vs 291, joints equal to 5e-5 from frame 0), so truncate.
        if r["seed"] != e["seed"] or len(r["frames"]) not in (e["frames"], e["frames"] + 1):
            bad.append((e["episode"], f"seed {r['seed']} vs {e['seed']}, frames {len(r['frames'])} vs {e['frames']}"))
            continue
        texts = [state_text(f, r["entity_names"]) for f in r["frames"][:e["frames"]]]
        table[str(e["episode"])] = texts
        lens += [len(t) for t in texts]
    print("episodes", len(table), "bad", len(bad), bad[:20])
    if lens:
        lens.sort()
        print("chars p50", lens[len(lens) // 2], "p99", lens[int(len(lens) * 0.99)], "max", lens[-1])
    if bad:
        sys.exit(1)
    with gzip.open(OUT, "wt") as f:
        json.dump(table, f)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
