"""Sweep media + failure stats from the mask-eval recordings (no rollouts; reads rec/seed_*.npz).

  python ws_sweep_media.py TAG/POLICY/SPLIT [TASK,TASK,...]
  -> site/img/sweep/<task>/<tech>.jpg   what the policy's head camera saw for each method, on the task's reference seed
                                         (first seed every method ran): left = first query, right = mid-episode
  -> <mask_eval>/<TAG>/analysis/<task>.json   per method x seed trajectory features (see feats())
  -> <mask_eval>/<TAG>/analysis/strips/<task>/<tech>_<seed>_<S|F>.jpg   8 head-cam frames over the episode
Only tasks where every method has a finished episodes.jsonl are processed.
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

ROOT = "/scratch2/ubhuwani/robotwin/data/experiments/world_state/mask_eval"
SITE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "site", "img", "sweep")
TECHS = ["raw", "plain_bg", "dim", "tint", "box", "outline_labels", "grasp_dot", "goal_dot", "hide_done", "hide_distractors"]
STRIPS_PER = {"raw": (6, 2), "plain_bg": (4, 2)}  # (failed, successful) strips per task for these methods


def load(path):
    z = np.load(path)
    m = json.loads(str(z["meta"]))
    off, buf = z["offsets"], z["jpeg"]
    nq = max(1, len(m["queries"]))
    ncam = (len(off) - 1) // nq
    def img(q, cam=0):
        i = q * ncam + cam
        return cv2.imdecode(np.frombuffer(buf[off[i]:off[i + 1]].tobytes(), np.uint8), cv2.IMREAD_COLOR)
    return m, nq, img


def feats(m):
    rows = m["rows"]
    if not rows:
        return {}
    names = list(rows[0]["obj"].keys())
    out = {"steps": len(rows), "queries": len(m["queries"])}
    for n in names:
        p0 = np.array(rows[0]["obj"][n][:3])
        P = np.array([r["obj"][n][:3] for r in rows if n in r["obj"]])
        L = np.array([r["ltcp"] for r in rows]); R = np.array([r["rtcp"] for r in rows])
        dl, dr = np.linalg.norm(L - P, axis=1), np.linalg.norm(R - P, axis=1)
        d = np.minimum(dl, dr)
        out[n] = {"min_tcp_dist_cm": round(100 * float(d.min()), 1),
                  "t_closest": int(d.argmin()),
                  "arm": "left" if dl.min() < dr.min() else "right",
                  "held": any(n in (r.get("held") or {}) for r in rows),
                  "moved_cm": round(100 * float(np.linalg.norm(P[-1] - p0)), 1),
                  "lift_cm": round(100 * float(P[:, 2].max() - p0[2]), 1)}
    g = np.array([r["grip"] for r in rows])
    out["grip_closed_frac"] = [round(float((g[:, k] < 0.5).mean()), 2) for k in range(g.shape[1])]
    # idle tail: steps at the end where neither TCP moves > 2 mm per 25 steps
    L = np.array([r["ltcp"] for r in rows]); R = np.array([r["rtcp"] for r in rows])
    mv = np.maximum(np.linalg.norm(np.diff(L, axis=0), axis=1), np.linalg.norm(np.diff(R, axis=0), axis=1))
    still = 0
    for v in mv[::-1]:
        if v > 0.002 / 25:
            break
        still += 1
    out["idle_tail_steps"] = still
    return out


def main(tag, only=None):
    base = f"{ROOT}/{tag}"
    run = tag.split("/")[0]
    adir = f"{ROOT}/{run}/analysis"
    tasks = sorted({p.split("/")[-2] for p in glob.glob(f"{base}/raw/*/episodes.jsonl")})
    for task in tasks:
        if only and task not in only:
            continue
        eps = {}
        for t in TECHS:
            f = f"{base}/{t}/{task}/episodes.jsonl"
            if not os.path.exists(f):
                break
            eps[t] = {r["seed"]: r["success"] for r in map(json.loads, open(f))}
        if len(eps) < len(TECHS):
            print(task, "not finished for all methods, skip"); continue
        common = sorted(set.intersection(*[set(v) for v in eps.values()]))
        if not common:
            continue
        ref = common[0]
        os.makedirs(f"{SITE}/{task}", exist_ok=True)
        res = {"ref_seed": ref, "common_seeds": len(common), "methods": {}}
        for t in TECHS:
            rec = f"{base}/{t}/{task}/rec"
            m, nq, img = load(f"{rec}/seed_{ref}.npz")
            a, b = img(0), img(nq // 2)
            pair = np.concatenate([a, b], axis=1)
            pair = cv2.resize(pair, (640, int(640 * pair.shape[0] / pair.shape[1])))
            cv2.imwrite(f"{SITE}/{task}/{t}.jpg", pair, [cv2.IMWRITE_JPEG_QUALITY, 80])
            per = {}
            nf, ns = STRIPS_PER.get(t, (0, 0))
            for s in common:
                p = f"{rec}/seed_{s}.npz"
                if not os.path.exists(p):
                    continue
                m, nq, img = load(p)
                per[s] = {"success": bool(m["success"]), "instruction": m["instruction"], **feats(m)}
                want = (nf if not m["success"] else ns)
                done = sum(1 for v in per.values() if v["success"] == m["success"]) - 1
                if done < want:
                    qs = np.linspace(0, nq - 1, 8).astype(int)
                    fr = [cv2.resize(img(q), (256, 192)) for q in qs]
                    od = f"{adir}/strips/{task}"; os.makedirs(od, exist_ok=True)
                    cv2.imwrite(f"{od}/{t}_{s}_{'S' if m['success'] else 'F'}.jpg", np.concatenate(fr, axis=1),
                                [cv2.IMWRITE_JPEG_QUALITY, 80])
            res["methods"][t] = per
        os.makedirs(adir, exist_ok=True)
        json.dump(res, open(f"{adir}/{task}.json", "w"), indent=1)
        # short text summary per method: success / n and medians of the first task object's features
        print(f"== {task}: ref seed {ref}, {len(common)} common seeds")
        for t, per in res["methods"].items():
            S = [v for v in per.values() if v["success"]]; F = [v for v in per.values() if not v["success"]]
            objs = [k for k in (F or S)[0] if isinstance((F or S)[0][k], dict)] if (F or S) else []
            desc = []
            for o in objs:
                desc.append(f"{o}: F mindist {np.median([v[o]['min_tcp_dist_cm'] for v in F]) if F else '-'}cm "
                            f"held {sum(v[o]['held'] for v in F)}/{len(F)} lift {np.median([v[o]['lift_cm'] for v in F]) if F else '-'}")
            print(f"  {t:17s} {len(S)}/{len(per)}  idle_tail(F) {np.median([v['idle_tail_steps'] for v in F]) if F else '-'}  " + " | ".join(desc))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2].split(",") if len(sys.argv) > 2 else None)
