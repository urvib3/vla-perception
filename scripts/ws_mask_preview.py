"""Masking prelim, harness check (no policy): for one task + seed, run the expert once to record cues, rebuild the scene, run
the expert again and after every expert move() render all techniques on all 3 cameras into one grid image.

  python ws_mask_preview.py TASK SEED [rand|clean]
  -> /scratch2/ubhuwani/tmp/ws_preview/<task>_<seed>_<split>/<tech>_<k>.jpg (top: raw, bottom: edited; head | left | right)
     + info.json (expert cues, scene classes, per-move live state)
"""
import json
import os
import sys

RT = "/scratch2/ubhuwani/robotwin/RoboTwin"
sys.path[:0] = [f"{RT}/scripts", RT, os.path.dirname(os.path.abspath(__file__))]
os.chdir(RT)
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import eval_policy_xpolicylab as E  # noqa: E402
import ws_live as L  # noqa: E402


def main(task, seed, split="rand"):
    cfg = L.SPLITS[split]
    tag = os.environ.get("WS_PREVIEW_TAG", "")  # versioned dirs: never overwrite an earlier preview
    out = f"/scratch2/ubhuwani/tmp/ws_preview/{task}_{seed}_{split}" + (f"_{tag}" if tag else "")
    os.makedirs(out, exist_ok=True)
    args, _ = E.load_task_args({"task_name": task, "task_config": cfg, "policy_name": "Pi_05"})
    args.update(eval_mode=True, render_freq=0, eval_video_log=False)
    env = E.class_decorator(task)
    cls = type(env)
    move = cls.move
    hook = {"f": None}

    def move_(self, *a, **k):
        r = move(self, *a, **k)
        if hook["f"]:
            hook["f"](self)
        return r

    cls.move = move_
    # 1) expert run -> cues
    env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
    cues = L.ExpertCues(env)
    hook["f"] = cues.step
    env.play_once()
    c = cues.finish(env)
    ok = bool(env.plan_success and env.check_success())
    env.close_env()
    # 2) second run, render every technique after each move
    env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
    live = L.Live(env, c)
    techs = L.TECHNIQUES
    info = {"cues": c, "expert_ok": ok, "scene": live.scene.describe(), "moves": []}
    n = {"k": 0}

    def shot(self):
        obs = self.get_obs()
        st = live.update(self)
        vision = E.robotwin_obs_to_xpolicylab(obs, instruction="", task_env=self)["vision"]
        raw = np.hstack([np.asarray(vision[k]["color"]) for k in L.CAMS])
        for t in techs[1:]:
            v = {k: dict(vision[k]) for k in vision}
            imgs, rec = L.edit(t, self, live, st, v)
            row = np.hstack([imgs[k] for k in L.CAMS])
            g = np.vstack([raw, row]).copy()
            cv2.putText(g, f"raw  /  {t}  (move {n['k']}, target={st['target']})", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 0, 255), 1, cv2.LINE_AA)
            cv2.imwrite(f"{out}/{t}_{n['k']:02d}.jpg", g[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
        info["moves"].append({"k": n["k"], "state": st})
        n["k"] += 1

    shot(env)
    hook["f"] = shot
    env.play_once()
    env.close_env()
    json.dump(info, open(f"{out}/info.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("wrote", out, n["k"], "frames; expert ok", ok)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "rand")
