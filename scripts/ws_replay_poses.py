"""World-state prelim: recover per-frame object poses and contacts for the Exp 16 demos (they were saved without them).

Replays each demo's saved planner paths (_traj_data/episode<i>.pkl, same seed), exactly as collect_data.py's data-collection
phase does, but _take_picture() records signals instead of rendering and caching images. Frame k of the record is hdf5 frame k.
Nothing is written under the exp16 directory.

  python ws_replay_poses.py TASK [N_EPISODES=50]
  -> /scratch2/ubhuwani/robotwin/data/experiments/world_state/poses/<task>/ep<i>.json.gz
       {"seed", "success", "frames": [{"joints", "left_tcp", "right_tcp", "objects": {name: [x,y,z,qw,qx,qy,qz]}, "contacts"}]}
     .../poses/<task>/summary.json: per episode, the frame counts (replay vs hdf5) and the max joint gap (alignment check).
"""
import gzip
import json
import os
import sys

import h5py
import numpy as np
import yaml

RT = "/scratch2/ubhuwani/robotwin/RoboTwin"
sys.path.insert(0, f"{RT}/scripts")
sys.path.insert(0, RT)
os.chdir(RT)
import collect_data as CD  # noqa: E402

EXP16 = "/scratch2/ubhuwani/robotwin/data/experiments/exp16/exp16_oracle"
OUT = "/scratch2/ubhuwani/robotwin/data/experiments/world_state/poses_v2"  # v1 (debug only): contacts by mesh name, ambiguous
NOT_OBJECTS = {"robot", "table", "wall", "scene", "cameras", "viewer"}  # = exp6_run.py


def _pose(x):
    p = x.get_pose()
    return np.round(np.r_[p.p, p.q], 4).tolist()


ENT2ATTR = {}  # id(sapien entity) -> task attribute name, so two objects with the same mesh name (e.g. two 071_can) stay distinct


def _eid(e):
    """Stable entity key (pybind wrappers are not identity-stable, so not id())."""
    return getattr(e, "per_scene_id", None) or e.name


def _ent_name(e):
    return ENT2ATTR.get(_eid(e), e.name)


def signals(env):
    """As exp6_run._signals (object poses from task attributes, pairs in contact), but contacts name task objects by attribute."""
    objects = {k: _pose(v) for k, v in vars(env).items() if k not in NOT_OBJECTS and callable(getattr(v, "get_pose", None))}
    contacts = sorted({tuple(sorted((_ent_name(c.bodies[0].entity), _ent_name(c.bodies[1].entity)))) for c in env.scene.get_contacts() if c.points})
    return {"joints": np.round(env.robot.get_left_arm_jointState() + env.robot.get_right_arm_jointState(), 4).tolist(),
            "left_tcp": np.round(env.robot.get_left_tcp_pose(), 4).tolist(),
            "right_tcp": np.round(env.robot.get_right_tcp_pose(), 4).tolist(),
            "objects": objects, "contacts": contacts}


REC = []
NAMES = {}


def entity_names(env):
    """{attr: [sapien entity names]}: the actor's name, or every link name of an articulation (contacts report link entities)."""
    out = {}
    ENT2ATTR.clear()
    for k, v in vars(env).items():
        if k in NOT_OBJECTS or not callable(getattr(v, "get_pose", None)):
            continue
        try:
            if hasattr(v, "get_link_dict"):
                links = v.get_link_dict()
                out[k] = list(links)
                ENT2ATTR.update({_eid(l.entity): k for l in links.values()})
            else:
                out[k] = [v.get_name()]
                ENT2ATTR[_eid(v.actor)] = k
        except Exception:
            out[k] = [k]
    return out


def _take_picture(self):
    if not self.save_data:
        return
    if not REC:
        NAMES.clear()
        NAMES.update(entity_names(self))
    REC.append(signals(self))
    self.FRAME_IDX += 1


def load_args(task):
    args = yaml.safe_load(open(f"{CD.CONFIGS_PATH}/exp16_oracle.yml"))
    args["task_name"] = task
    emb = yaml.safe_load(open(f"{CD.CONFIGS_PATH}/_embodiment_config.yml"))
    f = emb[args["embodiment"][0]]["file_path"]
    args.update(left_robot_file=f, right_robot_file=f, dual_arm_embodied=True)
    args["left_embodiment_config"] = args["right_embodiment_config"] = CD.get_embodiment_config(f)
    args["embodiment_name"] = str(args["embodiment"][0])
    args["task_config"] = "exp16_oracle"
    args["save_path"] = f"{EXP16}/{task}/aloha_agilex"
    args.update(need_plan=False, render_freq=0, save_data=True)
    return args


def main(task, n=50):
    args = load_args(task)
    env = CD.class_decorator(task)
    type(env)._take_picture = _take_picture
    seeds = [int(s) for s in open(f"{args['save_path']}/seed.txt").read().split()]
    out = f"{OUT}/{task}"
    os.makedirs(out, exist_ok=True)
    summ_path = f"{out}/summary.json"
    summary = json.load(open(summ_path)) if os.path.exists(summ_path) else {}
    for i in range(min(n, len(seeds))):
        dst = f"{out}/ep{i}.json.gz"
        if os.path.exists(dst):
            continue
        REC.clear()
        env.setup_demo(now_ep_num=i, seed=seeds[i], **args)
        traj = env.load_tran_data(i)
        args["left_joint_path"], args["right_joint_path"] = traj["left_joint_path"], traj["right_joint_path"]
        env.set_path_lst(args)
        err = None
        try:
            env.play_once()
            ok = bool(env.check_success())
        except Exception as e:  # logged, never hidden
            ok, err = False, f"{type(e).__name__}: {e}"
        env.close_env()
        with h5py.File(f"{args['save_path']}/data/episode_{i:07d}.hdf5", "r") as h:
            st = np.concatenate([h[f"state/{p}"][()] for p in ("left_arm_joint_states", "left_ee_joint_states",
                                                                 "right_arm_joint_states", "right_ee_joint_states")], axis=1)
        rj = np.asarray([r["joints"] for r in REC])
        m = min(len(rj), len(st))
        gap = float(np.abs(rj[:m] - st[:m]).max()) if m else None
        summary[str(i)] = dict(seed=seeds[i], success=ok, error=err, frames=len(REC), hdf5_frames=len(st), max_joint_gap=gap)
        with gzip.open(dst, "wt") as f:
            json.dump({"seed": seeds[i], "success": ok, "entity_names": NAMES, "frames": REC}, f)
        json.dump(summary, open(summ_path, "w"), indent=1)
        print(task, i, summary[str(i)], flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 50)
