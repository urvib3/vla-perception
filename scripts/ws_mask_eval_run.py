"""Masking prelim eval client: the Exp 16 harness (exp16_eval_run: fixed seeds, fixed prompts, no expert filtering, H=25,
arm A = exp16_mt_control @5000) plus one image edit (WS_TECH, see ws_live.TECHNIQUES) on all 3 cameras, and a recorder.

Flow per seed: the expert runs first (as in Exp 16); ws_live.ExpertCues records its grasp / press / goal points. The policy
episode then runs; every policy query (the only observation the server uses) gets the live state + the edit, just before
get_action. Intermediate update_obs calls are held back (the Pi_05 server only keeps the latest observation).

Recording, per seed -> $WS_REC/seed_<s>.npz (+ .r<n> if re-run; never overwritten):
  jpeg/offsets      : the EDITED images the VLA saw at each query, order (query, cam_head, cam_left_wrist, cam_right_wrist)
  meta (json str)   : tech, task, seed, instruction, success, expert cues, scene classes, per-query live state + overlay pixels,
                      per-step rows (object xyz+yaw, both TCPs, gripper values, held-by)
Env: everything exp16_eval_run needs, plus WS_TECH, WS_REC.
"""
import json
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/scratch2/ubhuwani/robotwin/execution_horizon")
sys.path.insert(0, HERE)
import exp16_eval_run as X16  # noqa: E402  (applies the Exp 16/7/6/3/1 patches to eval_policy_xpolicylab)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import ws_live as L  # noqa: E402

E = X16.E
TECH = os.environ["WS_TECH"]
assert TECH in L.TECHNIQUES, TECH
REC = os.environ["WS_REC"]
os.makedirs(REC, exist_ok=True)
_S = {"env": None, "expert": None, "cues": None, "live": None, "pending": None, "queries": [], "jpgs": [], "rows": [],
      "errors": 0}


def _reset_episode():
    _S.update(live=None, pending=None, queries=[], jpgs=[], rows=[], errors=0)


def class_decorator(task_name):
    env = _decorate(task_name)
    cls = type(env)
    if not getattr(cls, "_ws_wrapped", False):
        play, move, act = cls.play_once, cls.move, cls.take_action

        def play_once(self, *a, **k):
            _S["expert"], _S["cues"] = None, None
            try:
                _S["expert"] = L.ExpertCues(self)
            except Exception as e:  # noqa: BLE001
                print(f"ws: expert cue setup failed: {e!r}")
            try:
                return play(self, *a, **k)
            finally:
                if _S["expert"] is not None:
                    try:
                        _S["cues"] = _S["expert"].finish(self)
                    except Exception as e:  # noqa: BLE001
                        print(f"ws: expert cue finish failed: {e!r}")
                _S["expert"] = None

        def move_(self, *a, **k):
            out = move(self, *a, **k)
            if _S["expert"] is not None:
                try:
                    _S["expert"].step(self)
                except Exception as e:  # noqa: BLE001
                    print(f"ws: expert cue step failed: {e!r}")
            return out

        def take_action(self, *a, **k):
            lv = _S["live"]
            if lv is not None and self.take_action_cnt != self.step_lim and not self.eval_success:
                try:
                    cts = L.contacts(self, lv.scene)
                    held = {o: h for o in lv.scene.attrs if (h := L.held_arm(o, cts))}
                    _S["rows"].append({"t": int(self.take_action_cnt), "obj": L.obj_rows(lv.scene),
                                       "ltcp": np.round(self.robot.get_left_tcp_pose()[:3], 4).tolist(),
                                       "rtcp": np.round(self.robot.get_right_tcp_pose()[:3], 4).tolist(),
                                       "grip": [round(float(self.robot.get_left_gripper_val()), 3),
                                                round(float(self.robot.get_right_gripper_val()), 3)],
                                       "held": held})
                except Exception as e:  # noqa: BLE001
                    if not _S["errors"]:
                        print(f"ws: row logging failed: {e!r}")
                    _S["errors"] += 1
            return act(self, *a, **k)

        cls.play_once, cls.move, cls.take_action, cls._ws_wrapped = play_once, move_, take_action, True
    _S["env"] = env
    return env


def _query(call, a, k):
    obs, env, lv = _S["pending"], _S["env"], _S["live"]
    _S["pending"] = None
    if obs is None:
        return call(*a, **k)
    q = {"t": int(env.take_action_cnt)}
    try:
        st = lv.update(env)
        imgs, rec = L.edit(TECH, env, lv, st, obs["vision"])
        for cam, img in imgs.items():
            obs["vision"][cam]["color"] = img
        q.update(state=st, overlay=rec)
    except Exception as e:  # noqa: BLE001  never silently: counted and stored per query
        q["edit_error"] = f"{type(e).__name__}: {e}"
        print(f"ws: edit failed at t={q['t']}: {traceback.format_exc()}")
    for cam in L.CAMS:
        if cam in obs["vision"]:
            ok, j = cv2.imencode(".jpg", np.asarray(obs["vision"][cam]["color"])[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
            _S["jpgs"].append(j.tobytes())
    _S["queries"].append(q)
    call(func_name="update_obs", obs=obs)
    return call(*a, **k)


def prepare(model_client, task_name, seed, instruction, action_type):
    out = _prepare(model_client, task_name, seed, instruction, action_type)
    _reset_episode()
    env = _S["env"]
    _S["live"] = L.Live(env, _S.pop("cues", None))
    _S["cues"] = None
    _S["meta"] = {"tech": TECH, "task": task_name, "seed": int(seed), "instruction": instruction,
                  "cues": _S["live"].cues, "scene": _S["live"].scene.describe()}
    if not getattr(model_client, "_ws_wrapped", False):
        call = model_client.call

        def wrapped(*a, **k):
            fn = k.get("func_name", a[0] if a else None)
            if fn == "update_obs" and _S["live"] is not None:
                _S["pending"] = k.get("obs", a[1] if len(a) > 1 else None)
                return None
            if fn in ("get_action", "get_action_batch") and _S["live"] is not None:
                return _query(call, a, k)
            return call(*a, **k)

        model_client.call, model_client._ws_wrapped = wrapped, True
    return out


def notify(model_client, task_name, seed, success):
    try:
        m = dict(_S.get("meta", {}), success=bool(success), queries=_S["queries"], rows=_S["rows"], row_errors=_S["errors"],
                 edit_errors=sum("edit_error" in q for q in _S["queries"]))
        path, n = f"{REC}/seed_{int(seed)}.npz", 1
        while os.path.exists(path):
            path, n = f"{REC}/seed_{int(seed)}.r{n}.npz", n + 1
        fr = _S["jpgs"]
        np.savez(path, jpeg=np.frombuffer(b"".join(fr), dtype=np.uint8), offsets=np.cumsum([0] + [len(f) for f in fr]),
                 meta=np.array(json.dumps(m, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))))
    except Exception as e:  # noqa: BLE001
        print(f"ws: recording failed: {e!r}")
    _reset_episode()
    return _notify(model_client, task_name, seed, success)


_decorate, _prepare, _notify = E.class_decorator, E.prepare_policy_case, E.notify_trial_end
E.class_decorator, E.prepare_policy_case, E.notify_trial_end = class_decorator, prepare, notify

if __name__ == "__main__":
    from test_render import Sapien_TEST

    Sapien_TEST()
    parsed = E.parse_args()
    parsed["eval_batch"] = False
    E.main(parsed)
