"""Masking prelim (world_state/docs/PRELIM_MASKING.md): live scene state + the 10 image edits, applied to all 3 cameras.

Everything here is ORACLE (sim segmentation, sim poses, the scripted expert's own grasp/release points at the same seed): the
prelim measures the ceiling of each edit, not perception quality.

Pieces
- Scene(env): classifies every rendered entity (per_scene_id) as task object (by env attribute), robot, clutter or background.
- ExpertCues: during the expert's play_once at the same seed, records per task object (in expert order)
    grasp  = gripper TCP in the object's frame when both fingers of one arm first hold it,
    press  = TCP in the object's frame at first single-finger touch (objects never held: bell, switch),
    goal   = world position of the object when released (or at the end); for articulated / static objects, the TCP position.
- Live state (live_state): held-by per object (both finger links in contact), done flags, current target = first object in
  expert order that is not done, its grasp/goal points, the goal object (task object nearest the goal point).
- edit(technique, ...): returns the 3 edited RGB images + the overlay record (pixel positions per camera) for the recorder.
"""
import math
import re

import cv2
import numpy as np

NOT_OBJECTS = {"robot", "table", "wall", "scene", "cameras", "viewer", "cluttered_obj"}
FINGERS = {"L": ("fl_link7", "fl_link8"), "R": ("fr_link7", "fr_link8")}
CAMS = {"cam_head": "head_camera", "cam_left_wrist": "left_camera", "cam_right_wrist": "right_camera"}
TECHNIQUES = ["raw", "plain_bg", "dim", "tint", "box", "outline_labels", "grasp_dot", "goal_dot", "hide_done",
              "hide_distractors"]
# Splits (task configs): rand = ws_randomized (RoboTwin demo_randomized: clutter + random table/wall textures + random light +
# table height, always on), the main split; clean = demo_clean (the training distribution of arm A), reference only.
SPLITS = {"rand": "ws_randomized", "clean": "demo_clean"}
GREY = np.array([128, 128, 128], np.float32)
# plain_bg paints background pixels with the CLEAN scene's colours (= arm A's training look), measured on exp16 demo frames
CLEAN_COLOR = {"table": (255, 253, 254), "wall": (223, 207, 207)}
GREEN = np.array([0, 255, 0], np.float32)
DONE_DIST = 0.05  # m: a released rigid object within this of its expert goal position is done


def eid(e):
    return getattr(e, "per_scene_id", None) or e.name


def _ents_of(v):
    """sapien entities of a RoboTwin Actor / ArticulationActor wrapper (or a raw entity)."""
    if hasattr(v, "get_link_dict"):
        return [l.entity for l in v.get_link_dict().values()]
    a = getattr(v, "actor", v)
    return [a]


def task_attrs(env):
    return {k: v for k, v in vars(env).items() if k not in NOT_OBJECTS and callable(getattr(v, "get_pose", None))}


def pose_mat(p):
    """sapien.Pose -> 4x4."""
    return p.to_transformation_matrix()


class Scene:
    def __init__(self, env):
        self.attrs = task_attrs(env)
        self.attr_ids, self.id2attr, self.names = {}, {}, {}
        for k, v in self.attrs.items():
            try:
                ents = _ents_of(v)
            except Exception:  # noqa: BLE001
                continue
            self.attr_ids[k] = {eid(e) for e in ents}
            for e in ents:
                self.id2attr[eid(e)] = k
            self.names[k] = [e.name for e in ents]
        self.articulated = {k for k, v in self.attrs.items() if hasattr(v, "get_link_dict")}
        self.robot_ids = set()
        for art in (getattr(env.robot, "left_entity", None), getattr(env.robot, "right_entity", None)):
            if art is not None:
                self.robot_ids |= {eid(l.entity) for l in art.get_links()}
        self.clutter_ids = set()
        for o in getattr(env, "cluttered_objs", []) or []:
            try:
                self.clutter_ids |= {eid(e) for e in _ents_of(o)}
            except Exception:  # noqa: BLE001
                pass
        self.task_ids = set().union(*self.attr_ids.values()) if self.attr_ids else set()
        self.all_entities = {eid(e): e.name for e in env.scene.get_entities()}
        self.wall_ids = {i for i, n in self.all_entities.items() if n == "wall"}
        # RoboTwin empties env.cluttered_objs after placing clutter, so clutter = every other named scene entity
        bg = {"", "ground", "wall", "table"}
        self.clutter_ids |= {i for i, n in self.all_entities.items()
                             if i not in self.task_ids | self.robot_ids and n not in bg and "camera" not in n}
        self.display = display_names(self.names)

    def ent_name(self, e):
        return self.id2attr.get(eid(e), e.name)

    def describe(self):
        bg = {i: n for i, n in self.all_entities.items() if i not in self.task_ids | self.robot_ids | self.clutter_ids}
        return {"task": {k: sorted(map(int, v)) for k, v in self.attr_ids.items()}, "robot_n": len(self.robot_ids),
                "clutter_n": len(self.clutter_ids), "background": {int(i): n for i, n in bg.items()},
                "articulated": sorted(self.articulated), "display": self.display}


def display_names(names):
    base = {k: (re.sub(r"^\d+_", "", v[0]).replace("_", " ") if len(v) == 1 and v[0] != k else k.replace("_", " "))
            for k, v in names.items()}
    groups = {}
    for k in sorted(base):
        groups.setdefault(base[k], []).append(k)
    return {k: (f"{n} {g.index(k) + 1}" if len(g) > 1 else n) for n, g in groups.items() for k in g}


def contacts(env, scene):
    return {tuple(sorted((scene.ent_name(c.bodies[0].entity), scene.ent_name(c.bodies[1].entity))))
            for c in env.scene.get_contacts() if c.points}


def touching(attr, cts):
    return {b if a == attr else a for a, b in cts if attr in (a, b)}


def held_arm(attr, cts):
    t = touching(attr, cts)
    for arm, f in FINGERS.items():
        if all(x in t for x in f):
            return arm
    return None


def touch_arm(attr, cts):
    t = touching(attr, cts)
    for arm, f in FINGERS.items():
        if any(x in t for x in f):
            return arm
    return None


def tcp(env, arm):
    return np.asarray((env.robot.get_left_tcp_pose() if arm == "L" else env.robot.get_right_tcp_pose())[:3], float)


def to_local(env, scene, attr, p):
    M = pose_mat(scene.attrs[attr].get_pose())
    return (np.linalg.inv(M) @ np.r_[p, 1])[:3]


def to_world(env, scene, attr, q):
    return (pose_mat(scene.attrs[attr].get_pose()) @ np.r_[q, 1])[:3]


def pos(scene, attr):
    return np.asarray(scene.attrs[attr].get_pose().p, float)


class ExpertCues:
    """Filled while the expert runs (call step() after every move()); read by the policy episode at the same seed."""

    def __init__(self, env):
        self.scene = Scene(env)
        self.start = {k: pos(self.scene, k) for k in self.scene.attrs}
        self.order, self.cue = [], {}  # cue[attr] = {kind: grasp|press, local: [3], goal: [3] | None, arm}
        self.held = {}
        self.moved = {k: 0.0 for k in self.scene.attrs}  # max displacement during the expert run (static fixtures stay 0)

    def step(self, env):
        s = self.scene
        cts = contacts(env, s)
        for k in s.attrs:
            self.moved[k] = max(self.moved[k], float(np.linalg.norm(pos(s, k) - self.start[k])))
        now = {k: held_arm(k, cts) for k in s.attrs}
        for k, arm in now.items():
            if arm and not self.held.get(k):  # new grasp
                c = self.cue.setdefault(k, {"kind": "grasp", "local": None, "goal": None, "arm": arm})
                if c["kind"] != "grasp" or c["local"] is None:
                    c.update(kind="grasp", local=to_local(env, s, k, tcp(env, arm)).tolist(), arm=arm)
                if k not in self.order:
                    self.order.append(k)
            if not arm and self.held.get(k):  # release
                self._goal(env, k, self.held[k])
            if not arm and k not in self.cue:
                ta = touch_arm(k, cts)
                if ta:
                    self.cue[k] = {"kind": "press", "local": to_local(env, s, k, tcp(env, ta)).tolist(), "goal": None, "arm": ta}
                    self.order.append(k)
        self.held = {k: a for k, a in now.items() if a}

    def _goal(self, env, k, arm):
        s = self.scene
        rigid_moved = k not in s.articulated and np.linalg.norm(pos(s, k) - self.start[k]) > 0.02
        self.cue[k]["goal"] = (pos(s, k) if rigid_moved else tcp(env, arm)).round(4).tolist()
        self.cue[k]["goal_kind"] = "object" if rigid_moved else "tcp"

    def finish(self, env):
        for k, arm in self.held.items():
            if self.cue.get(k, {}).get("goal") is None:
                self._goal(env, k, arm)
        # a "grasp" of a rigid object that never moved is a finger resting on a fixture (e.g. the mouse pad): not a stage
        self.cue = {k: c for k, c in self.cue.items()
                    if c["kind"] != "grasp" or k in self.scene.articulated or self.moved[k] > 0.01}
        self.order = [k for k in self.order if k in self.cue]
        if any(c["kind"] == "grasp" for c in self.cue.values()):  # press cues only for press-only tasks (bell, switch);
            self.cue = {k: c for k, c in self.cue.items() if c["kind"] == "grasp"}  # else they are incidental finger brushes
            self.order = [k for k in self.order if k in self.cue]
        return {"order": self.order, "cue": self.cue}


class Live:
    """Per policy episode: tracks held / done and picks the current target."""

    def __init__(self, env, cues):
        self.scene = Scene(env)
        self.cues = cues or {"order": [], "cue": {}}
        self.order = [k for k in self.cues["order"] if k in self.scene.attrs]
        self.ever = set()
        self.done = set()

    def update(self, env):
        s, cue = self.scene, self.cues["cue"]
        cts = contacts(env, s)
        held = {k: held_arm(k, cts) for k in self.order}  # only objects the expert actually manipulated
        held = {k: a for k, a in held.items() if a}
        for k in s.attrs:
            if k in held or (cue.get(k, {}).get("kind") == "press" and touch_arm(k, cts)):
                self.ever.add(k)
        for k in self.order:
            c = cue[k]
            if k in held or k not in self.ever:
                continue
            if c["kind"] == "press":
                self.done.add(k)
            elif c.get("goal") is not None and c.get("goal_kind") == "object":
                if np.linalg.norm(pos(s, k)[:2] - np.asarray(c["goal"])[:2]) < DONE_DIST:
                    self.done.add(k)
                else:
                    self.done.discard(k)
            else:
                self.done.add(k)
        target = next((k for k in self.order if k not in self.done), None)
        st = {"held": held, "done": sorted(self.done), "target": target, "grasp": None, "goal": None, "goal_obj": None}
        if target:
            c = cue[target]
            if c.get("local") is not None and target not in held:
                st["grasp"] = to_world(env, s, target, np.asarray(c["local"])).tolist()
            if c.get("goal") is not None:
                g = np.asarray(c["goal"])
                st["goal"] = g.tolist()
                others = [(np.linalg.norm(pos(s, k)[:2] - g[:2]), k) for k in s.attrs if k != target]
                if others:
                    d, k = min(others)
                    st["goal_obj"] = k if d < 0.2 else None
        return st


# ---------------------------------------------------------------- rendering helpers

def seg_ids(env):
    """{cam_key: HxW int array of entity per_scene_id} for the 3 policy cameras (pictures already taken by get_obs)."""
    cams = env.cameras
    objs = {"cam_left_wrist": cams.left_camera, "cam_right_wrist": cams.right_camera}
    for c, n in zip(cams.static_camera_list, cams.static_camera_name):
        if n == "head_camera":
            objs["cam_head"] = c
    return {k: np.asarray(c.get_picture("Segmentation"))[..., 1].astype(np.int64) for k, c in objs.items()}


def render_without(env, ids):
    """Re-render the 3 policy cameras with the entities in `ids` invisible (still physical), then restore visibility."""
    import sapien

    comps = []
    for e in env.scene.get_entities():
        if eid(e) in ids:
            rb = e.find_component_by_type(sapien.render.RenderBodyComponent)
            if rb is not None:
                comps.append((rb, rb.visibility))
                rb.visibility = 0.0
    try:
        env._update_render()
        env.cameras.update_picture()
        rgb = env.cameras.get_rgb()
    finally:
        for rb, v in comps:
            rb.visibility = v
        env._update_render()  # leave the cameras showing the normal scene again
        env.cameras.update_picture()
    return {k: np.asarray(rgb[n]["rgb"]) for k, n in CAMS.items() if n in rgb}


def project(K, E, p):
    c = np.asarray(E)[:3, :3] @ np.asarray(p) + np.asarray(E)[:3, 3]
    if c[2] <= 1e-3:
        return None
    uv = np.asarray(K) @ c
    return [round(float(uv[0] / uv[2]), 1), round(float(uv[1] / uv[2]), 1)]


def _blend(img, mask, color, a):
    out = img.astype(np.float32)
    out[mask] = (1 - a) * out[mask] + a * color
    return out.clip(0, 255).astype(np.uint8)


def _bbox(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def _dot(img, uv, color):
    if uv is None:
        return False
    h, w = img.shape[:2]
    u, v = int(round(uv[0])), int(round(uv[1]))
    if not (0 <= u < w and 0 <= v < h):
        return False
    cv2.circle(img, (u, v), 7, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (u, v), 5, color, -1, cv2.LINE_AA)
    return True


def edit(tech, env, live, st, vision):
    """vision: xpl_obs['vision'] (cam -> {'color','intrinsic_matrix','extrinsics_matrix'}). Returns ({cam: rgb}, record)."""
    s = live.scene
    rec = {"tech": tech, "cams": {}}
    imgs = {k: np.ascontiguousarray(np.asarray(vision[k]["color"])) for k in CAMS if k in vision}
    if tech == "raw":
        return imgs, rec
    if tech in ("hide_done", "hide_distractors"):
        hide = set().union(*[s.attr_ids[k] for k in st["done"] if k in s.attr_ids]) if tech == "hide_done" else s.clutter_ids
        rec["hidden"] = sorted(st["done"]) if tech == "hide_done" else len(s.clutter_ids)
        if not hide:
            return imgs, rec
        return render_without(env, hide), rec
    seg = seg_ids(env)
    tgt = s.attr_ids.get(st["target"], set()) if st["target"] else set()
    goal_ids = s.attr_ids.get(st["goal_obj"], set()) if st["goal_obj"] else set()
    for k, img in imgs.items():
        ids = seg[k]
        K, E = vision[k]["intrinsic_matrix"], vision[k]["extrinsics_matrix"]
        r = {}
        if tech == "plain_bg":  # background (table, wall, ground, sky) -> flat clean-scene colours; objects untouched
            img = img.copy()
            fg = np.isin(ids, list(s.task_ids | s.robot_ids | s.clutter_ids))
            wall = np.isin(ids, list(s.wall_ids))
            img[~fg & wall] = CLEAN_COLOR["wall"]
            img[~fg & ~wall] = CLEAN_COLOR["table"]
        elif tech == "dim":
            m = ~np.isin(ids, list(tgt | goal_ids | s.robot_ids))
            img = _blend(img, m, GREY, 0.35)
        elif tech == "tint" and tgt:
            img = _blend(img, np.isin(ids, list(tgt)), GREEN, 0.45)
        elif tech == "box" and tgt:
            b = _bbox(np.isin(ids, list(tgt)))
            if b:
                img = img.copy()
                cv2.rectangle(img, (b[0] - 2, b[1] - 2), (b[2] + 2, b[3] + 2), (0, 255, 0), 2)
                r["box"] = b
        elif tech == "outline_labels":
            img = img.copy()
            r["labels"] = {}
            for a, aid in s.attr_ids.items():
                m = np.isin(ids, list(aid)).astype(np.uint8)
                if m.sum() < 20:
                    continue
                cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(img, cs, -1, (0, 160, 255), 2, cv2.LINE_AA)
                b = _bbox(m.astype(bool))
                txt = s.display.get(a, a)
                (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
                x0, y0 = b[0], max(th + 4, b[1] - 3)
                cv2.rectangle(img, (x0 - 1, y0 - th - 3), (x0 + tw + 2, y0 + 2), (20, 24, 30), -1)
                cv2.putText(img, txt, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
                r["labels"][a] = b
        elif tech == "grasp_dot" and st["grasp"] is not None:
            img = img.copy()
            uv = project(K, E, st["grasp"])
            if _dot(img, uv, (255, 40, 40)):
                r["grasp"] = uv
        elif tech == "goal_dot" and st["goal"] is not None:
            img = img.copy()
            uv = project(K, E, st["goal"])
            if _dot(img, uv, (40, 120, 255)):
                r["goal"] = uv
        imgs[k] = img
        rec["cams"][k] = r
    return imgs, rec


def obj_rows(scene):
    out = {}
    for k, v in scene.attrs.items():
        p = v.get_pose()
        w, x, y, z = p.q
        out[k] = [round(float(p.p[0]), 4), round(float(p.p[1]), 4), round(float(p.p[2]), 4),
                  round(math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))]
    return out
