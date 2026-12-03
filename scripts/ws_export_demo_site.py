"""Export one Exp 16 demo for the mock live-state interface page (world_state/site).

  python ws_export_demo_site.py TASK EP [STRIDE=3]
  -> world_state/site/data/<task>_ep<EP>/frame_<k>.jpg   (head | left wrist | right wrist strip)
     world_state/site/data/<task>_ep<EP>/state.json       per exported frame: objects (display name, xyz cm, yaw, held,
                                                          head-camera pixel of the object centre), tcp positions, instruction.
Object state = the replayed ground truth (poses_v2); text = ws_common.state_text (what arm S would read).
"""
import gzip
import json
import os
import sys

import cv2
import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ws_common import display_names, held_by, state_text, yaw_deg  # noqa: E402

EXP16 = "/scratch2/ubhuwani/robotwin/data/experiments/exp16/exp16_oracle"
POSES = "/scratch2/ubhuwani/robotwin/data/experiments/world_state/poses_v2"
SITE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "site", "data")


def dec(b):
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)


def project(K, E, p):
    """World point -> head-camera pixel. The saved extrinsic is the OpenGL camera-to-world pose (columns: right, up, back;
    translation = camera position, matches the embodiment config), so OpenCV rows are [right, -up, -back]."""
    R, t = E[:3, :3], E[:3, 3]
    c = np.stack([R[:, 0], -R[:, 1], -R[:, 2]]) @ (np.asarray(p) - t)
    if c[2] <= 1e-3:
        return None
    uv = K @ c
    return [round(float(uv[0] / uv[2]), 1), round(float(uv[1] / uv[2]), 1)]


def main(task, ep, stride=3):
    out = os.path.abspath(f"{SITE}/{task}_ep{ep}")
    os.makedirs(out, exist_ok=True)
    r = json.load(gzip.open(f"{POSES}/{task}/ep{ep}.json.gz", "rt"))
    names = display_names(r["entity_names"])
    h = h5py.File(f"{EXP16}/{task}/aloha_agilex/data/episode_{ep:07d}.hdf5", "r")
    n = len(h["vision/cam_head/colors"])
    instr = json.loads(h["instructions"][()])[0]
    K, E = h["vision/cam_head/intrinsic_matrix"][0].astype(float), h["vision/cam_head/extrinsics_matrix"][0].astype(float)
    frames = []
    for k, t in enumerate(range(0, n, stride)):
        head = dec(h["vision/cam_head/colors"][t])
        lw = dec(h["vision/cam_left_wrist/colors"][t])
        rw = dec(h["vision/cam_right_wrist/colors"][t])
        H, W = head.shape[:2]
        small = [cv2.resize(x, (W // 2, H // 2)) for x in (lw, rw)]
        strip = np.vstack([head, np.hstack(small)])
        cv2.imwrite(f"{out}/frame_{k:03d}.jpg", strip, [cv2.IMWRITE_JPEG_QUALITY, 80])
        f = r["frames"][t]
        objs = []
        for a, p in f["objects"].items():
            objs.append(dict(name=names.get(a, a), x=round(p[0] * 100, 1), y=round(p[1] * 100, 1), z=round(p[2] * 100, 1),
                             yaw=yaw_deg(p[3:7]), held=held_by(a, f["contacts"]), px=project(K, E, np.array(p[:3]))))
        frames.append(dict(t=t, objects=sorted(objs, key=lambda o: o["name"]), text=state_text(f, r["entity_names"]),
                           left_tcp=[round(v * 100, 1) for v in f["left_tcp"][:3]],
                           right_tcp=[round(v * 100, 1) for v in f["right_tcp"][:3]]))
    json.dump(dict(task=task, episode=ep, instruction=instr, image_w=W, image_h=H, fps=15 / stride, frames=frames),
              open(f"{out}/state.json", "w"))
    print("wrote", out, len(frames), "frames", W, H)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 3)
