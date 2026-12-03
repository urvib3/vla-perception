"""World-state prelim: the ONE function that turns logged signals into the state text, used for training (ws_state_table.py)
and live at eval (ws_eval_run.py), so both see the identical format.

  Objects: <name> x=<cm> y=<cm> z=<cm> yaw=<deg> held=<L|R|->; ...

Positions: world frame, whole cm. yaw: rotation about world z, whole degrees. held: the object is in contact with that arm's
both finger links (GRIPPER_LINKS). Names: display_names(). Sorted by name.
"""
import math
import re

# Gripper link entity names per arm; filled from the debug replay's contact pairs (see PLAN.md). Matched as regexes.
GRIPPER_LINKS = {"L": ("fl_link7", "fl_link8"), "R": ("fr_link7", "fr_link8")}  # the two finger links of each arm
# Large static / fixture objects that never move are still listed: the policy should see the target container too.


def yaw_deg(q):
    w, x, y, z = q
    return round(math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))


def held_by(name, contacts):
    """v2: held = in contact with BOTH finger links of one arm (v1 = any finger link, which marked brushed containers as held)."""
    touching = {b if a == name else a for a, b in contacts if name in (a, b)}
    for arm, fingers in GRIPPER_LINKS.items():
        if all(f in touching for f in fingers):
            return arm
    return "-"


def display_names(entity_names):
    """attr -> readable name: the mesh name without its number prefix (071_can -> can) for single-body objects, else the
    attribute name; duplicates numbered in attribute order (can 1, can 2)."""
    base = {}
    for k in sorted(entity_names):
        ents = entity_names[k]
        base[k] = re.sub(r"^\d+_", "", ents[0]).replace("_", " ") if len(ents) == 1 and ents[0] != k else k.replace("_", " ")
    counts = {}
    for k in sorted(base):
        counts.setdefault(base[k], []).append(k)
    return {k: (f"{n} {v.index(k) + 1}" if len(v) > 1 else n) for n, v in counts.items() for k in v}


def state_text(sig, entity_names=None):
    """sig: {"objects": {attr: [x,y,z,qw,qx,qy,qz]}, "contacts": [[a, b], ...]} (contacts name task objects by attribute);
    entity_names: {attr: [entity names]} from the replay / live env, used only for readable names."""
    names = display_names(entity_names or {k: [k] for k in sig["objects"]})
    parts = []
    for k in sorted(sig["objects"], key=lambda k: names.get(k, k)):
        p = sig["objects"][k]
        parts.append(f"{names.get(k, k)} x={round(p[0] * 100)} y={round(p[1] * 100)} z={round(p[2] * 100)} yaw={yaw_deg(p[3:7])} "
                     f"held={held_by(k, sig['contacts'])}")
    return "Objects: " + "; ".join(parts)
