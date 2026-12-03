# Masking prelim: which image edit helps a frozen VLA most? (2026-12-01)

**Question:** on the 10 hardest RoboTwin tasks, which single edit to what π0.5 sees helps most? Is perception (what it looks at)
a bottleneck at all?

**Policy:** arm A, the exp16 control @5000 (π0.5 on all 50 tasks). Frozen, no training.

**Harness:** the Exp 16 eval:
- the fixed seed list 300000+, never filtered by expert success;
- fixed prompts;
- H=25;
- seeded noise.

**Edits:**
- **Ceiling:** all masks and points are oracle, so this measures the best each edit can do.
  - Masks come from sim segmentation.
  - Points are where the scripted expert grasped or released at the same seed.
- **Where:** each edit is applied to all 3 cameras at every policy query.

## Tasks (lowest success in the task catalog)
| Task | Catalog success (%) |
|---|---|
| hanging_mug | 31 |
| click_bell | 32 |
| place_mouse_pad | 40 |
| put_object_cabinet | 40 |
| turn_switch | 52 |
| blocks_ranking_size | 53 |
| move_stapler_pad | 55 |
| stamp_seal | 58 |
| open_microwave | 64 |
| scan_object | 66 |

## Techniques (one at a time, no combinations yet)
| # | Technique | Edit | Precedent |
|---|---|---|---|
| 1 | raw | none | baseline |
| 2 | plain_bg | background (table, wall, ground) → flat grey | scene simplification |
| 3 | dim | everything except target, goal object and robot → 60% towards grey | ARRO / BYOVLA-style |
| 4 | tint | current target → 45% green | VAP (best style on frozen π0) |
| 5 | box | 2D box around the current target | VAP, GTA-VLA |
| 6 | outline_labels | outline and name label on every task object (the interface view itself) | Tesla-style overlays |
| 7 | grasp_dot | red dot at the expert's grasp or press point on the current target | RoboPoint, MOKA, PEEK |
| 8 | goal_dot | blue dot at the expert's release point for the current target | RoboPoint, MOKA |
| 9 | hide_done | objects already placed at their goal removed from the render (still physical) | new: history through masking |
| 10 | raw_clutter | none, on a cluttered table | baseline for 11 |
| 11 | hide_clutter | clutter removed from the render (still physical) | BYOVLA, CGVD (perfect inpainting) |

**Live state** (ws_live.py):
- **Target:** the first object, in the expert's order, that is not yet done.
- **Done:**
  - a rigid object is done when it is released within 5 cm of the expert's release position;
  - press objects are done after they are touched;
  - articulated objects are done after they are released.
- **Goal object:** the task object nearest the goal point.

## Scale and stats
- **Size:** 10 tasks × 11 techniques × 50 seeds = 5,500 episodes.
- **Stats:** paired by seed, McNemar test against raw; the clutter technique is compared with raw_clutter.

## Readouts
- **Per technique:** success change vs raw, overall and per task.
- **Which kind of help works:**
  - removal (plain_bg, dim, hide);
  - highlighting (tint, box, outline);
  - where to act (grasp and goal dots);
  - memory (hide_done).
- **Perception share:** the best edit's gain divided by raw's failure rate.

## Recording and viewer
- **Recording:** every episode saves the edited 3-camera images the VLA saw at each query, plus the live state and overlay pixels
  per query, plus per-step object poses, gripper positions and held-by: `mask_eval/<TAG>/<tech>/<task>/rec/seed_<s>.npz`.
- **Viewer:** `ws_mask_export_site.py TAG` builds a Tesla-style page with:
  - a success matrix;
  - for the same seed under each technique, the VLA input next to a top-down live twin.

## Caveats
- **Inherited from the expert:** grasp and goal points come from the expert. On seeds where the expert fails, they can be missing or
  wrong; this is logged as expert_ok.
- **Hide arms:** hiding renders the object invisible but it stays physical. Shadows may remain; to be checked in the preview.
- **Order:** the task catalog's success rates come from earlier rollouts; arm A's raw numbers come from this run.
