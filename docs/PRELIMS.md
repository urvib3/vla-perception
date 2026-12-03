# World state prelims: inference only, frozen π0.5 (2026-11-30)
- **Policy:** arm A, the exp16 control @5000: π0.5 on all 50 tasks. No VLA training in any prelim.
- **Env:** RoboTwin aloha-agilex, 3 cameras (head and 2 wrists), 50 Hz control.
- **Seeds:** fixed per task, never filtered by expert success. Same-seed rollouts flip about 40% of the time (Exp 11), so every
  number comes from paired seeds × 3 repeats.
- **References:** VAP 2512.20014 (frozen π0, 7 highlight styles: tint best), CGVD 2603.10340 (inpainting > flat fill), ARRO
  2505.08627, BYOVLA 2410.01971, HSC-VLA 2603.07484, MaskHarness 2609.19974, StageCraft 2603.20659.

---

## P1: how much of VLA failure is "seeing the wrong things"? A masking-style sweep with oracle masks
- **Question:** if π0.5 saw only what matters, rendered perfectly, how much of its failure disappears? Which edit style helps
  most? No one has compared styles systematically on a frozen VLA: blur, dim, crop and history masking are untested.
- **Masks:** oracle masks come from the simulator's per-actor segmentation, so this measures the ceiling of editing, not
  perception quality.
- **Arms, same seeds:**

| Arm | Non-task objects | Task objects |
|---|---|---|
| raw | as is | as is |
| hide | removed from the render (perfect inpainting; still physically present) | as is |
| black | black fill | as is |
| dim | 70% towards grey | as is |
| blur | Gaussian blur | as is |
| tint | as is | semi-transparent colour on the target (VAP's best style) |
| hide+tint | removed | target tinted |

- **Tasks and splits:** 14 tasks (12 multi-object, plus 2 single-object controls), each on a clean and a cluttered split (RoboTwin
  `cluttered_table`), 20 seeds × 3 repeats.
- **Metrics:** success; collisions with hidden objects, which is the obstacle risk; the clutter gap, (clean − clutter).
- **Main number:** the share of the clutter gap closed by the best style. This is the perception (attention) share of failures
  under distractors.
- **Prediction:**
  - hide closes ≥60% of the gap; black and blur close less (unfamiliar input); tint helps most on same-looking objects;
  - on the clean split, edits ≈ raw.
- **Kill:** no style closes ≥25% of the gap. Then distractor perception is not the bottleneck, which is still a reportable result.

## P2: does a live state beat per-frame masking? History and roles as masks
- **Question:** per-frame masking (ARRO, BYOVLA) has no memory. A live state knows what is done, which instance is which, and where
  a hidden object is. Does that matter for a frozen VLA?
- **Arms, oracle (best style from P1):**
  - **per-frame:** hide everything not named in the instruction, decided again every frame. This is a perfect ARRO.
  - **live state:** also hide objects whose role is *done*, from a per-task role table driven by state events (grasped, released,
    placed). A done object stays visible if it is the next destination, e.g. the placed bowl in stack_bowls, or if it lies near the
    arm path (obstacle).
- **Tasks:** sequential tasks with same-looking objects: blocks_ranking_rgb/size, stack_blocks_two/three, stack_bowls_two/three,
  place_cans_plasticbox, pick_dual_bottles, put_bottles_dustbin, place_dual_shoes. Controls: place_a2b_left/right.
- **Metrics:** success; re-grasps of already-done objects; "next stage never starts" (catalog family E); stage reached.
- **Prediction:** live state − per-frame ≥ 20 pp on the sequential tasks, and ≈ 0 on the controls.
- **Kill:** < 5 pp. Then history adds nothing beyond per-frame masking, and the contribution narrows to the human interface.

## P3: can a live state be built from the 3 cameras, and how much of P1/P2 survives real perception?
- **Question:** P1 and P2 use oracle masks. How good is a camera-only live state, and how much of the oracle gain does it keep?
- **Pipeline (no simulator state):**
  1. SAM 3, prompted with nouns from the instruction, on all 3 RGB cameras.
  2. Back-project each mask with depth and the known intrinsics and extrinsics to world-frame points; fuse the cameras.
  3. Per object: centroid, extent (oriented box) and yaw (PCA).
  4. Track identities across frames by 3D nearest neighbour, holding the last pose when an object is unseen.
  5. held = gripper closed and the object moves with the gripper (no contact sensing).
- **Ground truth that is free to produce in sim, per frame:**
  - 6D pose per object;
  - per-camera instance masks;
  - visible-pixel fraction (occlusion);
  - depth;
  - contacts, giving held-by;
  - gripper-object distances;
  - on/in relations from contacts.
- **Step 1, perception quality** (offline, on logged eval or demo frames for all 50 tasks):
  - detection recall and precision;
  - centroid error (cm) and yaw error;
  - ID switches per episode;
  - held-by accuracy;
  - mask IoU per camera;
  - error vs occlusion level;
  - head-only vs all 3 cameras.
- **Step 2, closed loop:** rerun the best P1 and P2 arms with perceived masks and state. Plot success against perception quality:
  1. none;
  2. head-only SAM 3;
  3. 3-camera fused;
  4. oracle.
- **Prediction:**
  - fused centroid error ≤ 2 cm for visible objects; ID switches are rare except for same-looking objects in contact;
  - perceived arms keep ≥ 70% of the oracle gain;
  - 3 cameras beat head-only on occluded objects.
- **Kill:** perceived < 30% of the oracle gain. Then perception quality, not the interface, is the open problem, which is itself
  a result.

## Order
1. Eval harness: visibility toggling plus the mask styles, using actor segmentation.
2. P1.
3. P2, which reuses the harness and adds the role table.
4. P3 step 1, offline, in parallel.
5. P3 step 2.
