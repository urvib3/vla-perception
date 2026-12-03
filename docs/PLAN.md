# MAIN PAPER (2026-12-02, from the coordinator): diagnose -> fix
Perception is now the user's main paper. The live world state:
1. tells, for each failure, whether the VLA **saw/attended wrong** (perception) or **acted wrong** (control). The user specifically
   values this "thinking wrong vs manipulation wrong" distinction, which the interface makes visible;
2. fixes the perception failures by editing what the frozen π0.5 sees.

Order:
1. **Masking sweep** (docs/PRELIM_MASKING.md, randomized split): verify the clutter fix with a preview and show the user, then a
   2-seed timing test, then the full run with the user's OK.
2. **Failure attribution by intervention** (design only; needs the user's OK before code or jobs):
   - take arm A's failures on the randomized split; rewind ~2 s before each failure. This needs SAPIEN full-state save/restore
     mid-episode, so check feasibility first;
   - rerun each 5x (same-seed reruns flip ~40%) under raw vs the best edits vs perfect hiding;
   - fixed by edits = perception failure; still fails = control. Report the split per task and per scene type;
   - validate with injected faults (wrong target tint, shifted goal dot), which must come out labelled perception.
3. **Later:** real perception (SAM 3) in place of oracle masks; human one-entry edits.


## Proposal (2026-12-02, user): one policy per scene type, trained the same way (needs the user's OK)
- Already have: **clean** = exp16_mt_control @5000 (50 tasks x 50 clean demos, LR 5e-6 cosine, batch 16, EMA 0.99).
- Add: **randomized** (task config demo_randomized: random background, lights, table height) and **cluttered** (ws_clutter:
  clutter on, clean look otherwise). Same 50 tasks x 50 demos, same seeds-style collection as exp16, same recipe, 5000 steps.
- Cost per split: collection ~27 min/task on 1 GPU (exp16) = ~22 GPU-h; conversion to LeRobot; training 2 GPUs, <=16 h.
- Why: a policy trained on the scene type separates "never saw this kind of scene" from a real perception failure, so the
  perception test is clean. Eval each policy on its own split (and cross-split), paired seeds 300000+.

---

# World state as VLA input: prelim plan (2026-11-30)

## Claim
A π0.5 policy that reads an explicit 3D object state (Waymo-style), written as text, is more robust than the same policy reading
images only. Step 1 uses the sim's true state as an **upper bound**. Step 2 swaps in perceived state (SAM 3 + depth).

## Arms (same data, same recipe; the only difference is the prompt text)
- **A**: plain π0.5. This is the existing Exp 16 control checkpoint at step 5000: `exp16/checkpoints/exp16_mt_control/mt_control/5000`.
  - Base: the RoboTwin π0.5 checkpoint.
  - Data: all 50 tasks × 50 clean demos.
  - Recipe: LR 5e-6 cosine (warmup 200), batch 16, EMA 0.99.
- **S**: identical config, plus a state line appended to the prompt every frame. Trained 5000 steps on the same schedule, so its LR
  path matches A's step for step.
  - The state line is `Objects: <name> x y z cm, yaw deg, held=L/R/-; ...`.
  - Positions are in the world frame, with whole-centimetre values.
  - Objects are the task's own actors (as in Exp 6 `_signals`).
  - held means the object is in contact with that arm's gripper links.

## Data
- Exp 16 demos: 50 tasks × 50, at `exp16/exp16_oracle/<task>`. They have no object poses.
- To recover the poses: replay each demo's saved `_traj_data` with the same seed, logging object poses and contacts at every saved
  frame, with no rendering.
- Alignment check: the replayed joint state must match the hdf5 `state` at every frame.

## Test splits (eval: A vs S, same fixed seeds, no expert filtering)
| # | Split | How | Phase |
|---|---|---|---|
| 0 | clean | exp16 eval seeds, as trained | 1 |
| 1 | clutter + same-looking objects | `cluttered_table: true` | 1 |
| 2 | camera shift | `random_head_camera_dis` > 0 | 1 |
| 3 | precision | final placement error from logged poses on split 0 (no extra rollouts) | 1 |
| 4 | hidden object | occluder over the next object | 2 |
| 5 | missed grasp | open the gripper once mid-carry | 2 |

- Prediction: on split 0, S ≈ A. The gap S − A grows on splits 1–5.
- Shuffle check: S is given another seed's state, and success should drop.

## Checklist
- [x] Design agreed (GT first; all 50 tasks; low LR, short fine-tune)
- [x] A identified: exp16 control @5000, no extra training
- [x] `ws_replay_poses.py`: replay demos and log poses and contacts
- [x] Debug replay (job 7209086): joints match the hdf5 to 5e-5 from frame 0; the replay has 1 extra trailing frame (truncated). Fixed held-by ambiguity: two `071_can` meshes now resolve to their attribute names (`poses_v2`)
- [x] Replay all 50 tasks: 2500/2500 episodes, all aligned
- [x] State table v2 (`state_table_v2.json.gz`): held = both fingers; readable names (can 1, can 2); max 161 chars
- [x] openpi: `training/ws_state.py` + config `ws_mt_state` (backup `config.py.pre_ws_bak`)
- [ ] Train S, 5000 steps (show the sbatch first)
- [ ] Eval harness: append the live GT state to the prompt each step (S only)
- [ ] Eval phase 1: splits 0–3, A and S, 10 seeds × 50 tasks
- [ ] Phase 2 splits (4, 5)
- [ ] Step 2: perceived state
