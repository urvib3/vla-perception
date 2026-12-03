# Status (keep current, newest last)
- 2026-12-01: harness built (scripts/ws_live.py edits + live state, ws_mask_eval_run.py client + recorder, ws_mask_eval_job.sh,
  ws_mask_preview*.py/sh, ws_mask_export_site.py viewer builder -> site/mask_viewer.html, ws_mask_aggregate.py McNemar).
- 2026-12-02: user chose the RANDOMIZED setting (task config ws_randomized = demo_randomized always on) as the main split;
  clean = reference (raw + best few). 10 techniques: raw, plain_bg, dim, tint, box, outline_labels, grasp_dot, goal_dot,
  hide_done, hide_distractors. 10 tasks, 50 seeds each.
  - Preview 7319627 (rand, 4 tasks) showed hide_distractors hid nothing: RoboTwin empties env.cluttered_objs. FIXED in
    ws_live.Scene (clutter = every other named entity). Earlier fixes: clean_background_rate, static pad counted as grasped,
    label readability, dim 35%, plain_bg = clean-scene colours, bigger dots.
  - User said the first preview "looks terrible"; the raw RoboTwin clean look matches the training data (checked).
- NEXT: (1) rerun the preview (ws_mask_preview_job.sh TASK:300000:rand ...) and SHOW the user the images
  (/scratch2/ubhuwani/tmp/ws_preview/<task>_300000_rand/<tech>_<k>.jpg); (2) 2-seed policy test of ws_mask_eval_job.sh to
  measure time/episode; (3) with the user's OK, the full run (one job per task x ~3 techniques), then export the viewer.
- 2026-12-02 (later): coordinator: perception is now the user's MAIN paper (diagnose -> fix; see top of docs/PLAN.md).
  Step 2 (failure attribution by rewind + rerun) is design only until the user OKs it.
  - Preview rerun submitted: job 7320527 (4 tasks, seed 300000, rand) -> /scratch2/ubhuwani/tmp/ws_preview/<task>_300000_rand_v2/
    (WS_PREVIEW_TAG makes preview dirs versioned; the first preview is kept).
- NEXT: show the user the v2 preview images (check hide_distractors now hides clutter); then the 2-seed timing test.
- 2026-12-02 (later): user asked for a clear perception test and one policy per scene type (randomized, cluttered), trained
  like the clean exp16 control. Proposal written in docs/PLAN.md; awaiting the user's OK before collecting demos.
