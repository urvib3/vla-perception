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
- 2026-12-02 19:40: preview v2 (7320527) OK: hide_distractors now hides the clutter; the hidden objects' shadows remain
  (shown to the user). hanging_mug seed 300000: expert failed at that seed (preview only).
- User OK'd per-scene-type policies. Collection configs configs/ws_{randomized,clutter}_collect.yml (= the eval configs
  ws_randomized / ws_clutter, save_path -> world_state/demos), job scripts/ws_collect_job.sh TASK CFG, seeds 400000+.
  Test jobs on adjust_bottle: 7325186 (randomized), 7325187 (clutter); ids in world_state/demos/collect_jobs.tsv.
- NEXT: when the test jobs save demos, submit the other 49 tasks x 2 configs; then convert to LeRobot and train
  (same recipe as exp16_mt_control; show the train sbatch first). In parallel: the 2-seed masking timing test.
- 2026-12-02 ~20:00: test collection OK (50 seeds in ~14 min each, saving). Submitted the other 49 tasks x 2 configs
  (98 jobs, one command); all 100 job ids in world_state/demos/collect_jobs.tsv.
  Permission note: CARC managed settings ignore project/user allow rules; batch submissions to keep prompts to one.
- NEXT: when collection finishes, check 50 hdf5 per task/config; write the LeRobot convert + train jobs (copy exp16's) and
  show the train sbatch to the user.
- 2026-12-02 21:15: GitHub Pages dashboard: site/index.html (progress from site/progress.json, all results from
  site/results.json; dated copy results/inventory_2026-12-02.json; deployed by .github/workflows/pages.yml). Old interface
  page -> site/interface.html. KEEP progress.json current with every piece of work; ADD new results to results.json (never
  overwrite; dated inventory copies). Inventory found: Exp 16 control/editflow evals never produced success rates (empty seed
  list); Exp 19 per-arm results (verified counts) had no write-up.
- 2026-12-02 21:40: user: the masking sweep is inference-only, so also use the base π0.5 RoboTwin ckpt (all 50 tasks).
  ws_mask_eval_job.sh now takes env WS_POLICY=exp16 (default) | base; output mask_eval/<TAG>/<POLICY>/<SPLIT>/...
  Timing test (2 seeds, click_bell, raw/tint/hide_distractors, rand): 7327224 base, 7327225 exp16.
- NEXT: read times per episode; propose the full sweep (policies x techniques x 10 tasks x 50 seeds) with its GPU-hours.
- 2026-12-02 22:25: dashboard also published as a private claude.ai artifact https://claude.ai/artifact/22QrTyCbCGVpdHx4AHrWix
  (slug 084b950f-7f4a-4a28-81f5-c9e775c0b41d; files index.html, progress.json, results.json). Republish with publish_files
  (slug + base_version) after each update, alongside the git push for GitHub Pages.
- 2026-12-02 22:50: user: FIRST test clean-trained policies (exp16 @5000 + base pi0.5 RoboTwin) on the randomized split with
  each image edit (inference only, "transferability"). Per-scene-type training ON HOLD (demo collection left running unless
  the user cancels). Searched: no published matched clean-only vs randomized pi0.5 checkpoint pair exists.
- NEXT: timing test 7327224/5 -> propose full sweep size + GPU-h to the user.
- 2026-12-02 23:00: user: ONLY pi0.5 RoboTwin (official ckpt, WS_POLICY=base) for now. Nothing else: no exp16 evals, no
  general pi0.5 base, no training. Asked the user to scancel 7327225 (exp16 timing) and, if wanted, the collection jobs.
- 2026-12-02 23:10: user: just measure success rates. Launched sweep_v1: pi0.5 RoboTwin (WS_POLICY=base), rand split,
  10 tasks x 10 techniques x 50 seeds, one job per task x technique (100 jobs, 6 h limit, resumable).
  Out: world_state/mask_eval/sweep_v1/base/rand/<tech>/<task>/episodes.jsonl; ids in mask_eval/sweep_v1_jobs.tsv.
- NEXT: when done, table of success per method x task + McNemar vs raw (ws_mask_aggregate.py, in a job); add to results.json.

## 2026-12-03 13:30 — sweep_v1 partial (3/10 tasks)
- 30/100 jobs done, 8 running, 62 pending; no crashes. 42-45 valid seeds per task (same seeds across methods).
- Pooled (click_bell, hanging_mug, place_mouse_pad; n=130): raw 15%, plain_bg 26%, dim 17%, goal_dot 15%, grasp_dot 15%,
  hide_done 13%, hide_distractors 12%, tint 11%, outline_labels 8%, box 8%.
- NEXT: unchanged — full table + McNemar vs raw when done (aggregate inside a job); add to results.json.

## 2026-12-03 15:00 — exact n=50
- n was 42–45, not 50: seeds 300000–300049 the RoboTwin expert cannot solve on randomized scenes are skipped (client.log "skip unstable").
- Added EXP3_TARGET to execution_horizon/exp3_run.py (backup exp3_run_pre_target_backup.py; default off) and WS_SEED_START/WS_POOL
  to ws_mask_eval_job.sh: draw seeds from WS_SEED_START until n episodes exist (resumes from episodes.jsonl).
- Top-up submitted for click_bell, hanging_mug, place_mouse_pad × 10 methods (WS_SEED_START=300050), ids in
  mask_eval/sweep_v1_topup_jobs.tsv. NEXT: same top-up for the other 7 tasks once their sweep jobs finish (no scancel allowed).
- Dashboard: Results tab shows only the sweep + related results; everything else in the Archive tab.

## 2026-12-03 16:30 — failure analysis (3 finished tasks) + hover images
- scripts/ws_sweep_media.py (+ ws_sweep_media_job.sh): head-cam thumbnails per task x method -> site/img/sweep/, per-episode
  trajectory features + filmstrips -> mask_eval/sweep_v1/analysis/. (Ran on login node with approval; nlp queue was full.)
- click_bell = wrong target (perception): failures never get within ~13 cm of the bell; arm goes to e.g. the toy car.
  hide_distractors leaves shadows of hidden clutter; arm reaches toward them.
- hanging_mug = control: mug grasped + lifted in all failures, left beside the rack. place_mouse_pad = placement precision
  (4–6 cm off pad); box breaks the mouse grasp.
- Related work noted: BYOVLA, ARRO, PEEK, OBEYED-VLA, CGVD, HSC-VLA, RobustVLA.

## 2026-12-04 11:30 — sweep_v1 all 100 jobs done; top-ups
- scripts/ws_sweep_table.py: first 50 seeds shared by all methods per task + McNemar vs raw -> site/results.json.
- 8 tasks in table: pooled hide_distractors 27.9% vs raw 19.6% (63 better / 32 worse, p=0.002); plain_bg 23.3% (p=0.18);
  tint 13.7% (p=0.003), box 8.0%, outline_labels 9.9% (p<0.001) worse. turn_switch hide_distractors 18->52%.
- Top-ups: 70 done; 4 preempted/IO-error retried (7357135-8); last 30 (stamp_seal, open_microwave, scan_object) pending.
- NEXT: when ws_up_ jobs are done: rerun ws_sweep_table.py + ws_sweep_media.py (in a job), final report.

## 2026-12-07 16:00 — sweep_v1 at n=50 for 8/10 tasks; live site pages
- Top-ups finished. 8 tasks have exactly n=50 shared seeds for all 10 methods. Pooled (400 paired eps): raw 20.2%,
  hide_distractors 27.5% (64/35, McNemar p=0.005), plain_bg 24.2% (p=0.14), grasp_dot 21.8%, dim 20.2%, goal_dot 17.8%,
  hide_done 17.0% (p=0.07), tint 14.2% (p=0.002), outline_labels 10.5%, box 9.0% (both p<1e-4).
- open_microwave hide_done/hide_distractors and scan_object tint ran the wrong seed window (original job preempted, top-up
  started at 300050), so only 5/3 shared seeds. Fix jobs 7394573/4/5 rerun seeds 300000–300049 (WS_SEED_START=300000 WS_POOL=50).
- ws_sweep_table.py pools only over tasks with the full n. ws_mask_export_site.py: N_MATCH arg (same seeds as the table).
- Site: mask_viewer.html ("Perception interface") now serves the sweep_v1 runs (site/data/summary.json + data/ep, 1 seed per
  task × method); interface.html = the mock. Both linked from the dashboard nav. GitHub Pages still needs enabling in Settings.
