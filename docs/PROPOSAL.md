# One state, two readers: a live world state that the VLA acts on and people can read and correct (2026-11-30)

## Problem
When a VLA fails, the reason is invisible. It may have:
- **misperceived**: wrong idea of where things are;
- **misattended**: right scene, wrong object or relation;
- **mis-acted**: right scene and focus, but bad motion.

From the outside all three look the same, so the default fix is more demos, the most expensive one. Pixel heatmaps are not
faithful, ECoT-style text reasoning is slow and not causally tied to the action, and no one can redirect a running VLA precisely.

## Thesis
If the VLA reads the scene through a **labelled live world state** (objects, poses, held-by, distances and relations), the same
state that drives the policy is readable by people. This yields two things:
1. failures split into seeing, attending and acting;
2. the first two become fixable by editing the state, with no retraining.

## Why this is research, not a product
Each claim is falsifiable and measured against a baseline, and the numbers generalize beyond our tool:
- **C1, where VLAs fail:** the perception share of π0.5 failures, per task and per shift (clean, clutter, camera). Prior work says
  control dominates on clean scenes; we test whether perception dominates under shift.
- **C2, faithful readout:** causal attribution over labelled entries predicts what the VLA will do before contact, better than
  pixel attention.
- **C3, fixability:** one state edit recovers perception and attention failures that language corrections or retries do not.
- **C4, learning (paper 2):** the labeler learns from corrections, and edits per episode fall.

The product is the interface. The research is C1–C3, which hold or fail independently of how polished it is.

## Problem → fix
| Problem | Fix (via the state) | Measured by |
|---|---|---|
| Can't tell why it failed | the state is logged; compare to truth and to the readout → 3-way label | P1 failure breakdown |
| Can't see what it focuses on | entry-ablation readout over labelled objects and relations | P2 prediction accuracy |
| Can't correct it precisely | edit one entry (pose, held, remove distractor) | P3 recovery rate vs language/retry |
| Perception errors | human fixes become labeler training data | P4 (paper 2) |

## Arms (already built)
- **A:** π0.5 with images only (exp16 control @5000).
- **S:** the same model plus the state text, ground-truth state first (`ws_mt_state`, 5k steps, identical recipe).

## Prelims (each one figure, one number)
- **P0, gate: does S actually read the state?**
  - Test: give S another seed's state (shuffle).
  - Pass: success drops by ≥15 pp.
  - If it fails: retrain S with 30% image dropout, which is the only training change ever needed.
- **P1, exposes the problem: where do VLAs fail?**
  - Run A and S on clean, clutter and camera-shift splits, 50 tasks × 10 seeds.
  - Perception share = (S − A) / (1 − A), per split.
  - Prediction: small on clean (consistent with prior work), large under clutter and camera shift.
  - Kill: S ≈ A on all splits, meaning perception is not the bottleneck even under shift.
- **P2: is the readout faithful?**
  - At every step, blank each object entry; the readout's target is the entry whose removal changes the action most.
  - Score the readout target against the object actually grasped (sim contacts), measured 1 s before contact.
  - Baseline: the object under the argmax of π0.5's attention heatmap.
  - Prediction: ≥80% vs ≤50%.
  - Kill: ≤ the heatmap.
- **P3: one edit fixes it.**
  - Inject realistic state errors into S: pose off by 5 cm, swapped identities, a missed object.
  - Arms:
    - no fix;
    - retry;
    - a language correction appended to the prompt;
    - one state edit, with an oracle human who fixes the wrong entry.
  - Also run the natural failures from P1 that the breakdown labels as perception or attention.
  - Prediction: the edit recovers ≥60%, against ≤20% for language or retry.
  - Kill: the edit is not better than retry.

## Order and cost
1. Train S (one 2-GPU job, about 8 h).
2. Build the eval harness that appends the live state to the prompt.
3. P0, then P1 and P2 from the same rollouts (P2 is extra forward passes only).
4. P3.

First results take about 3 days, depending on the queue.

## Closest work (see notes/research/W27_*)
- Metric-VLA: 3D poses as input.
- POT-VLA: persistent object tokens.
- ARRO, BYOVLA, PEEK: masking and overlays.
- GTA-VLA: steering with points and traces.
- RoboHarness: LLM failure attribution.
- CoRe and VLA-Corrector: event-triggered replanning.
- ECoT: reasoning traces.
- None reads out and edits a labelled state that the VLA itself consumes.
