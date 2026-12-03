# Research thread 3: perception, a live world state that edits what the VLA sees
Read ../shared/COMMON_RULES.md first.

## The idea, in the user's words (this is the authority; do not swap in other framings)
"a human + machine have a live world state to play with what the vla actually sees ... and see if this actually helps"
"i do think a big bottleneck is perception"
- Waymo / Tesla-FSD-style live world state shared by human and machine; it edits the frozen VLA's (π0.5) camera images.
- Masking and visual cues only for now (inference only, no VLA training). Text history later (needs fine-tuning).
- Current prelim: which image edit helps most on the 10 worst RoboTwin tasks, on the randomized setting (docs/PRELIM_MASKING.md).

## Rules specific to this thread
- Oracle sim state (segmentation, expert grasp/release points) is allowed ONLY as the upper bound of an edit, and labelled as such.
- Arm A = exp16_mt_control @5000, frozen. Eval seeds = exp16/eval_seeds.json (300000+), paired across techniques.
- Show the user preview images of any edit before launching evals.
