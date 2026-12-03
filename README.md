# vla-perception
A live world state, shared by human and machine, that edits what a frozen VLA (π0.5) sees. Masking and visual cues only, inference only.
- docs/CLAUDE.md: the idea in the user's words. docs/STATUS.md: current state. docs/PRELIM_MASKING.md: the current prelim.
- scripts/: harness (ws_live.py, ws_mask_*), replay/state tools (ws_replay_*, ws_state_table.py). site/: viewer pages.
- Env: `uv sync` (light tools). Sim/policy jobs use the RoboTwin and openpi venvs on /scratch2 (see scripts/*_job.sh).
