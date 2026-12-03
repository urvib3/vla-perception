# shared
Code and rules used by more than one direction.
- `COMMON_RULES.md`: rules every thread session follows (no GT perception at runtime, fixed seeds, eval seeds 100003–100019 untouched, show sbatch first, no scancel/rm).
- `slurm/claude_session_thread_job.sh`: launches one Claude thread session per direction (`sbatch ... <thread>`).
- `src/shared/`: planned home for the sim/eval helpers (seed lists, eval runner, RoboTwin task wrappers), moved here one piece at a time.
