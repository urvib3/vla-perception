#!/bin/bash
#SBATCH --partition=nlp_hiprio,nlp
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --output=/scratch2/ubhuwani/robotwin/jobs/%x_%j.out
# One Claude Code research session (Remote Control) in a detached tmux, for thread dir $1.
# Submit: sbatch --account=jessetho_1732 -J claude_<thread> claude_session_thread_job.sh <thread_dir>
export TMPDIR=/scratch2/ubhuwani/tmp; mkdir -p $TMPDIR
T=$1; R=/home1/ubhuwani/awe-hydra-gaze/research
MSG="You are the Claude session for research thread '$T'. Read CLAUDE.md, ../COMMON_RULES.md and STATUS.md here. The idea in CLAUDE.md is in the user's own words: keep it exactly, do not substitute other framings. Report status to the user, then do the next step in CLAUDE.md. Do not launch any SLURM job without the user's approval; show the script first."
S=claude_${T}_$SLURM_JOB_ID
tmux new-session -d -s $S -n $T -c $R/$T "claude --remote-control $T \"$MSG\""
echo "tmux session $S on $(hostname); attach: srun --jobid=$SLURM_JOB_ID --overlap --pty tmux attach -t $S"
while tmux has-session -t $S 2>/dev/null; do sleep 60; done
