#!/bin/bash
#SBATCH --partition=nlp_hiprio,nlp
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --output=/scratch2/ubhuwani/robotwin/jobs/%x_%j.out
# One persistent Claude Code session for THIS repo (Remote Control name = $1, default = repo name). Restarts with --continue
# whenever claude exits. CPU only. Chain with --dependency=afterany:<previous job> to keep it up past 2 days.
# Submit from the repo root: sbatch --account=jessetho_1732 --exclude=c06-05 -J claude_<name> shared/slurm/claude_session_job.sh [name]
export TMPDIR=/scratch2/ubhuwani/tmp; mkdir -p $TMPDIR
REPO=${SLURM_SUBMIT_DIR:-$PWD}; N=${1:-$(basename $REPO)}
# own tmux server per job (-L): a shared server dies with whichever job started it and takes every session down
S=claude_${N}_$SLURM_JOB_ID
tmux -L $S new-session -d -s $S -n $N "bash $REPO/shared/slurm/claude_session_loop.sh $REPO $N"
echo "tmux session $S on $(hostname); attach: srun --jobid=$SLURM_JOB_ID --overlap --pty tmux -L $S attach -t $S"
while tmux -L $S has-session -t $S 2>/dev/null; do sleep 60; done
