#!/bin/bash
#SBATCH --partition=nlp_hiprio,nlp
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=24000
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=/scratch2/ubhuwani/robotwin/jobs/%x_%j.out
# World-state prelim: replay Exp 16 demos and log object poses + contacts (ws_replay_poses.py). Resumes (skips finished episodes).
# Submit with --account=jessetho_1732 --exclude=c06-05. args: N_EPISODES TASK [TASK ...]
module purge; module load gcc/13.3.0; module load cuda/12.4.0 2>/dev/null || true
export TMPDIR=/scratch2/ubhuwani/tmp; mkdir -p $TMPDIR
source /scratch2/ubhuwani/robotwin/.venv/bin/activate
export PATH=/scratch2/ubhuwani/robotwin/bin:$PATH PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore::UserWarning
N=$1; shift
for t in "$@"; do
  python /home1/ubhuwani/repos/vla-perception/scripts/ws_replay_poses.py $t $N || echo "FAILED $t"
done
exit 0
