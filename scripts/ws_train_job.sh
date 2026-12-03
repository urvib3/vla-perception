#!/bin/bash
#SBATCH --partition=nlp_hiprio,nlp
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=128000
#SBATCH --time=16:00:00
#SBATCH --requeue
#SBATCH --output=/scratch2/ubhuwani/robotwin/jobs/%x_%j.out
# World-state prelim, arm S: config ws_mt_state (= exp16_mt_control + per-frame state text in the prompt), 5001 steps, so
# step 5000 pairs with arm A = exp16_mt_control/mt_control/5000. Same resources/launcher as exp16_train_job.sh. --resume: a
# requeue continues from the last checkpoint (every 1000). Never --overwrite. Submit with --account=jessetho_1732 --exclude=c06-05.
set -u
EXP16=/scratch2/ubhuwani/robotwin/data/experiments/exp16
BASE=/scratch2/ubhuwani/robotwin/data/experiments/world_state/checkpoints
module purge; module load gcc/13.3.0; module load cuda/12.4.0 2>/dev/null || true
export TMPDIR=/scratch2/ubhuwani/tmp; mkdir -p $TMPDIR $BASE
OP=/scratch2/ubhuwani/robotwin/RoboTwin/XPolicyLab/policy/Pi_05/openpi
export HF_LEROBOT_HOME=$EXP16/lerobot HF_DATASETS_CACHE=$TMPDIR/hf_${SLURM_JOB_ID:-x} \
  OPENPI_DATA_HOME=/scratch2/ubhuwani/openpi_cache XLA_PYTHON_CLIENT_ALLOCATOR=platform PYTHONUNBUFFERED=1 WANDB_MODE=disabled
source $OP/.venv/bin/activate
cd $OP
[ -e /scratch2/ubhuwani/robotwin/data/experiments/world_state/state_table_v2.json.gz ] || { echo "missing state table"; exit 1; }
echo "ws_mt_state restart=${SLURM_RESTART_COUNT:-0} $(date)"
python scripts/train.py ws_mt_state --exp-name=gt_v2 --checkpoint-base-dir=$BASE --resume
code=$?; echo "train exit $code"; exit $code
