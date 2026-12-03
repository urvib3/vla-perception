#!/bin/bash
#SBATCH --partition=nlp_hiprio,nlp
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=24000
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=/scratch2/ubhuwani/robotwin/jobs/%x_%j.out
# Per-scene-type policies: 50 scripted-expert demos of TASK under task config CFG (ws_randomized_collect | ws_clutter_collect),
# seeds 400000+ (same demo seeds as exp16 clean, never eval seeds). Saves under world_state/demos/<CFG>/<TASK>/aloha_agilex.
# Same as exp16_collect_job.sh except the scene config (copies in configs/). Rerun resumes from seed.txt.
# Submit with --account=jessetho_1732 --exclude=c06-05. args: TASK CFG
set -u
module purge; module load gcc/13.3.0; module load cuda/12.4.0 2>/dev/null || true
export TMPDIR=/scratch2/ubhuwani/tmp; mkdir -p $TMPDIR
source /scratch2/ubhuwani/robotwin/.venv/bin/activate
export PATH=/scratch2/ubhuwani/robotwin/bin:$PATH PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore::UserWarning COLLECT_START_SEED=400000
cd /scratch2/ubhuwani/robotwin/RoboTwin
python scripts/collect_data.py $1 $2
