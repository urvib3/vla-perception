#!/bin/bash
#SBATCH --partition=nlp_hiprio,nlp
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=24000
#SBATCH --time=1:00:00
#SBATCH --output=/scratch2/ubhuwani/robotwin/jobs/%x_%j.out
# Masking prelim harness check (no policy): ws_mask_preview.py on each "TASK:SEED:SPLIT" argument.
# Submit with --account=jessetho_1732 --exclude=c06-05.
set -u
module purge; module load gcc/13.3.0; module load cuda/12.4.0 2>/dev/null || true
export TMPDIR=/scratch2/ubhuwani/tmp PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore::UserWarning; mkdir -p $TMPDIR
source /scratch2/ubhuwani/robotwin/.venv/bin/activate
export PATH=/scratch2/ubhuwani/robotwin/bin:$PATH
for x in "$@"; do IFS=: read T S C <<< "$x"
  echo "== $T $S $C $(date)"; python /home1/ubhuwani/repos/vla-perception/scripts/ws_mask_preview.py $T $S $C 2>&1 | grep -v "^saving\|Warning" | tail -30
done
echo DONE $(date)
