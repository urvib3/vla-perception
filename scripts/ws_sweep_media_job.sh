#!/bin/bash
#SBATCH --partition=nlp_hiprio,nlp
#SBATCH --cpus-per-task=2
#SBATCH --mem=8000
#SBATCH --time=0:45:00
#SBATCH --output=/scratch2/ubhuwani/robotwin/jobs/%x_%j.out
# Hover thumbnails + failure stats + filmstrips from sweep recordings (CPU only). Arg: TAG/POLICY/SPLIT
module purge
source /scratch2/ubhuwani/robotwin/.venv/bin/activate
python /home1/ubhuwani/repos/vla-perception/scripts/ws_sweep_media.py ${1:-sweep_v1/base/rand}
