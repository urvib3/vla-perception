#!/bin/bash
#SBATCH --partition=nlp_hiprio,nlp
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --job-name=site_live
#SBATCH --output=/scratch2/ubhuwani/robotwin/jobs/%x_%j.out
# Real-time dashboard status: every 5 min, write live.json (site_live.py) and force-push it as the single commit of the
# `live` branch of the repo. site/index.html reads it from raw.githubusercontent.com, so no Pages redeploy and no history
# on main. Resubmits itself near the time limit.  Submit: sbatch --account=jessetho_1732 --exclude=c06-05 site_live_job.sh
set -u
module purge
REPO=/home1/ubhuwani/repos/vla-perception
LIVE=/scratch2/ubhuwani/vla-perception-live
export GIT_SSH_COMMAND="ssh -i $HOME/.ssh/id_ed25519 -o IdentitiesOnly=yes -o BatchMode=yes"
if [ ! -d $LIVE/.git ]; then
  mkdir -p $LIVE && cd $LIVE && git init -q && git remote add origin git@github.com:urvib3/vla-perception.git
  git checkout -q --orphan live
fi
cd $LIVE
END=$(( $(date +%s) + 47 * 3600 ))
while [ $(date +%s) -lt $END ]; do
  python3 $REPO/scripts/site_live.py $LIVE/live.json && {
    git add live.json
    git -c user.name="vla-perception live" -c user.email="live@localhost" commit -q --amend -m "live status" --allow-empty 2>/dev/null \
      || git -c user.name="vla-perception live" -c user.email="live@localhost" commit -q -m "live status"
    git push -q -f origin live 2>&1 | tail -1
  }
  sleep 300
done
sbatch --account=jessetho_1732 --exclude=c06-05 $REPO/scripts/site_live_job.sh
