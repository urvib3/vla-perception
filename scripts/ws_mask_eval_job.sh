#!/bin/bash
#SBATCH --partition=nlp_hiprio,nlp
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=24000
#SBATCH --requeue
#SBATCH --output=/scratch2/ubhuwani/robotwin/jobs/%x_%j.out
# Masking prelim eval (world_state/docs/PRELIM_MASKING.md). Exp 16 harness (fixed seeds 300000+, fixed prompts, no expert
# filtering, H=25, seeded noise) with arm A = exp16_mt_control @5000 (frozen) and one image edit per run (ws_mask_eval_run.py).
#   args: NSEEDS TAG SPLIT TASK TECH [TECH ...]     (one policy server per task, reused across techniques)
#   env WS_POLICY: exp16 (default; exp16_mt_control @5000) | base (official π0.5 RoboTwin ckpt, all 50 tasks, step 29999)
#   SPLIT: rand (task config ws_randomized = demo_randomized always on: clutter, textures, light) | clean (demo_clean)
#   TECH in ws_live.TECHNIQUES. Out: world_state/mask_eval/<TAG>/<SPLIT>/<TECH>/<TASK>/{episodes.jsonl, rec/, client.log}; resumes.
# Submit with --account=jessetho_1732 --exclude=c06-05 --time=...
set -u
NS=$1; TAG=$2; SPLIT=$3; TASK=$4; shift 4
case $SPLIT in rand) TCFG=ws_randomized;; clean) TCFG=demo_clean;; *) echo "bad split $SPLIT"; exit 1;; esac
EXP16=/scratch2/ubhuwani/robotwin/data/experiments/exp16
POL=${WS_POLICY:-exp16}
case $POL in
  exp16) CFG=exp16_mt_control; STEP=5000; CKPT=$EXP16/checkpoints/$CFG/mt_control; SRV="ckpt_name=$CKPT checkpoint_num=$STEP train_config_name=$CFG";;
  base) CKPT=RoboTwin-lerobot_v30-aloha_agilex-joint-0; SRV="ckpt_name=$CKPT";;
  *) echo "bad WS_POLICY $POL"; exit 1;;
esac
BASE=/scratch2/ubhuwani/robotwin/data/experiments/world_state/mask_eval/$TAG/$POL/$SPLIT
WS=/home1/ubhuwani/repos/vla-perception/scripts
RT=/scratch2/ubhuwani/robotwin/RoboTwin; PI=$RT/XPolicyLab/policy/Pi_05
ORIG=RoboTwin-lerobot_v30-aloha_agilex-joint-0
module purge; module load gcc/13.3.0; module load cuda/12.4.0 2>/dev/null || true
export TMPDIR=/scratch2/ubhuwani/tmp; mkdir -p $TMPDIR
[ $POL = base ] || [ -d $CKPT/$STEP ] || { echo "missing checkpoint $CKPT/$STEP"; exit 1; }
if [ -n "$WS_SEED_START" ]; then  # top-up / exact-n mode: draw seeds from WS_SEED_START on until NS episodes have run
  SEEDS=$(seq -s, $WS_SEED_START $((WS_SEED_START + ${WS_POOL:-300} - 1))); export EXP3_TARGET=$NS
else
  SEEDS=$(python3 -c "import json;print(','.join(str(s) for s in json.load(open('$EXP16/eval_seeds.json'))['$TASK'][:$NS]))")
fi
FUNC=$(case $TASK in hanging_mug) echo mug,rack;; put_object_cabinet) echo cabinet;; *) echo "";; esac)
PORT=$((20000 + RANDOM % 20000))
SLOG=$BASE/server_logs; mkdir -p $SLOG
( source $PI/openpi/.venv/bin/activate
  export XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 PYTHONUNBUFFERED=1 EXP3_MODE=plain EXP14_SUBGOAL_DIR=$TMPDIR/ws_subgoals_${SLURM_JOB_ID:-x}
  export OPENPI_DATA_HOME=/scratch2/ubhuwani/openpi_cache SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt PYTHONPATH=$RT:$PI/openpi/src
  exec python $RT/XPolicyLab/setup_policy_server.py --config_path $PI/deploy.yml --overrides \
    port=$PORT host=localhost bench_name=RoboTwin task_name=$TASK $SRV env_cfg_type=aloha_agilex \
    seed=0 policy_name=Pi_05 action_type=joint action_dim=14 ) >> $SLOG/${TASK}_${SLURM_JOB_ID:-x}.log 2>&1 &
SERVER=$!
ok=1
for i in $(seq 1 120); do
  (echo > /dev/tcp/localhost/$PORT) 2>/dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "server died"; tail -20 $SLOG/${TASK}_${SLURM_JOB_ID:-x}.log; ok=0; break; }
  sleep 10
done
for TECH in "$@"; do
  [ $ok = 1 ] || break
  OUT=$BASE/$TECH/$TASK; mkdir -p $OUT/rec
  echo "== $TASK policy=$POL tech=$TECH cfg=$TCFG seeds=$NS out=$OUT $(date)"
  ( source /scratch2/ubhuwani/robotwin/.venv/bin/activate
    export PATH=/scratch2/ubhuwani/robotwin/bin:$PATH PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore::UserWarning
    cd $RT
    WS_TECH=$TECH WS_REC=$OUT/rec EXP7_TASK=$TASK EXP6_FUNCTIONAL=$FUNC EXP7_TEXT=none EXP6_PROMPT_LOG=$OUT/prompts.jsonl \
    EXP3_METHOD=fixed EXP3_H=25 EXP3_EXPERT_TRIES=10 EXP3_SEEDS=$SEEDS \
    EXP3_OUT=$OUT/episodes.jsonl EXP3_TRAJ=$OUT/actions.npz EXP1_CALIB="" EXP1_VIDEO=0 \
    python $WS/ws_mask_eval_run.py --bench_name RoboTwin --task_name $TASK \
      --env_cfg_type aloha_agilex --policy_name Pi_05 --host localhost --port $PORT --protocol ws \
      --eval_batch false --root_dir $RT --device_id 0 --seed 0 --test_num 100 --task_config $TCFG \
      --additional_info "ckpt_name=$ORIG,action_type=joint" >> $OUT/client.log 2>&1
    echo "client exit $?" )
  echo "$TASK $TECH: $(grep -c '"success": true' $OUT/episodes.jsonl 2>/dev/null) / $(wc -l < $OUT/episodes.jsonl 2>/dev/null) $(date)"
done
kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null
echo DONE
