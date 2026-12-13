#!/bin/bash
#SBATCH --job-name=gcmp4
#SBATCH --partition=gpu
#SBATCH --gres=shard:1
#SBATCH --time=06:00:00
#SBATCH --output=slurm_%x_%A_%a.log

# The full sweep as a job array, one run per task (after setup.sbatch). For the
# pilot, scripts/svnit/stage.sbatch is simpler. Submit from the gcmp folder:
#   sbatch --array=0 scripts/svnit/run_v4.sbatch          dry run, first config only
#   sbatch --array=0-N scripts/svnit/run_v4.sbatch        N = #targets*#modes*#seeds - 1
#   (150 jobs for simnpo; LOSS=npo / rmu / ga have 2 modes, so 60 jobs)
# TUNE_TARGET=114_Sylvester_Stallone runs task 0 (plain, seed 0) on a person outside
# TARGETS, so the learning rate is not chosen on anyone who is scored.
# Set DRY=1 for a 2-step smoke test. LOSS=npo, LOSS=rmu or LR=5e-5 change the forget loss
# or learning rate (use a different OUT= so results do not mix).

TARGETS=(100_Matthew_Perry 101_John_Cena 102_James_Earl_Jones 103_Jill_Biden 105_Barbara_Walters
         106_LeBron_James 107_Jim_Carrey 108_Hulk_Hogan 110_Hugh_Grant 112_John_Ritter)
LOSS=${LOSS:-simnpo}
# the controls only matter for simnpo; other losses run plain and with GCMP on top
if [ "$LOSS" = simnpo ]; then MODES=(plain random generic kgloss gcmp); else MODES=(plain gcmp); fi
LR=${LR:-}                      # empty = default for the loss (simnpo 1e-4, rmu 1e-3)
SEEDS=(0 1 2)

CACHE=${CACHE:-cache}            # filled by setup.sbatch
MODEL=${MODEL:-$CACHE/models/Llama-3.2-1B-Instruct}
ANCHORS=${ANCHORS:-anchors}
OUT=${OUT:-results/v4}

cd "$SLURM_SUBMIT_DIR"
source scripts/svnit/env.sh
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

# task id -> (target, mode, seed); seed varies fastest
i=${SLURM_ARRAY_TASK_ID:-0}
NS=${#SEEDS[@]}; NM=${#MODES[@]}
SEED=${SEEDS[$((i % NS))]}
MODE=${MODES[$(((i / NS) % NM))]}
TARGET=${TUNE_TARGET:-${TARGETS[$((i / (NS * NM)))]}}

echo "job ${SLURM_JOB_ID:-local} task $i: $TARGET $MODE seed $SEED on $(hostname)"
echo "commit: $(cat COMMIT 2>/dev/null || echo unknown)"
nvidia-smi
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))"

EXTRA="--quant4 --loss $LOSS --initial-cache results/initial_cache"
[ -n "$LR" ] && EXTRA="$EXTRA --lr $LR"
[ "${DRY:-0}" = "1" ] && EXTRA="$EXTRA --steps 2"

python -m gcmp4.run \
    --model "$MODEL" --rwku-dir "$CACHE/rwku" --target "$TARGET" \
    --anchors "$ANCHORS" --mode "$MODE" --seed "$SEED" --out "$OUT" $EXTRA
