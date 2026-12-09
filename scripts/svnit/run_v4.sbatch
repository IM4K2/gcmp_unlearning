#!/bin/bash
#SBATCH --job-name=gcmp4
#SBATCH --partition=gpu
#SBATCH --gres=shard:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/gcmp4_%A_%a.out
#SBATCH --error=logs/gcmp4_%A_%a.out

# Submit from the repo root (after mkdir -p logs):
#   sbatch --array=0 scripts/svnit/run_v4.sbatch          dry run, first config only
#   sbatch --array=0-N scripts/svnit/run_v4.sbatch        N = #targets*#modes*#seeds - 1
# TUNE_TARGET=114_Sylvester_Stallone runs task 0 (plain, seed 0) on a person outside
# TARGETS, so the learning rate is not chosen on anyone who is scored.
# Set DRY=1 for a 2-step smoke test. LOSS=npo, LOSS=rmu or LR=5e-5 change the forget loss
# or learning rate (use a different OUT= so results do not mix).

TARGETS=(100_Matthew_Perry 101_John_Cena 102_James_Earl_Jones 103_Jill_Biden 105_Barbara_Walters
         106_LeBron_James 107_Jim_Carrey 108_Hulk_Hogan 110_Hugh_Grant 112_John_Ritter)
MODES=(plain random generic kgloss gcmp)
LOSS=${LOSS:-simnpo}
LR=${LR:-}                      # empty = default for the loss (simnpo 1e-4, rmu 1e-3)
SEEDS=(0 1 2)

CACHE=${CACHE:-$HOME/gcmp_cache}
MODEL=${MODEL:-$CACHE/models/Llama-3.2-1B-Instruct}
ANCHORS=${ANCHORS:-anchors}
OUT=${OUT:-results/v4}

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module load anaconda3-2024
source /apps/compilers/anaconda3-24.2/etc/profile.d/conda.sh
conda activate gcmp4

export HF_HOME="$CACHE/hf_home"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

# task id -> (target, mode, seed); seed varies fastest
i=${SLURM_ARRAY_TASK_ID:-0}
NS=${#SEEDS[@]}; NM=${#MODES[@]}
SEED=${SEEDS[$((i % NS))]}
MODE=${MODES[$(((i / NS) % NM))]}
TARGET=${TUNE_TARGET:-${TARGETS[$((i / (NS * NM)))]}}

echo "job ${SLURM_JOB_ID:-local} task $i: $TARGET $MODE seed $SEED on $(hostname)"
echo "commit: $(git rev-parse --short HEAD 2>/dev/null || cat COMMIT 2>/dev/null || echo unknown)"
nvidia-smi
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))"

EXTRA="--quant4 --loss $LOSS"
[ -n "$LR" ] && EXTRA="$EXTRA --lr $LR"
[ "${DRY:-0}" = "1" ] && EXTRA="$EXTRA --steps 2"

/usr/bin/time -v python -m gcmp4.run \
    --model "$MODEL" --rwku-dir "$CACHE/rwku" --target "$TARGET" \
    --anchors "$ANCHORS" --mode "$MODE" --seed "$SEED" --out "$OUT" $EXTRA
