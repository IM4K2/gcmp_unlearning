#!/bin/bash
#SBATCH --job-name=gcmp
#SBATCH --partition=gpu
#SBATCH --gres=shard:1
#SBATCH --output=slurm_%x_%j.log
# Runs one stage of scripts/run_all.py as a job, from the gcmp folder:
#   sbatch scripts/svnit/stage.sbatch test      (then pilot, later full)
#   sbatch scripts/svnit/stage.sbatch full --lr 3e-4     (extra options go to run_all.py)
# Finished runs are skipped, so the same command can simply be submitted again.

cd "$SLURM_SUBMIT_DIR"
source scripts/svnit/env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

echo "job $SLURM_JOB_ID, stage ${1:-none}, on $(hostname), $(date)"
echo "commit: $(cat COMMIT 2>/dev/null || echo unknown)"
nvidia-smi
python scripts/run_all.py "${@:?give a stage: test, pilot or full}"
echo "job finished $(date)"
