#!/bin/bash
#SBATCH --job-name=gcmp_setup
#SBATCH --partition=gpu
#SBATCH --output=slurm_%x_%j.log
# One-time setup, submitted from the gcmp folder with the token in the environment:
#   read -s HF_TOKEN; export HF_TOKEN; sbatch scripts/svnit/setup.sbatch
# Makes .venv (PyTorch + requirements) and downloads into cache/: Llama-3.2-1B and RWKU, then
# Qwen2.5-7B, Llama-3.1-8B and ELUDe for the second round. Running it again only fetches what is missing.
# Needs internet; it checks first and stops with a clear message if there is none.
# No GPU is requested: nothing here uses one.

cd "${SLURM_SUBMIT_DIR:-$PWD}"
source scripts/svnit/env.sh
echo "setup on $(hostname), $(python --version)"

if ! python -c "import urllib.request; urllib.request.urlopen('https://huggingface.co', timeout=20)" 2>/dev/null; then
    echo "NO INTERNET ON THIS NODE ($(hostname)). Setup cannot download anything here."
    exit 2
fi
if [ -z "${HF_TOKEN:-}" ]; then
    echo "HF_TOKEN IS MISSING. Run: read -s HF_TOKEN; export HF_TOKEN   then submit again."
    exit 3
fi

set -e
[ -d .venv ] || python -m venv .venv
source .venv/bin/activate
pip install --no-cache-dir --upgrade pip
# cu126 wheels run on the 570 driver (CUDA 12.8) the nodes have
pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu126
pip install --no-cache-dir -r requirements.txt
python -c "import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)"
python scripts/run_all.py download
set +e
if python scripts/run_all.py download-extra; then
    echo "SETUP DONE"
else
    echo "SETUP PARTLY DONE: read the lines above (RUNNING.md, step 9)"
fi
