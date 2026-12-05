#!/bin/bash
# One-time environment setup. Run on the login node: bash scripts/svnit/setup.sh
set -euo pipefail

module load anaconda3-2024
source /apps/compilers/anaconda3-24.2/etc/profile.d/conda.sh

conda create -y -n gcmp4 python=3.11
conda activate gcmp4

# default torch wheels ship their own CUDA runtime
pip install torch
pip install transformers peft accelerate huggingface_hub rouge-score \
    bitsandbytes numpy scipy requests

python -c "import torch, transformers, peft; print(torch.__version__, transformers.__version__, peft.__version__)"
