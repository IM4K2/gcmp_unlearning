# Sourced by the job scripts: Python from the cluster's anaconda module, then the
# project's own virtual environment (.venv inside the gcmp folder) if it exists.
# Module names are the ones `module avail` lists on Aurora.
module load anaconda3-2024.2
[ -f .venv/bin/activate ] && source .venv/bin/activate
export HF_HOME="$PWD/cache/hf_home"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO
