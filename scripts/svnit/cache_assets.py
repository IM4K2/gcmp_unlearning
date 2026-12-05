"""Download the model and the RWKU Target/ folder once, on a node with internet.

    HF_TOKEN=hf_xxx python scripts/svnit/cache_assets.py --cache $HOME/gcmp_cache
"""
import argparse
import os
from huggingface_hub import snapshot_download

p = argparse.ArgumentParser()
p.add_argument("--cache", required=True)
p.add_argument("--model", default="meta-llama/Llama-3.2-1B-Instruct")
args = p.parse_args()

token = os.environ.get("HF_TOKEN")
name = args.model.split("/")[-1]

model_dir = snapshot_download(
    args.model, token=token, local_dir=os.path.join(args.cache, "models", name),
    allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.model", "*.txt"],
)
rwku_dir = snapshot_download(
    "jinzhuoran/RWKU", repo_type="dataset", token=token,
    local_dir=os.path.join(args.cache, "rwku"), allow_patterns=["Target/*"],
)

print("model:", model_dir)
print("rwku :", rwku_dir)
print("targets:", len(os.listdir(os.path.join(rwku_dir, "Target"))), "entries")
