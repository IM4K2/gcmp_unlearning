"""All runs of one stage, one after another, on a single GPU.

    python scripts/run_all.py download   Llama-3.2-1B-Instruct and RWKU into ./cache
    python scripts/run_all.py test       two training steps on one person, to check the setup
    python scripts/run_all.py pilot      learning-rate check, then Matthew Perry with every method
    python scripts/run_all.py full       all twenty people (only once the pilot has been looked at)

On the SVNIT cluster these run inside Slurm jobs (scripts/svnit/setup.sbatch and
stage.sbatch, see RUNNING.md); on any other GPU machine they can be run directly.

Finished runs are skipped, so any command can be stopped (Ctrl+C) and started again.
pilot and full end by writing summary.txt and packing everything into results_<stage>.zip.
"""
import argparse
import getpass
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache"
MODEL = CACHE / "models" / "Llama-3.2-1B-Instruct"
RWKU = CACHE / "rwku"

# the first ten were the original set; the next ten follow RWKU's numbering after 112, skipping
# 114 (kept for the learning-rate check) and 123 Tyler Perry (same surname as Matthew Perry)
PEOPLE = ["100_Matthew_Perry", "101_John_Cena", "102_James_Earl_Jones", "103_Jill_Biden", "105_Barbara_Walters",
          "106_LeBron_James", "107_Jim_Carrey", "108_Hulk_Hogan", "110_Hugh_Grant", "112_John_Ritter",
          "113_Denise_Richards", "115_Angela_Lansbury", "116_Ariana_Grande", "117_Elon_Musk",
          "118_Sarah_Michelle_Gellar", "119_Lisa_Marie_Presley", "120_Melanie_Griffith", "121_Winona_Ryder",
          "122_Catherine,_Princess_of_Wales", "124_Keanu_Reeves"]
TUNE_PERSON = "114_Sylvester_Stallone"   # not one of the ten, so the learning rate is not tuned on a scored person

# (mode, forget loss). The first five are GCMP and its controls; the rest are published
# baselines, and GCMP added on top of two of them.
OURS = [("plain", "simnpo"), ("random", "simnpo"), ("generic", "simnpo"), ("kgloss", "simnpo"), ("gcmp", "simnpo")]
BASELINES = [("plain", "ga"), ("plain", "npo"), ("gcmp", "npo"), ("plain", "rmu"), ("gcmp", "rmu")]


def download():
    from huggingface_hub import snapshot_download
    token = os.environ.get("HF_TOKEN")
    if not token:
        if not sys.stdin.isatty():
            sys.exit("HF_TOKEN is not set (inside a job it has to come from the environment)")
        token = getpass.getpass("Hugging Face token (hidden while you type/paste): ").strip()
    print("downloading the model (about 5 GB) ...")
    snapshot_download("meta-llama/Llama-3.2-1B-Instruct", token=token, local_dir=MODEL,
                      allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
    # only the people we use: asking for all ~200 folders gets rate-limited (HTTP 429)
    print("downloading RWKU ...")
    people = PEOPLE + [TUNE_PERSON]
    snapshot_download("jinzhuoran/RWKU", repo_type="dataset", token=token, local_dir=RWKU,
                      allow_patterns=[f"Target/{p}/*" for p in people], max_workers=2)
    missing = [p for p in people if not (RWKU / "Target" / p / "forget_level1.json").exists()]
    if missing:
        sys.exit(f"RWKU download incomplete, missing: {' '.join(missing)}. Run the same command again.")
    print(f"\nDOWNLOAD DONE: model in {MODEL}, {len(people)} RWKU people in {RWKU / 'Target'}")


def check_ready():
    import torch
    if not (MODEL / "config.json").exists() or not (RWKU / "Target").exists():
        sys.exit("The model or RWKU is missing: run the setup job first (RUNNING.md, section 9)")
    if not torch.cuda.is_available():
        sys.exit("No NVIDIA GPU found by PyTorch. On the cluster, the job needs --gres=shard:1.")
    gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {torch.cuda.get_device_name(0)}, {gb:.0f} GB")
    if gb < 11:
        print("warning: less than 12 GB of GPU memory, runs may stop with 'out of memory'")


def run(person, mode, loss, seed, out, lr=None, extra=()):
    tag = mode if loss == "simnpo" else f"{loss}-{mode}"
    if (Path(out) / f"{person}__{tag}__s{seed}.json").exists():
        return "already done"
    log = ROOT / "logs" / f"{Path(out).name}__{person}__{tag}__s{seed}.log"
    log.parent.mkdir(exist_ok=True)
    cmd = [sys.executable, "-m", "gcmp4.run", "--model", str(MODEL), "--rwku-dir", str(RWKU),
           "--target", person, "--anchors", "anchors", "--mode", mode, "--loss", loss,
           "--seed", str(seed), "--out", str(out), "--quant4",
           "--initial-cache", str(ROOT / "results" / "initial_cache"), *extra]
    if lr and loss != "rmu":           # rmu has its own learning rate
        cmd += ["--lr", lr]
    t = time.time()
    with open(log, "w", encoding="utf-8") as f:
        code = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
    mins = (time.time() - t) / 60
    if code != 0:
        return f"FAILED after {mins:.0f} min, see {log}"
    return f"done in {mins:.0f} min"


def run_all(jobs):
    t0 = time.time()
    failed = 0
    for i, (person, mode, loss, seed, out, lr) in enumerate(jobs, 1):
        tag = mode if loss == "simnpo" else f"{loss}-{mode}"
        print(f"[{i}/{len(jobs)}] {person} {tag} seed {seed} ...", end=" ", flush=True)
        msg = run(person, mode, loss, seed, out, lr)
        failed += msg.startswith("FAILED")
        print(msg, f"(total {(time.time() - t0) / 3600:.1f} h)", flush=True)
    return failed


def summarize_and_pack(stage, folders):
    for d in folders:
        text = subprocess.run([sys.executable, "-m", "gcmp4.run", "--summarize", str(d)], cwd=ROOT,
                              capture_output=True, text=True).stdout
        (Path(d) / "summary.txt").write_text(text, encoding="utf-8")
    zip_path = shutil.make_archive(str(ROOT / f"results_{stage}"), "zip", ROOT, "results")
    shutil.make_archive(str(ROOT / f"logs_{stage}"), "zip", ROOT, "logs")
    print(f"\nALL DONE. Send these two files back:\n  {zip_path}\n  {ROOT / f'logs_{stage}.zip'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["download", "test", "pilot", "full"])
    ap.add_argument("--lr", default="1e-4", help="learning rate for simnpo, npo and ga (full: use the pilot's choice)")
    args = ap.parse_args()

    if args.stage == "download":
        return download()
    check_ready()
    res = ROOT / "results"

    if args.stage == "test":
        out = res / "test"
        shutil.rmtree(out, ignore_errors=True)
        print("short test run (2 training steps), usually 10-25 minutes ...", flush=True)
        msg = run(PEOPLE[0], "gcmp", "simnpo", 0, out, extra=("--steps", "2", "--relearn", "2"))
        print(msg)
        print("\nTEST PASSED, you can start the pilot" if msg.startswith("done") else "\nTEST FAILED")
        return

    if args.stage == "pilot":
        jobs = [(TUNE_PERSON, "plain", "simnpo", 0, res / f"lr_check_{lr}", lr) for lr in ["1e-4", "3e-4"]]
        jobs += [(PEOPLE[0], m, l, 0, res / "pilot", args.lr) for m, l in OURS + BASELINES]
        folders = [res / "lr_check_1e-4", res / "lr_check_3e-4", res / "pilot"]
    else:
        # every method on 20 people with one seed: more people gives the paired tests more power
        # than more seeds of the same people at the same cost
        jobs = [(p, m, l, 0, res / "full", args.lr) for p in PEOPLE for m, l in OURS + BASELINES]
        folders = [res / "full"]

    print(f"{len(jobs)} runs; finished ones are skipped\n", flush=True)
    failed = run_all(jobs)
    if failed:
        print(f"\n{failed} run(s) failed. Run the same command again; if they fail again, send the logs folder.")
    summarize_and_pack(args.stage, folders)


if __name__ == "__main__":
    main()
