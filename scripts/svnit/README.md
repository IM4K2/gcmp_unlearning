# Running on the SVNIT cluster (Aurora)

Slurm, 2 H100 nodes, partition `gpu`, GPU requested as `--gres=shard:1`.
Compute nodes are assumed to have no internet, so everything is cached first.
The manual does not state a walltime limit or whether the login node is
online; check with `sinfo -o "%P %l"` and `curl -sI https://huggingface.co | head -1`.

## 1. Copy the code and log in
The cluster's address is on the campus network, so connect from campus (or the
institute VPN, if there is one). On your machine, in PowerShell, from the repo:

    git archive --format=tar.gz "--add-virtual-file=COMMIT:$(git rev-parse --short HEAD)" -o ..\gcmp4_code.tar.gz HEAD
    scp ..\gcmp4_code.tar.gz <user>@172.21.0.10:~/
    ssh <user>@172.21.0.10

This packs only the tracked files (under 1 MB) plus a COMMIT file, so each run
still records which version of the code it used. On the cluster:

    mkdir -p ~/gcmp && tar xzf ~/gcmp4_code.tar.gz -C ~/gcmp && cd ~/gcmp && mkdir -p logs

Do not train on the login node. Only setup, caching and `--summarize` (all light) run there.

## 2. Environment (once)
    bash scripts/svnit/setup.sh

## 3. Model access (once, in a browser)
Llama-3.2-1B-Instruct is gated. Accept the licence at
https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct, then create a read
token at https://huggingface.co/settings/tokens. For an ungated model use
`--model Qwen/Qwen2.5-1.5B-Instruct` below and `MODEL=...` in step 5.

## 4. Cache model and data (login node)
    module load anaconda3-2024 && source /apps/compilers/anaconda3-24.2/etc/profile.d/conda.sh
    conda activate gcmp4
    HF_TOKEN=<token> python scripts/svnit/cache_assets.py --cache $HOME/gcmp_cache

Home quota is 100 GB (500 GB on request); the cache is a few GB.

## 5. Dry run
Optionally edit `TARGETS/MODES/SEEDS` at the top of `scripts/svnit/run_v4.sbatch`, then
    DRY=1 sbatch --array=0 scripts/svnit/run_v4.sbatch
    squeue -u $USER
    sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS,ExitCode
    tail logs/gcmp4_<jobid>_0.out

Check the log for the commit, torch/CUDA versions, and the `Elapsed (wall clock)`
line from `time -v`. A full run (no DRY) on one config gives the real minutes/run.

## 6. Learning-rate check (one target, about 15 minutes)
The main metric needs every method to reach half of its starting forget score
within the 40 steps. Run the unguarded method at two rates on a person who is
not one of the ten scored targets (Sylvester Stallone), so the rate is not tuned
on the test set:

    TUNE_TARGET=114_Sylvester_Stallone OUT=results/lr1e-4 sbatch --array=0 scripts/svnit/run_v4.sbatch
    TUNE_TARGET=114_Sylvester_Stallone OUT=results/lr3e-4 LR=3e-4 sbatch --array=0 scripts/svnit/run_v4.sbatch
    python -m gcmp4.run --summarize results/lr1e-4
    python -m gcmp4.run --summarize results/lr3e-4

Pick the smallest rate where the `forget` column is below 0.5 and MMLU has not
collapsed, and use it as `LR=` below.

## 7. Full sweep
N = len(TARGETS) * len(MODES) * len(SEEDS). Array indices are 0..N-1.
    sbatch --array=0-$((N-1))%2 scripts/svnit/run_v4.sbatch

`%2` limits concurrent tasks. Finished runs are skipped on resubmit, so after a
failure just resubmit the same array (or only the failed indices from `sacct`).
Cancel with `scancel <jobid>`. Copy results back with `scp -r`; the cluster is
not backed up.

## GPU-hours
    GPU-hours = targets * modes * seeds * minutes_per_run / 60

Example at 4 min/run: 10 targets * 5 modes * 3 seeds = 150 runs (--array=0-149),
150 * 4 / 60 = 10 GPU-hours. With `--quant4` evaluation included, use the
measured time from the dry run instead of 4 min. A `shard` is a fraction of a
GPU, so wall-clock hours with 2 concurrent tasks are roughly half this.

## Results
    python -m gcmp4.run --summarize results/v4

prints one row per method and paired tests of gcmp against every other method.
Reference rows with older forget losses: `LOSS=npo OUT=results/v4_npo` (and
`LOSS=ga`) with the same array.
