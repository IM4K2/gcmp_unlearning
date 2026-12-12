# SVNIT cluster (Aurora)

Aurora: 2 x H100 (94 GB), Slurm, partition `gpu`, GPU requested as `--gres=shard:1`,
master node `172.21.0.10` (reachable from the campus network only). Jobs only through
`sbatch`; nothing heavy on the master node. Home quota 100 GB, no backups.

Step-by-step guide for running everything: `RUNNING.md` in the repository root.

    env.sh          module load + the project's .venv; sourced by every job
    setup.sbatch    one time: .venv with PyTorch and requirements, model + RWKU into cache/
                    (needs HF_TOKEN in the environment and internet on the node; checks both)
    stage.sbatch    one stage of scripts/run_all.py as a job: test, pilot or full
    run_v4.sbatch   the full sweep as a job array, one run per task, for when several
                    tasks may run at once; finished runs are skipped on resubmit

Learning rate: the pilot runs the plain method on Sylvester Stallone (not one of the
ten scored people) at 1e-4 and 3e-4. Pick the smallest rate where `forget` falls
below 0.5 without MMLU collapsing, and pass it to the full stage (`--lr` in
run_all.py, or `LR=` for run_v4.sbatch).
