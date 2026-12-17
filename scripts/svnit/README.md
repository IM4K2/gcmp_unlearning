# SVNIT cluster (Aurora)

Aurora: 2 x H100 (94 GB), Slurm, partition `gpu`, GPU requested as `--gres=shard:1`,
master node `172.21.0.10` (reachable from the campus network only). Jobs only through
`sbatch`; nothing heavy on the master node. Home quota 100 GB, no backups.

Step-by-step guide for running everything: `RUNNING.md` in the repository root.

    env.sh          module load + the project's .venv; sourced by every job
    setup.sbatch    one time: .venv with PyTorch and requirements, model + RWKU into cache/
                    (needs HF_TOKEN in the environment and internet on the node; checks both)
    stage.sbatch    one stage of scripts/run_all.py as a job: test, dev or full;
                    finished runs are skipped, so a stopped job is simply submitted again

Settings (learning rates, penalty weight, form of the protected facts) are not set by
hand: the dev stage picks them on six people who are never scored and writes them to
results/dev/choices.json, which the full stage reads.
