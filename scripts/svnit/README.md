# SVNIT cluster (Aurora)

Aurora: 2 x H100 (94 GB), Slurm, partition `gpu`, GPU requested as `--gres=shard:1`,
master node `172.21.0.10` (reachable from the campus network only). Jobs only through
`sbatch`; nothing heavy on the master node. Home quota 100 GB, no backups.

Step-by-step guide for running everything: `RUNNING.md` in the repository root.

    env.sh          module load + the project's .venv; sourced by every job
    setup.sbatch    one time: .venv with PyTorch and requirements; Llama-3.2-1B, RWKU, Qwen2.5-7B,
                    Llama-3.1-8B and ELUDe into cache/ (needs HF_TOKEN in the environment and
                    internet on the node; checks both)
    stage.sbatch    one stage of scripts/run_all.py as a job: test, test-extra, extra (or one of
                    its parts: elude-oracle, elude, qwen7b, llama8b, seeds,
                    rank64); finished runs are skipped,
                    so a stopped job is simply submitted again

The dev and full stages run on Kaggle. The second round (lab/PREREG_v4_sweep.md, amendment 9)
runs here: the 1B runs use the settings the Kaggle dev stage chose (run_all.py CHOSEN, or
results/dev/choices.json if present); each larger model first picks its own learning rate and
penalty weight on three tuning people, by the same rule.
