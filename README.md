# GCMP: Graph-Constrained Manifold Projection for Machine Unlearning

Removing one person's facts from a language model without damaging the facts
around them.

When a model is made to forget a target (say, Matthew Perry), the facts closest
to it usually suffer most: the show he starred in, his co-actors, his awards.
GCMP looks these neighbouring facts up in Wikidata before training, takes the
gradient of each one, and projects every optimiser step onto the space
orthogonal to those gradients. To first order the neighbours' losses do not
change, while the forget loss still goes down.

## Setup

- Model: Llama-3.2-1B-Instruct with LoRA (rank 8, all linear layers)
- Forget loss: SimNPO (NPO and gradient ascent also available)
- Benchmark: RWKU, single-target setting, 10 people
- Projection: applied to the actual AdamW step, not the raw gradient, since
  Adam rescales each coordinate and would otherwise break the guarantee

Neighbour damage is scored only on RWKU's own neighbour questions, which are
never seen during training. Facts that share an answer with one of those
questions are removed from the protected set, so the test is not leaked.

## Methods compared

All on the same model, data and step budget.

| mode | what protects the neighbours |
|---|---|
| `plain` | nothing, forget loss only |
| `kgloss` | neighbour facts added to the loss (as in GONE) |
| `random` | projection, but onto another person's facts |
| `generic` | projection onto unrelated text (corpus-free retain-subspace projection, as in NSRU/COP) |
| `gcmp` | projection onto the target's own Wikidata neighbours |

`random` and `generic` are there to check that the gain comes from choosing the
right neighbours and not from projection alone.

## Code

    gcmp4/data.py       RWKU loader, Wikidata neighbour facts, leak filter
    gcmp4/unlearn.py    LoRA, forget losses, projection, relearning attack
    gcmp4/evaluate.py   RWKU scores, alias probes, refusals, MMLU, TruthfulQA, fluency
    gcmp4/run.py        one run, or a summary table with paired tests
    anchors/            neighbour facts for the 10 targets (built with gcmp4/data.py)
    scripts/svnit/      Slurm scripts for the SVNIT cluster

## Running

    pip install -r requirements.txt

    # one run
    python -m gcmp4.run --model <model dir> --rwku-dir <RWKU dir> \
        --target 100_Matthew_Perry --mode gcmp --seed 0 --out results/v4

    # table over all runs in a folder
    python -m gcmp4.run --summarize results/v4

Rebuilding the neighbour facts needs internet access:

    python -m gcmp4.data --rwku-dir <RWKU dir> --out anchors/

For the full sweep (10 people x 5 modes x 3 seeds) see `scripts/svnit/README.md`.

## Evaluation

For each run we record, before and after unlearning:

- forget score on RWKU levels 1-3 (cloze, question, adversarial), plus the
  same questions asked with the person's other names
- neighbour score on RWKU neighbour levels 1-2
- MMLU, TruthfulQA and answer fluency, for general ability
- refusal rate, kept apart from forgetting
- robustness: 10-step relearning attack and reloading the model in 4-bit

The main number is `nb_at_50`: how much of the neighbour score is left at the
point where the forget score has dropped to half. This compares methods at the
same amount of forgetting. The summary runs paired tests of `gcmp` against each
other mode, with effect sizes and Holm correction.

## Status

Code is complete and tested on CPU with a small model. The GPU runs on the
SVNIT cluster are next; results will be added here.
