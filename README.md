# GCMP: Graph-Constrained Manifold Projection for Machine Unlearning

Make a language model forget a person without damaging what it knows about the
people, places and works around them.

```mermaid
flowchart LR
    T["Target<br/>(e.g. Matthew Perry)"] --> W["Wikidata<br/>2-hop lookup"]
    W --> N["Neighbour facts"]
    N --> F["Leak filter"]
    F --> G["Gradient of each<br/>neighbour fact"]
    G --> U["Protected directions U"]
    C["Forget corpus"] --> A["AdamW step Δ<br/>on LoRA weights"]
    U --> P["Projected step<br/>Δ − U Uᵀ Δ"]
    A --> P
    P --> M["Updated model"]
```

## The problem

Unlearning methods push a model away from text about a target. The facts hurt
most are the ones closest to it: forgetting Matthew Perry also tends to erase
who created *Friends* or who played Rachel. Most methods protect the rest of the
model with a generic retain set, which helps on average but not on the specific
facts most at risk.

GCMP protects exactly those facts, with a hard constraint rather than a penalty.

## Method

**1. Find the neighbours.** From the target's Wikidata entry we follow links to
connected entities (works, family, schools, teams, awards) and collect simple
facts about them, e.g. *"Lisgar Collegiate Institute is located in -> Ottawa"*
for a school Perry attended. Facts about the target itself are never used.

**2. Filter leaks.** Any neighbour fact sharing an answer with an RWKU test
question is dropped, so the method never protects the questions it is graded on.

**3. Turn facts into directions.** For each neighbour fact $a_i$ we take the
gradient of its loss with respect to the LoRA weights, $g_i = \nabla_\theta
\mathcal{L}(a_i)$, scale it to unit length and build an orthonormal basis $U$ of
their span. It is rebuilt after the first step (LoRA starts at zero, so some
weights have no gradient yet) and then every 5 steps. A fact can be protected as
plain text, as a fill-in question in the chat format RWKU uses, or through text
the model writes about the neighbour entity; the dev stage picks one.

**4. Project every step.** AdamW proposes a step $\Delta$ on the forget loss; we
remove its part along the protected directions:

$$\Delta' = \Delta - U U^\top \Delta$$

Since $g_i^\top \Delta' = 0$ for every neighbour, to first order

$$\mathcal{L}(a_i;\ \theta + \Delta') \approx \mathcal{L}(a_i;\ \theta)$$

so neighbour losses stay put while the forget loss goes down. This holds to first
order, for the facts as they are protected, at the moment the basis is built; how
much of it reaches the held-out test questions is what the experiments measure.

- **Why the AdamW step, not the gradient:** Adam rescales each coordinate, so a
  gradient projected before Adam is no longer orthogonal after it.
- **Cost:** no $d \times d$ matrix is ever formed. With ~5.6M LoRA parameters and
  10-20 neighbour facts, the projection is two matrix-vector products per step.

## How it compares

| Method | How other knowledge is protected | Uses the target's own neighbours | Needs retain data |
|---|---|---|---|
| Gradient ascent | not at all | no | no |
| NPO / SimNPO | bounded loss that slows collapse | no | no |
| RMU | retain loss on general text | no | yes |
| NEDS (GONE benchmark) | neighbour facts as a loss penalty | yes | no |
| AlphaEdit, COP, NSRU | projection away from a generic subspace | no | yes |
| **GCMP** | **projection away from neighbour-fact gradients** | **yes** | **no** |

## Setup (current version)

- **Model:** Llama-3.2-1B-Instruct, LoRA rank 8 on all linear layers (~0.5% of weights)
- **Forget loss:** SimNPO (NPO and gradient ascent as references)
- **Benchmark:** RWKU, single-target setting, 20 people x 1 seed (all methods);
  settings are chosen on 6 other people who are never scored
- **Forget corpus:** text the model writes about the target, as in RWKU; no retain corpus
- **Compared modes**, same model, data and steps:

| mode | protection |
|---|---|
| `plain` | none, SimNPO alone |
| `kgloss` | neighbour facts in the loss (NEDS-style) |
| `generic` | projection onto unrelated text (COP/NSRU-style) |
| `random` | projection onto another person's facts, as many as gcmp gets |
| `gcmp` | projection onto the target's own neighbours |

- **Main metric:** `nb_curve`, the neighbour score kept at the moments 50%, 60%,
  ... 90% of the target had been forgotten, averaged (a level a run never reaches
  counts as 0). All methods are compared at the same amount of forgetting, and
  every method is measured at the same 14 points of its run
- **Statistics:** paired Wilcoxon tests per person, effect sizes, Holm correction;
  a person the original model knows too little about (score below 0.30) is left
  out for every method
- **Robustness:** alias questions (the person's other names), refusal rate,
  10-step relearning attack, 4-bit reload, membership-inference AUC, plus MMLU,
  BBH, TruthfulQA, TriviaQA and fluency

## Results

### Pilot: GPT-2 with a soft prompt

The first version of GCMP used GPT-2 (124M), frozen, with a 5-vector soft
prompt as the only trained part. Score: **selectivity = forget efficacy −
neighbour damage** (higher is better; doing nothing or breaking everything both
score about 0).

**Paris and Albert Einstein, 3 seeds each, 25 steps**

| Method | Selectivity | Neighbour damage | Unrelated damage |
|---|---|---|---|
| **GCMP** | **0.58** | **0.42** | 0.13 |
| GCMP (soft) | 0.55 | 0.45 | 0.12 |
| NPO | 0.50 | 0.50 | 0.02 |
| SalUn | 0.50 | 0.51 | 0.22 |
| NGDiff | 0.38 | 0.62 | 0.07 |
| GCMP, random neighbours | 0.38 | 0.62 | 0.18 |
| No protection | 0.33 | 0.67 | 0.25 |
| Gradient ascent | 0.18 | 0.82 | 0.98 |

Every method fully forgot the target. Paired over 6 runs, GCMP beat random
neighbours (+0.21, p = 0.006, 6/6), NGDiff projection (+0.22, p = 0.002, 6/6)
and SalUn (+0.09, p = 0.04, 5/6); against NPO the gap was not significant
(+0.08, p = 0.18).

**RWKU target Matthew Perry, 3 seeds:** all methods between 0.37 and 0.46
(GCMP 0.44), no significant differences.

**Extraction check:** removing the soft prompt made the forgotten answer about
5x more likely again.

### What the pilot showed

- Protecting the *right* neighbours mattered: GCMP beat the same projection on
  random facts.
- Neighbour damage was measured on the protected facts themselves, which
  favours GCMP by construction.
- On a real benchmark target the advantage did not appear.
- A soft prompt hides a fact rather than removing it.

The current version addresses each point: LoRA instead of a soft prompt, a
modern 1B model, 10 RWKU people, damage measured only on held-out RWKU
neighbour questions, a leak filter, and comparison at equal forgetting.

### Current version

Runs are next; results will be added here.

## Running

    pip install -r requirements.txt

    # neighbour facts (needs internet; already provided in anchors/)
    python -m gcmp4.data --rwku-dir <RWKU dir> --out anchors/

    # one run
    python -m gcmp4.run --model <model dir> --rwku-dir <RWKU dir> \
        --target 124_Keanu_Reeves --mode gcmp --seed 0 --out results/v4

    # summary with paired tests; also writes tables.md / tables.tex (main, robustness, ablation)
    # and, if matplotlib is installed, tradeoff.png / .pdf (neighbour knowledge kept vs forgetting)
    python -m gcmp4.run --summarize results/v4

Everything, on any machine with NVIDIA GPUs (each GPU takes its own person):

    python scripts/run_all.py download   # model and RWKU
    python scripts/run_all.py test       # 2 steps, checks the setup
    python scripts/run_all.py dev        # picks the settings on 6 unscored people
    python scripts/run_all.py full       # 20 people x 10 methods
    python scripts/run_all.py status     # what is done and what to do next

A stage can be stopped and started again; finished runs are skipped. On the SVNIT
cluster the same stages run as Slurm jobs (`RUNNING.md`); on Kaggle the notebook in
`scripts/kaggle/` runs them and continues from the previous session's output.

## Repository layout

    gcmp4/data.py       RWKU loader, Wikidata neighbour facts, leak filter
    gcmp4/unlearn.py    LoRA, forget losses, projection, relearning attack
    gcmp4/evaluate.py   RWKU scores, aliases, refusals, MMLU, BBH, TruthfulQA, TriviaQA, fluency, MIA
    gcmp4/run.py        one run, or a summary table with paired tests
    anchors/            neighbour facts for the 26 people used
    scripts/run_all.py  all runs of a stage on one GPU (guide: RUNNING.md)
    scripts/svnit/      Slurm scripts for the SVNIT cluster
    scripts/kaggle/     notebook for a single Kaggle GPU

## Citation

    @misc{gcmp2026,
      title  = {GCMP: Graph-Constrained Manifold Projection for Machine Unlearning},
      author = {...},
      year   = {2026}
    }

## Acknowledgements

Experiments use the Aurora GPU cluster at SVNIT, the RWKU benchmark
(Jin et al., 2024) and Wikidata.
