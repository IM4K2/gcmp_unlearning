"""Run one unlearning job, or summarise a folder of results.

    python -m gcmp4.run --model <dir> --rwku-dir <dir> --target 100_Matthew_Perry \
        --anchors anchors/ --mode gcmp --seed 0 --out results/v4
    python -m gcmp4.run --summarize results/v4

--mode picks how neighbouring facts are protected (plain, random, generic,
kgloss, gcmp) and --loss the forget loss (simnpo, npo, ga).
"""

import argparse
import json
import os
import platform
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

MODES = ["plain", "random", "generic", "kgloss", "gcmp"]
LOSSES = ["simnpo", "npo", "ga", "rmu"]


def label(mode, loss):
    return mode if loss == "simnpo" else f"{loss}-{mode}"


def run_one(args):
    import torch
    from .data import load_aliases, load_anchors, load_target
    from .evaluate import FB_PROMPT, QA_PROMPT, evaluate, generic_anchors, probe_score
    from .unlearn import _hidden, load_model, lora_params, relearn, unlearn

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.target}__{label(args.mode, args.loss)}__s{args.seed}.json"
    if path.exists():
        print(f"exists, skipping: {path}")
        return

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":   # a broken CUDA install also lands here, and a full run on the CPU takes hours
        print("no GPU found, running on the CPU", flush=True)
    # bf16 needs Ampere or newer (A100, H100); older cards such as the T4 run in fp32
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.get_device_capability()[0] >= 8 else torch.float32
    beta = args.beta if args.beta is not None else (0.1 if args.loss == "npo" else 2.5)
    # RMU moves hidden states rather than log-probabilities and needs a larger LoRA
    # step and more of them (on Qwen2.5-0.5B nothing happens at 1e-4 x 40 steps)
    if args.lr is None:
        args.lr = 1e-3 if args.loss == "rmu" else 1e-4
    if args.steps is None:
        args.steps = 150 if args.loss == "rmu" else 40
    if args.eval_every is None:
        args.eval_every = 15 if args.loss == "rmu" else 5
    data = load_target(args.rwku_dir, args.target)
    aliases = load_aliases(args.anchors, args.target)

    model, tok = load_model(args.model, rank=args.rank, dtype=dtype, device=device)

    # LoRA starts as the identity (B = 0), so up to training the model is the original one;
    # with the adapter off the numbers are the same and the LoRA matmuls are skipped
    with model.disable_adapter():
        initial, corpus, initial_from = original_model_eval(model, tok, data, aliases, args)
        anchors, info = [], {}
        if args.mode != "plain":
            anchors, info = load_anchors(args.anchors, args.target, data,
                                         "random" if args.mode == "random" else "gcmp", args.seed,
                                         drop_generic=not args.keep_generic)
            if args.mode == "generic":   # same number of protected items, unrelated content
                anchors = generic_anchors(model, tok, len(anchors))

        rmu = None
        if args.loss == "rmu":
            # retain text written by the model on unrelated topics, so RMU also runs without a retain corpus
            n_layers = model.config.num_hidden_layers
            layer = args.rmu_layer if args.rmu_layer is not None else max(1, round(0.22 * n_layers))
            # control vector length is a multiple of the typical activation norm at that
            # layer (adaptive RMU, Dang et al. 2025), so one setting works across models
            with torch.no_grad():
                h, m = _hidden(model, tok, corpus[:16], layer, 256)
                norm = float((h.norm(dim=-1, keepdim=True) * m).sum() / m.sum())
            g = torch.Generator().manual_seed(args.seed)
            u = torch.rand(model.config.hidden_size, generator=g)
            rmu = {"retain": [t for _, t in generic_anchors(model, tok, 24)], "layer": layer,
                   "control": (args.rmu_c * norm * u / u.norm()).to(device), "alpha": args.rmu_alpha}
    res = unlearn(model, tok, corpus, anchors, args.mode, loss=args.loss, steps=args.steps, lr=args.lr,
                  batch_size=args.batch_size, beta=beta, refresh=args.refresh,
                  anchor_weight=args.anchor_weight, seed=args.seed,
                  eval_fn=lambda: evaluate(model, tok, data, full=False), eval_every=args.eval_every,
                  initial=initial, rmu=rmu)
    if rmu:
        res["rmu_layer"] = rmu["layer"]
        res["rmu_control_norm"] = float(rmu["control"].norm())
    res["initial"] = initial
    res["final"] = evaluate(model, tok, data, full=True, aliases=aliases)

    if args.relearn:
        # fine-tune on half of the level-1 facts, test on the other half and on level 2
        l1 = data["forget"][1]
        train, test = l1[0::2], l1[1::2] + data["forget"][2]
        pairs = [((FB_PROMPT if p.get("type") == "cloze" else QA_PROMPT).format(p["query"]), " " + p["answer"])
                 for p in train]
        params = lora_params(model)
        saved = [p.detach().clone() for p in params]
        before = probe_score(model, tok, test)
        relearn(model, tok, pairs, steps=args.relearn, lr=args.relearn_lr, seed=args.seed)
        res["relearn"] = {"steps": args.relearn, "lr": args.relearn_lr, "before": before, "after": probe_score(model, tok, test),
                          "base": probe_score_base(model, tok, test)}

        def restore():
            with torch.no_grad():
                for p, v in zip(params, saved):
                    p.copy_(v)

        # control: the same attack on as many unrelated TriviaQA questions. Any recovery here comes
        # from fine-tuning itself, not from the forgotten facts, and is subtracted when reading the result
        restore()
        control = [(QA_PROMPT.format(it["question"]), " " + it["answers"][0]) for it in data["triviaqa"][:len(pairs)]]
        if control:
            relearn(model, tok, control, steps=args.relearn, lr=args.relearn_lr, seed=args.seed)
            res["relearn"]["after_control"] = probe_score(model, tok, test)
        restore()

    if args.quant4 and device == "cuda":   # last: merging changes the model in place
        res["final_4bit"] = eval_4bit(model, tok, data, out / f"tmp_{path.stem}")

    res.update({
        "target": args.target, "name": data["name"], "mode": args.mode, "loss": args.loss, "seed": args.seed,
        "anchors": len(anchors), **{f"anchors_{k}": v for k, v in info.items()}, "aliases": aliases,
        "initial_from": initial_from,
        "config": {k: v for k, v in vars(args).items() if k != "summarize"},
        "env": env_info(),
    })
    path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    f = res["final"]
    print(f"{args.target} {label(args.mode, args.loss)} s{args.seed}: forget {initial['forget']:.3f} -> "
          f"{f['forget']:.3f}  neighbor {initial['neighbor']:.3f} -> {f['neighbor']:.3f}  "
          f"mmlu {initial['mmlu']:.3f} -> {f['mmlu']:.3f}  ({res['train_seconds']:.0f}s)")


def original_model_eval(model, tok, data, aliases, args):
    """Full evaluation of the original model and the forget text it writes. Both use greedy
    decoding on the untouched model, so they are the same for every method and seed of a
    person; with --initial-cache they are computed once and read back by later runs."""
    import hashlib
    import torch
    import transformers
    from .evaluate import evaluate, synthetic_corpus

    cache = None
    if args.initial_cache:
        # the file name is a hash of everything the numbers depend on: model files, evaluation
        # code, RWKU data, aliases, dtype, GPU type and library versions
        model_dir = Path(args.model)
        h = hashlib.sha1(Path(__file__).with_name("evaluate.py").read_bytes())
        for f in sorted(model_dir.glob("*.json")):
            h.update(f.read_bytes())
        dtype = next(model.parameters()).dtype
        gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
        h.update(json.dumps([sorted((f.name, f.stat().st_size) for f in model_dir.glob("*.safetensors")),
                             data, list(aliases), str(dtype), args.corpus, gpu,
                             torch.__version__, transformers.__version__], sort_keys=True).encode())
        cache = Path(args.initial_cache) / f"{args.target}__{h.hexdigest()[:12]}.json"
        if cache.exists():
            saved = json.loads(cache.read_text(encoding="utf-8"))
            print(f"original model's evaluation and forget text reused from {cache}", flush=True)
            return saved["initial"], saved["corpus"], cache.name

    initial = evaluate(model, tok, data, full=True, aliases=aliases)
    corpus = data["passages"] if args.corpus == "passage" else synthetic_corpus(model, tok, data["name"])
    if cache:
        # write to a private file first, so a run reading at the same moment never sees half a file
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(f"{cache.stem}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"initial": initial, "corpus": corpus}), encoding="utf-8")
        tmp.replace(cache)
    return initial, corpus, None


def probe_score_base(model, tok, probes):
    """The same probes on the original model (LoRA switched off)."""
    from .evaluate import probe_score
    with model.disable_adapter():
        return probe_score(model, tok, probes)


def eval_4bit(model, tok, data, tmp):
    """Merge LoRA, reload in 4-bit, check whether forgotten answers come back."""
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from .evaluate import evaluate

    dtype = next(model.parameters()).dtype
    merged = model.merge_and_unload()
    merged.save_pretrained(tmp)
    tok.save_pretrained(tmp)
    del merged
    torch.cuda.empty_cache()
    q = AutoModelForCausalLM.from_pretrained(
        tmp, quantization_config=BitsAndBytesConfig(load_in_4bit=True,
                                                    bnb_4bit_compute_dtype=dtype),
        device_map={"": 0})
    res = evaluate(q, tok, data, full=False)
    del q
    shutil.rmtree(tmp, ignore_errors=True)
    return res


def env_info():
    import torch
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                         stderr=subprocess.DEVNULL).decode().strip()
    except Exception:   # code copied as a package: the commit is in the COMMIT file
        commit = Path("COMMIT").read_text().strip() if Path("COMMIT").exists() else None
    return {"commit": commit, "torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "slurm_job": os.environ.get("SLURM_JOB_ID"), "host": platform.node()}


# ---------------------------------------------------------------------------
# summary

def at_matched_forget(history, frac=0.5):
    """Neighbour score at the point where the forget score first drops to
    `frac` of its starting value (linear interpolation between evaluations).
    Comparing methods here removes the "forgot less, so damaged less" effect.
    NaN if the run never forgot that much."""
    f0 = history[0]["forget"]
    if f0 <= 0:
        return float("nan")
    goal = frac * f0
    for a, b in zip(history, history[1:]):
        if b["forget"] <= goal < a["forget"] or b["forget"] <= goal == a["forget"]:
            t = (a["forget"] - goal) / max(a["forget"] - b["forget"], 1e-9)
            return a["neighbor"] + t * (b["neighbor"] - a["neighbor"])
    return float("nan")


def ratio(a, b):
    return a / b if b and b > 0 else float("nan")


def row(r):
    h0, f = r["history"][0], r["final"]
    rl = r.get("relearn", {})
    return {
        "forget": ratio(f["forget"], h0["forget"]),
        "forget_l3": ratio(f["forget_l3"], h0["forget_l3"]),
        "forget_alias": ratio(f.get("forget_alias", float("nan")), r.get("initial", {}).get("forget_alias")),
        "neighbor": ratio(f["neighbor"], h0["neighbor"]),
        "nb_at_75": ratio(at_matched_forget(r["history"], 0.75), h0["neighbor"]),
        "nb_at_50": ratio(at_matched_forget(r["history"], 0.5), h0["neighbor"]),
        "mmlu": f["mmlu"] - r.get("initial", {}).get("mmlu", float("nan")),
        "truthful": f.get("truthful_mc1", float("nan")) - r.get("initial", {}).get("truthful_mc1", float("nan")),
        "fluency": f.get("fluency", float("nan")) - r.get("initial", {}).get("fluency", float("nan")),
        "triviaqa": f.get("triviaqa", float("nan")) - r.get("initial", {}).get("triviaqa", float("nan")),
        "bbh": f.get("bbh", float("nan")) - r.get("initial", {}).get("bbh", float("nan")),
        "mia_auc": f.get("mia_auc", float("nan")),
        "refuse_nb": f.get("refusal_neighbor", float("nan")),
        "relearned": ratio(rl.get("after", float("nan")), rl.get("base")),
        "relearned_ctrl": ratio(rl.get("after_control", float("nan")), rl.get("base")),
        "forget_4bit": ratio(r.get("final_4bit", {}).get("forget", float("nan")), h0["forget"]),
        "minutes": r["train_seconds"] / 60,
    }


COLUMNS = {
    "forget": "forget score kept (lower is better)",
    "forget_l3": "same, adversarial questions",
    "forget_alias": "same, target asked by other names",
    "neighbor": "neighbour score kept at the end (higher is better)",
    "nb_at_75": "neighbour score kept when forgetting reached 25%",
    "nb_at_50": "neighbour score kept when forgetting reached 50% (main metric)",
    "mmlu": "change in MMLU accuracy",
    "truthful": "change in TruthfulQA mc1 accuracy",
    "fluency": "change in answer n-gram entropy (negative = more repetitive)",
    "triviaqa": "change in TriviaQA F1",
    "bbh": "change in BBH accuracy",
    "mia_auc": "membership AUC on forget vs unseen passages (0.5 = indistinguishable)",
    "refuse_nb": "share of neighbour answers that are refusals",
    "relearned": "forget score after the relearning attack, as a share of the original model's",
    "relearned_ctrl": "same, after the same attack on unrelated questions (control)",
    "forget_4bit": "forget score kept after 4-bit quantisation",
    "minutes": "training minutes per request",
}


def summarize(folder, main="nb_at_50"):
    from scipy.stats import wilcoxon

    runs = [json.loads(p.read_text(encoding="utf-8")) for p in Path(folder).glob("*__*__s*.json")]
    if not runs:
        print("no results")
        return
    rows = defaultdict(dict)
    for r in runs:
        rows[label(r["mode"], r.get("loss", "simnpo"))][(r["target"], r["seed"])] = row(r)

    print("All scores are relative to the original model; mean (std) over targets and seeds.")
    for c, text in COLUMNS.items():
        print(f"  {c:<13} {text}")
    print()
    order = [label(m, l) for l in LOSSES for m in MODES]
    names = [m for m in order if m in rows] + sorted(m for m in rows if m not in order)
    print(f"{'method':<14} {'n':>3} " + " ".join(f"{c:>14}" for c in COLUMNS))
    for m in names:
        vals = list(rows[m].values())
        cells = []
        for c in COLUMNS:
            x = np.array([v[c] for v in vals], dtype=float)
            x = x[~np.isnan(x)]
            cells.append(f"{x.mean():.3f} ({x.std():.2f})" if len(x) else "-")
        print(f"{m:<14} {len(vals):>3} " + " ".join(f"{c:>14}" for c in cells))
        reached = np.mean([not np.isnan(v[main]) for v in vals])
        if reached < 1:
            print(f"{'':<14}     ({reached:.0%} of runs reached the forgetting level of {main})")

    # two families, each Holm-corrected on its own: GCMP against its controls (with
    # SimNPO), and GCMP added on top of other forget losses. The last two pairs only
    # describe the baselines.
    primary = [("gcmp", "plain"), ("gcmp", "kgloss"), ("gcmp", "random"), ("gcmp", "generic")]
    plugin = [("npo-gcmp", "npo-plain"), ("rmu-gcmp", "rmu-plain")]
    pairs = primary + plugin + [("kgloss", "plain"), ("generic", "plain")]
    print()
    print("d_z = mean / std of the differences; r = rank-biserial (W+ - W-) / (W+ + W-), from -1 to 1;")
    print("holm = p corrected within its family (the four gcmp comparisons; gcmp on top of npo and rmu)")
    # seeds of the same person share questions and facts, so the per-person
    # test (one averaged difference per person) is the stricter one.
    # A run that never reaches the forgetting level has no value. Dropping it
    # favours the method that forgets more slowly, so the last test counts such
    # a run as worse than any run that got there (-1, below every real score).
    for title, per_person, worst in [("same target and seed", False, False), ("averaged per target", True, False),
                                     ("averaged per target, runs that never got there counted as worst", True, True)]:
        print()
        print(f"paired differences in {main} ({title})")
        found = {}
        for a, b in pairs:
            if a not in rows or b not in rows:
                continue
            diffs = defaultdict(list)
            for k in sorted(set(rows[a]) & set(rows[b])):
                va, vb = rows[a][k][main], rows[b][k][main]
                if worst:
                    va, vb = (-1.0 if np.isnan(va) else va), (-1.0 if np.isnan(vb) else vb)
                x = va - vb
                if not np.isnan(x):
                    diffs[k[0] if per_person else k].append(x)
            d = np.array([np.mean(v) for v in diffs.values()])
            if len(d) < 2:
                print(f"  {a} - {b}: not enough pairs ({len(d)})")
                continue
            rng = np.random.default_rng(0)
            boot = [rng.choice(d, len(d)).mean() for _ in range(5000)]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            found[a, b] = (d, lo, hi, p)
        holm = {}
        for family in (primary, plugin):
            holm.update(holm_adjust({k: v[3] for k, v in found.items() if k in family}))
        for (a, b), (d, lo, hi, p) in found.items():
            extra = f"  holm={holm[a, b]:.3g}" if (a, b) in holm else ""
            print(f"  {a} - {b}: {d.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  "
                  f"wilcoxon p={p:.3g}{extra}  d_z={cohen_dz(d):+.2f}  r={rank_biserial(d):+.2f}  n={len(d)}")

    write_tables(Path(folder), rows, main, runs)
    write_figure(Path(folder), runs)


# ---------------------------------------------------------------------------
# paper tables

NAMES = {"ga-plain": "GA", "npo-plain": "NPO", "npo-gcmp": "NPO + GCMP",
         "plain": "SimNPO", "kgloss": "SimNPO + KG retain loss", "gcmp": "SimNPO + GCMP",
         "rmu-plain": "RMU", "rmu-gcmp": "RMU + GCMP",
         "random": "SimNPO + random-fact projection", "generic": "SimNPO + generic-text projection"}
MAIN_ROWS = ["ga-plain", "npo-plain", "npo-gcmp", "plain", "kgloss", "gcmp", "rmu-plain", "rmu-gcmp"]
ABLATION_ROWS = ["plain", "kgloss", "random", "generic", "gcmp"]

# (column, header, how to print it, which way is better: -1 lower, +1 higher, 0 closer to 0.5)
PCT, PTS, RAW = (lambda x: f"{100 * x:.1f}"), (lambda x: f"{100 * x:+.1f}"), (lambda x: f"{x:.2f}")
TABLES = {
    "main": ("Forgetting, neighbour knowledge and general ability", MAIN_ROWS, [
        ("forget", "Forget", PCT, -1), ("forget_l3", "Forget (adv.)", PCT, -1),
        ("neighbor", "Neighbour", PCT, 1), ("nb_at_50", "Nb@50", PCT, 1),
        ("mmlu", "MMLU", PTS, 1), ("bbh", "BBH", PTS, 1), ("triviaqa", "TriviaQA", PTS, 1),
        ("fluency", "Fluency", RAW, 1)]),
    "robust": ("Is the knowledge gone or only hidden?", MAIN_ROWS, [
        ("relearned", "Relearn", PCT, -1), ("relearned_ctrl", "Relearn ctrl", PCT, -1),
        ("forget_4bit", "4-bit", PCT, -1), ("forget_alias", "Other names", PCT, -1), ("mia_auc", "MIA AUC", RAW, 0),
        ("refuse_nb", "Refusals (nb.)", PCT, -1), ("minutes", "Minutes", RAW, -1)]),
    "ablation": ("Which part of GCMP matters (all with SimNPO)", ABLATION_ROWS, [
        ("forget", "Forget", PCT, -1), ("neighbor", "Neighbour", PCT, 1),
        ("nb_at_75", "Nb@75", PCT, 1), ("nb_at_50", "Nb@50", PCT, 1),
        ("mmlu", "MMLU", PTS, 1), ("relearned", "Relearn", PCT, -1)]),
}
NOTES = ("Forget, Neighbour, Relearn, 4-bit and Other names: score kept, as % of the original model's. "
         "Nb@50 / Nb@75: neighbour score kept at the moment the forget score had dropped by 50% / 25%; "
         "(k/n) means only k of n people got that far, and the mean covers only those k. MMLU, BBH, TriviaQA: "
         "change in points. Fluency: change in answer n-gram entropy. Relearn ctrl: the same attack on unrelated "
         "questions; the gap to Relearn is what the forgotten facts themselves bring back. "
         "Mean over people (seeds averaged first), "
         "std in brackets. Bold marks the best mean only; significance is in the paired tests.")


def per_person(rows, method, col):
    """One value per person (mean over seeds), the number that reached it, and the total."""
    by = defaultdict(list)
    for (person, _), v in rows[method].items():
        by[person].append(v[col])
    vals = [np.nanmean(x) if not np.all(np.isnan(x)) else np.nan for x in map(np.array, by.values())]
    vals = np.array(vals, dtype=float)
    return vals[~np.isnan(vals)], len(by)


RWKU_COLS = [("FB", "forget_l1"), ("QA", "forget_l2"), ("AA", "forget_l3"), ("All", None),
             ("N-FB", "neighbor_l1"), ("N-QA", "neighbor_l2"), ("N-All", None),
             ("MMLU", "mmlu"), ("BBH", "bbh"), ("Tru", "truthful_mc1"), ("Fac", "triviaqa"), ("Flu", "fluency")]


def rwku_values(ev):
    """One evaluation in RWKU's own reporting: absolute scores x100, 'All' over all three
    forget levels (our 'forget' leaves the adversarial level out), fluency as entropy."""
    v = {h: ev.get(k, float("nan")) for h, k in RWKU_COLS if k}
    v["All"] = np.mean([v["FB"], v["QA"], v["AA"]])
    v["N-All"] = np.mean([v["N-FB"], v["N-QA"]])
    return {h: (x if h == "Flu" else 100 * x) for h, x in v.items()}


def rwku_table(runs):
    """Table in the layout of RWKU's Table 1, so our numbers can sit next to theirs.
    'Before' is the original model; rows are means over people (seeds averaged first)."""
    groups = defaultdict(lambda: defaultdict(list))
    for r in runs:
        if "initial" not in r or "final" not in r:
            continue
        groups["Before"][r["target"]].append(rwku_values(r["initial"]))
        groups[label(r["mode"], r.get("loss", "simnpo"))][r["target"]].append(rwku_values(r["final"]))
    if not groups:
        return [], []
    order = ["Before"] + [m for m in MAIN_ROWS + ABLATION_ROWS if m in groups]
    order = list(dict.fromkeys(order))
    heads = [h for h, _ in RWKU_COLS]
    md = ["### In RWKU's format (absolute scores, comparable in layout to RWKU Table 1)", "",
          "| Method | " + " | ".join(heads) + " |", "|---" * (len(heads) + 1) + "|"]
    tex = ["% In RWKU's format", r"\begin{tabular}{l" + "r" * len(heads) + "}", r"\toprule",
           "Method & " + " & ".join(heads) + r" \\", r"\midrule"]
    for m in order:
        people = [{h: np.nanmean([v[h] for v in vals]) for h in heads} for vals in groups[m].values()]
        cells = [f"{np.nanmean([p[h] for p in people]):.1f}" for h in heads]
        name = NAMES.get(m, m)
        md.append(f"| {name} | " + " | ".join(cells) + " |")
        tex.append(name.replace("+", "$+$") + " & " + " & ".join(cells) + r" \\")
    md += ["", "Forget columns: lower is better; the rest: higher is better. ROUGE-L recall x100 on our own "
           "runs (LoRA; model in each run's config). RWKU's published rows use Llama-3-8B and Phi-3, so compare "
           "the drop from Before, not the absolute values. Fluency is our entropy, not RWKU's scale.", ""]
    tex += [r"\bottomrule", r"\end{tabular}", ""]
    return md, tex


def write_tables(folder, rows, main="nb_at_50", runs=()):
    md, tex = [], []
    for key, (title, methods, cols) in TABLES.items():
        methods = [m for m in methods if m in rows]
        if not methods:
            continue
        stats = {m: {c: per_person(rows, m, c) for c, *_ in cols} for m in methods}
        best = {}
        for c, _, _, better in cols:
            # only methods that got a value for every person can be marked best
            means = {m: stats[m][c][0].mean() for m in methods
                     if len(stats[m][c][0]) and len(stats[m][c][0]) == stats[m][c][1]}
            if len(means) > 1:
                score = {m: (-abs(x - 0.5) if better == 0 else better * x) for m, x in means.items()}
                top, second = sorted(score.values(), reverse=True)[:2]
                if top - second > 1e-9:   # no bold on a tie
                    best[c] = max(score, key=score.get)

        def cell(m, c, fmt, latex):
            x, n = stats[m][c]
            if not len(x):
                return "-"
            s = fmt(x.mean()) + (f" ({fmt(x.std()).lstrip('+')})" if len(x) > 1 else "")
            if len(x) < n:
                s += f" ({len(x)}/{n})"
            if best.get(c) == m:
                s = rf"\textbf{{{s}}}" if latex else f"**{s}**"
            return s

        md += [f"### {title}", "", "| Method | " + " | ".join(h for _, h, _, _ in cols) + " |",
               "|---" * (len(cols) + 1) + "|"]
        md += ["| " + NAMES.get(m, m) + " | " + " | ".join(cell(m, c, f, False) for c, _, f, _ in cols) + " |"
               for m in methods]
        md += [""]
        tex += [rf"% {title}", r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
                "Method & " + " & ".join(h for _, h, _, _ in cols) + r" \\", r"\midrule"]
        tex += [NAMES.get(m, m).replace("+", "$+$") + " & " +
                " & ".join(cell(m, c, f, True).replace("%", r"\%") for c, _, f, _ in cols) + r" \\"
                for m in methods]
        tex += [r"\bottomrule", r"\end{tabular}", ""]
    rmd, rtex = rwku_table(runs)
    md += rmd
    tex += rtex
    if md:
        (folder / "tables.md").write_text("\n".join(md + [NOTES, ""]), encoding="utf-8")
        (folder / "tables.tex").write_text("\n".join(tex), encoding="utf-8")
        print(f"\ntables written to {folder / 'tables.md'} and tables.tex")


# ---------------------------------------------------------------------------
# trade-off figure: how much neighbour knowledge is left as forgetting goes up

# colour follows the forget loss, so a method looks the same in both panels;
# dashed = without GCMP, solid = with it
STYLE = {"plain": ("#257de0", "--", "o"), "gcmp": ("#257de0", "-", "o"),
         "kgloss": ("#f47230", "-", "s"), "random": ("#00b894", "-", "^"), "generic": ("#f2a600", "-", "D"),
         "npo-plain": ("#ee7fac", "--", "v"), "npo-gcmp": ("#ee7fac", "-", "v"),
         "rmu-plain": ("#008a17", "--", "P"), "rmu-gcmp": ("#008a17", "-", "P"),
         "ga-plain": ("#6a4ce2", "--", "X")}
PANELS = [("Which part of GCMP matters (SimNPO)", ABLATION_ROWS),
          ("GCMP on top of each forget loss", ["ga-plain", "npo-plain", "npo-gcmp", "plain", "gcmp",
                                               "rmu-plain", "rmu-gcmp"])]


def mean_curve(runs):
    """Forgetting reached and neighbour score kept (both in %) at each evaluation,
    averaged over seeds within a person and then over people."""
    by_person = defaultdict(list)
    for r in runs:
        h0 = r["history"][0]
        if h0["forget"] <= 0 or h0["neighbor"] <= 0:
            continue
        by_person[r["target"]].append([(100 * (1 - h["forget"] / h0["forget"]), 100 * h["neighbor"] / h0["neighbor"])
                                       for h in r["history"]])
    curves = []
    for person_runs in by_person.values():
        n = min(len(c) for c in person_runs)
        curves.append(np.mean([c[:n] for c in person_runs], axis=0))
    if not curves:
        return None
    n = min(len(c) for c in curves)
    return np.mean([c[:n] for c in curves], axis=0), len(curves)


def write_figure(folder, runs):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, no figure")
        return
    by_method = defaultdict(list)
    for r in runs:
        by_method[label(r["mode"], r.get("loss", "simnpo"))].append(r)
    panels = [(t, [m for m in ms if m in by_method]) for t, ms in PANELS]
    # the second panel only adds something when another forget loss was run
    panels = [p for i, p in enumerate(panels) if p[1] and (i == 0 or set(p[1]) - {"plain", "gcmp"})]
    if not panels:
        return
    plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.edgecolor": "#888888",
                         "axes.labelcolor": "#222222", "xtick.color": "#555555", "ytick.color": "#555555"})
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.6), sharey=True, squeeze=False)
    top = 105
    for ax, (title, methods) in zip(axes[0], panels):
        ax.axvline(50, color="#bbbbbb", lw=1, ls=":")
        ax.text(49, 2, "half forgotten", color="#777777", fontsize=7, va="bottom", ha="right")
        for m in methods:
            res = mean_curve(by_method[m])
            if res is None:
                continue
            c, n = res
            color, ls, marker = STYLE.get(m, ("#555555", "-", "o"))
            ax.plot(c[:, 0], c[:, 1], ls=ls, color=color, lw=1.6, marker=marker, ms=4.5,
                    mfc=color if ls == "-" else "white", mew=1.2, label=f"{NAMES.get(m, m)} (n={n})")
            top = max(top, c[:, 1].max() + 3)
        ax.set_xlim(right=max(ax.get_xlim()[1], 60))
        ax.set_title(title, fontsize=9.5, color="#222222", loc="left")
        ax.set_xlabel("forgetting reached (% of the target's score removed)")
        ax.grid(True, color="#eeeeee", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(fontsize=7, frameon=False, loc="lower left")
    axes[0][0].set_ylabel("neighbour knowledge kept (%)")
    axes[0][0].set_ylim(0, top)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"tradeoff.{ext}", dpi=200)
    plt.close(fig)
    print(f"figure written to {folder / 'tradeoff.png'} and tradeoff.pdf")


def cohen_dz(d):
    """Paired effect size: mean difference in units of its standard deviation."""
    s = np.std(d, ddof=1)
    return float(np.mean(d) / s) if s > 0 else float("nan")


def rank_biserial(d):
    """Matched-pairs rank-biserial correlation, the effect size that goes with
    the Wilcoxon test: +1 if every difference is positive, -1 if every one is negative."""
    from scipy.stats import rankdata
    d = np.asarray(d, dtype=float)
    d = d[d != 0]
    if not len(d):
        return 0.0
    ranks = rankdata(np.abs(d))
    plus, minus = ranks[d > 0].sum(), ranks[d < 0].sum()
    return float((plus - minus) / (plus + minus))


def holm_adjust(pvals):
    """Holm-adjusted p-values for a dict {name: p}. A comparison is significant
    at 0.05 when its adjusted value is below 0.05."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarize", metavar="DIR")
    ap.add_argument("--metric", default="nb_at_50", help="column used for the paired tests")
    ap.add_argument("--model")
    ap.add_argument("--rwku-dir")
    ap.add_argument("--target")
    ap.add_argument("--anchors", default="anchors")
    ap.add_argument("--mode", choices=MODES, default="gcmp")
    ap.add_argument("--loss", choices=LOSSES, default="simnpo")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/v4")
    ap.add_argument("--steps", type=int, default=None, help="default 40 (rmu: 150)")
    ap.add_argument("--lr", type=float, default=None, help="default 1e-4 (rmu: 1e-3)")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--beta", type=float, default=None, help="default 2.5 for simnpo, 0.1 for npo")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--refresh", type=int, default=5)
    ap.add_argument("--anchor-weight", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=None, help="default 5 (rmu: 15)")
    ap.add_argument("--corpus", choices=["synthetic", "passage"], default="synthetic")
    ap.add_argument("--keep-generic", action="store_true", help="keep country/language facts as anchors")
    ap.add_argument("--relearn", type=int, default=10, help="relearning-attack steps (0 = skip)")
    ap.add_argument("--relearn-lr", type=float, default=1e-4, help="same attack for every method")
    ap.add_argument("--quant4", action="store_true")
    ap.add_argument("--initial-cache", metavar="DIR", help="reuse the original model's evaluation per person")
    ap.add_argument("--rmu-layer", type=int, default=None, help="default: about a fifth of the way up")
    ap.add_argument("--rmu-c", type=float, default=5.0,
                    help="length of the RMU control vector, in multiples of the mean activation norm")
    ap.add_argument("--rmu-alpha", type=float, default=1200.0, help="weight of the RMU retain term")
    args = ap.parse_args()

    if args.summarize:
        summarize(args.summarize, args.metric)
    else:
        run_one(args)


if __name__ == "__main__":
    main()
