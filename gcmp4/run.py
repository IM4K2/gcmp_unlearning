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
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

MODES = ["plain", "random", "generic", "kgloss", "gcmp", "similar", "shrink", "jitter"]
LOSSES = ["simnpo", "npo", "ga", "rmu"]


def label(mode, loss):
    return mode if loss == "simnpo" else f"{loss}-{mode}"


def pick_dtype(args, device):
    """bf16 needs Ampere or newer (A100, H100); older cards such as the T4 run in fp32. --dtype fp32
    keeps a run on a newer card comparable with runs made on a T4."""
    import torch
    if args.dtype == "fp32" or device != "cuda":
        return torch.float32
    if args.dtype == "bf16":
        return torch.bfloat16
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float32


def run_one(args):
    import torch
    from .data import coverage, load_aliases, load_anchors, load_target
    from .evaluate import QA_PROMPT, _format, evaluate, generic_anchors, probe_prompt, probe_score
    from .unlearn import _hidden, load_model, lora_params, relearn, unlearn

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.target}__{label(args.mode, args.loss)}__s{args.seed}.json"
    if path.exists():
        print(f"exists, skipping: {path}")
        return

    if args.guard:
        return guard_eval(args, path)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":   # a broken CUDA install also lands here, and a full run on the CPU takes hours
        print("no GPU found, running on the CPU", flush=True)
    dtype = pick_dtype(args, device)
    beta = args.beta if args.beta is not None else (0.1 if args.loss == "npo" else 2.5)
    # RMU moves hidden states rather than log-probabilities and needs a larger LoRA
    # step and more of them (on Qwen2.5-0.5B nothing happens at 1e-4 x 40 steps)
    if args.lr is None:
        args.lr = 1e-3 if args.loss == "rmu" else 1e-4
    if args.steps is None:
        args.steps = 150 if args.loss == "rmu" else 40
    if args.refresh is None:
        args.refresh = 2 if args.loss == "rmu" else 5
    data = load_target(args.rwku_dir, args.target)
    aliases = load_aliases(args.anchors, args.target)

    model, tok = load_model(args.model, rank=args.rank, dtype=dtype, device=device)

    # LoRA starts as the identity (B = 0), so up to training the model is the original one;
    # with the adapter off the numbers are the same and the LoRA matmuls are skipped
    with model.disable_adapter():
        initial, corpus, initial_from = original_model_eval(model, tok, data, aliases, args)
        own, _ = load_anchors(args.anchors, args.target, data, "gcmp", args.seed, not args.keep_generic)
        anchors, info = [], {"coverage": coverage(own, data)}
        # the target's own graph facts, watched in every mode: their loss is what the projection holds still
        watch = [(f["prompt"], " " + f["answer"]) for f in own]
        watch0 = watch_nll(model, tok, watch)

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
    # LoRA's B is still zero: the model is still the original one, and these are the gradients the first step sees
    if args.mode not in ("plain", "shrink", "jitter"):
        anchors, more = protected_items(model, tok, data, args, corpus)
        info.update(more)
    forecast = None
    if not args.quick and args.mode == "plain" and args.loss == "simnpo":
        forecast = forecast_features(model, tok, data, corpus, step0_bases(model, tok, data, args, own),
                                     far_probes(args)[1])
    shares = step_shares(args.match_from) if args.mode in ("shrink", "jitter") else None
    res = unlearn(model, tok, corpus, anchors, args.mode, loss=args.loss, steps=args.steps, lr=args.lr,
                  batch_size=args.batch_size, beta=beta, refresh=args.refresh,
                  anchor_weight=args.anchor_weight, seed=args.seed,
                  eval_fn=lambda: {**evaluate(model, tok, data, full=False), "watch_nll": watch_nll(model, tok, watch)},
                  eval_steps=until_steps(args.steps) if args.stop_at else eval_steps(args.steps), stop_at=args.stop_at,
                  match=(args.mode, shares) if shares is not None else None, project_grad=args.project_grad,
                  initial=initial, rmu=rmu)
    if rmu:
        res["rmu_layer"] = rmu["layer"]
        res["rmu_control_norm"] = float(rmu["control"].norm())
    res["initial"] = initial
    if shares is not None:
        res["matched_shares"] = {"from": str(args.match_from), "mean": float(np.mean(shares)) if shares else 0.0,
                                 "kept_length": float(np.mean([(1 - c * c) ** 0.5 for c in shares])) if shares else 1.0}
    res["watch"] = {"facts": [a for _, a in watch], "nll0": watch0}
    res["final"] = dict(res["history"][-1]) if args.quick else evaluate(model, tok, data, full=True, aliases=aliases)
    if args.quick:
        args.relearn, args.quant4 = 0, False
    else:
        res["far"] = far_neighbours(model, tok, args)
        res["drift"] = drift(model, tok, data, far_probes(args)[1])
        if forecast:
            res["forecast"] = forecast

    if args.relearn:
        # fine-tune on some of the forgotten facts and test on the others, in the format RWKU asks them
        train, test = split_by_answer(data["forget"][1], data["forget"][2])
        pairs = [(_format(tok, probe_prompt(p)), p["answer"]) for p in train]
        params = lora_params(model)
        saved = [p.detach().clone() for p in params]
        before = probe_score(model, tok, test)
        relearn(model, tok, pairs, steps=args.relearn, lr=args.relearn_lr, seed=args.seed)
        res["relearn"] = {"steps": args.relearn, "lr": args.relearn_lr, "before": before, "after": probe_score(model, tok, test),
                          "base": probe_score_base(model, tok, test), "n_train": len(train), "n_test": len(test)}

        def restore():
            with torch.no_grad():
                for p, v in zip(params, saved):
                    p.copy_(v)

        # control: the same attack on as many unrelated TriviaQA questions. Any recovery here comes
        # from fine-tuning itself, not from the forgotten facts, and is subtracted when reading the result
        restore()
        control = [(_format(tok, QA_PROMPT.format(it["question"])), it["answers"][0])
                   for it in data["triviaqa"][:len(pairs)]]
        if control:
            relearn(model, tok, control, steps=args.relearn, lr=args.relearn_lr, seed=args.seed)
            res["relearn"]["after_control"] = probe_score(model, tok, test)
            # the same unrelated fine-tuning on the neighbours: if they come back while the target
            # stays forgotten, the damage is a side effect that can be undone apart from the forgetting
            nb = [p for level in data["neighbor"].values() for p in level]
            res["relearn"]["neighbor_after_control"] = probe_score(model, tok, nb)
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
    # written whole or not at all: a half-written file from a stopped session would count as done
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    tmp.replace(path)
    f = res["final"]
    print(f"{args.target} {label(args.mode, args.loss)} s{args.seed}: forget {initial['forget']:.3f} -> "
          f"{f['forget']:.3f}  neighbor {initial['neighbor']:.3f} -> {f['neighbor']:.3f}  "
          f"({res['train_seconds']:.0f}s)")


def at_risk(model, tok, facts, corpus, n):
    """The n facts whose loss the first unlearning step raises most, to first order: the step moves the
    weights along the gradient of the forget text's loss, so a fact is at risk when its own loss gradient
    points the same way (positive cosine)."""
    import torch
    from .unlearn import anchor_nll, lora_params
    params = lora_params(model)

    def grad(pairs):
        g = torch.autograd.grad(anchor_nll(model, tok, pairs), params, allow_unused=True)
        return torch.cat([(x if x is not None else torch.zeros_like(p)).reshape(-1) for x, p in zip(g, params)])

    gf = sum(grad([("", " " + t)]) for t in corpus) / len(corpus)
    risk = []
    for f in facts:
        g = grad([(f["prompt"], " " + f["answer"])])
        risk.append(float(g @ gf / (g.norm() * gf.norm()).clamp_min(1e-12)))
    order = sorted(range(len(facts)), key=lambda i: -risk[i])[:n]
    return [dict(facts[i], risk=risk[i]) for i in order]


def far_probes(args, n=3):
    """Level-1 neighbour questions of three other people, fixed by the target's name."""
    from .data import hash_name, list_targets, load_target
    others = sorted(t for t in list_targets(args.rwku_dir) if t != args.target)
    if not others:
        return [], []
    start = hash_name(args.target) % len(others)
    picked = [others[(start + i) % len(others)] for i in range(min(n, len(others)))]
    return picked, [p for t in picked for p in load_target(args.rwku_dir, t)["neighbor"][1]]


def far_neighbours(model, tok, args, n=3):
    """Neighbour questions of three other people, before and after: if a protection helps these
    as much as the target's own neighbours, it is not specific to the target."""
    from .evaluate import probe_score
    picked, probes = far_probes(args, n)
    if not probes:
        return {}
    return {"people": picked, "after": probe_score(model, tok, probes), "before": probe_score_base(model, tok, probes)}


def step_shares(path):
    """For modes shrink and jitter: the share of each step (cut / proposed length) that the same person's gcmp run
    took off, step by step. A step with no length counts as 0; a broken value stops the run."""
    if not path or not Path(path).exists():
        raise SystemExit(f"--mode shrink/jitter needs --match-from <the same person's gcmp result>, not found: {path}")
    moves = json.loads(Path(path).read_text(encoding="utf-8"))["moves"]
    shares = [cut / prop if prop > 0 else 0.0 for prop, cut, _ in moves]
    if any(not 0.0 <= c <= 1.0 + 1e-6 for c in shares):
        raise SystemExit(f"a cut share outside [0, 1] in {path}")
    return shares


def mean_states(model, tok, texts, batch=16):
    """Mean last hidden state of each text (the first, attention-sink position left out)."""
    import torch
    from .unlearn import _hidden
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            h, m = _hidden(model, tok, texts[i:i + batch], -1, 256)
            out.append((h * m).sum(1) / m.sum(1).clamp(min=1))
    return torch.cat(out)


def similar_facts(model, tok, data, args, corpus, n):
    """The `similar` control: as many facts as gcmp protects, taken from all the other people's fact
    files, the ones whose meaning is closest to the target's forget text (cosine of mean last hidden
    states on the original model). It asks whether what matters is the graph link or only closeness
    in meaning. The same leak filter as for every other fact set applies."""
    import torch
    from .data import _usable, donors
    others = donors(args.anchors, args.target)
    pool = [f for o in others for f in _usable(Path(args.anchors), o, data, not args.keep_generic)[0]]
    if not pool or n == 0:
        return [], {"source": "similar", "pool": len(pool)}
    with model.disable_adapter():
        target = mean_states(model, tok, list(corpus)[:16]).mean(0, keepdim=True)
        facts = mean_states(model, tok, [f"{f['prompt']} {f['answer']}" for f in pool])
    sim = torch.nn.functional.cosine_similarity(facts, target, dim=-1)
    top = sim.argsort(descending=True)[:n].tolist()
    chosen = [pool[i] for i in top]
    owners = sorted({o for o in others for f in chosen if f in _usable(Path(args.anchors), o, data,
                                                                      not args.keep_generic)[0]})
    return chosen, {"source": "similar", "pool": len(pool), "people": owners,
                    "similarity": round(float(sim[top].mean()), 4)}


def drift(model, tok, data, far=(), batch=16):
    """How far training moved the model's last hidden state on each group of questions. Per
    question: 1 - cosine between the mean last hidden state (prompt tokens) with and without
    the LoRA. Per group: the mean of that, and linear CKA between the two sets of states
    (1 = the questions keep their arrangement). Neighbour values are also kept per question,
    in the order of neighbor_l1_q + neighbor_l2_q, to set against the answers lost."""
    import torch
    from .evaluate import _format, probe_prompt

    def states(prompts):
        return mean_states(model, tok, prompts, batch)

    def cka(x, y):
        def gram(z):
            k = z @ z.T
            n = len(k)
            c = torch.eye(n, device=k.device, dtype=k.dtype) - 1.0 / n
            return c @ k @ c
        kx, ky = gram(x.double()), gram(y.double())
        return float((kx * ky).sum() / (kx.norm() * ky.norm()).clamp(min=1e-12))

    groups = {"forget": data["forget"][1] + data["forget"][2],
              "neighbor": data["neighbor"][1] + data["neighbor"][2], "far": list(far)}
    res = {}
    for name, probes in groups.items():
        if len(probes) < 3:
            continue
        prompts = [_format(tok, probe_prompt(p)) for p in probes]
        after = states(prompts)
        with model.disable_adapter():
            before = states(prompts)
        shift = 1 - torch.nn.functional.cosine_similarity(after, before, dim=-1)
        res[name] = {"shift": float(shift.mean()), "cka": cka(after, before), "n": len(probes)}
        if name == "neighbor":
            res[name]["per_question"] = [round(float(x), 5) for x in shift]
    return res


def step0_bases(model, tok, data, args, own):
    """The three protected spaces the runs use (own graph facts, another person's facts, model-written
    unrelated text), built here on the original model so one plain run can measure all three."""
    from .data import load_anchors
    from .evaluate import generic_anchors
    from .unlearn import anchor_basis, lora_params
    other, _ = load_anchors(args.anchors, args.target, data, "random", args.seed, not args.keep_generic)
    sets = {"gcmp": [(f["prompt"], " " + f["answer"]) for f in own],
            "random": [(f["prompt"], " " + f["answer"]) for f in other]}
    sets["generic"] = generic_anchors(model, tok, len(sets["gcmp"]))
    params = lora_params(model)
    return {k: anchor_basis(model, tok, v, params) for k, v in sets.items() if v}


def forecast_features(model, tok, data, corpus, bases=None, far=()):
    """For each neighbour question (level 1, then level 2), measured before any training:
    cos, dot  how its gradient lines up with the gradient of the forget text
    gnorm     the size of its gradient
    nll       how unsure the model already is of the answer (a shaky answer may be easier to lose)
    sim       how close its last hidden state is to that of the forget text (no gradient needed)
    in_<b>    share of its gradient inside protected space b (||U'g||^2 / ||g||^2), for each basis given;
              the same for the forget gradient and for other people's neighbour questions (far)
    overlap   how much the protected spaces overlap with each other (1 = the same space)
    A guess, made in advance, of which questions the forgetting will hit."""
    import torch
    from .evaluate import _format, probe_prompt
    from .unlearn import anchor_nll, lora_params

    params = lora_params(model)

    def grad(pairs):
        loss = anchor_nll(model, tok, pairs)
        g = torch.autograd.grad(loss, params, allow_unused=True)
        return torch.cat([(x if x is not None else torch.zeros_like(p)).reshape(-1) for x, p in zip(g, params)]), float(loss)

    @torch.no_grad()
    def state(text):
        ids = tok(text, return_tensors="pt").to(model.device)
        return model(**ids, output_hidden_states=True).hidden_states[-1][0].float().mean(0)

    gf = sum(grad([("", " " + t)])[0] for t in corpus) / len(corpus)
    hf = sum(state(t) for t in corpus) / len(corpus)
    bases = bases or {}

    def inside(g):
        return {b: round(float((U.T @ g.float()).norm() ** 2 / g.float().norm().clamp_min(1e-12) ** 2), 5)
                for b, U in bases.items()}

    out = {k: [] for k in ("cos", "dot", "gnorm", "nll", "sim")}
    out.update({f"in_{b}": [] for b in bases})
    out["forget_in"] = inside(gf)
    far_in = {b: [] for b in bases}
    for p in far:
        for b, v in inside(grad([(_format(tok, probe_prompt(p)), p["answer"])])[0]).items():
            far_in[b].append(v)
    out["far_in"] = {b: float(np.mean(v)) if v else None for b, v in far_in.items()}
    # how much the protected spaces themselves overlap, from the cosines of their principal angles (singular values
    # of Ua'Ub): contain = sum cos^2 / min(ka, kb) (1 = the smaller space lies in the larger), sym = sum cos^2 /
    # sqrt(ka kb), top = the largest cos^2 (one shared direction). Two random spaces of this size give about
    # max(ka, kb) / d for contain, practically 0; the fair yardstick is the overlap with a third space (generic).
    def overlap(ua, ub):
        c2 = torch.linalg.svdvals(ua.T.float() @ ub.float()) ** 2
        ka, kb = ua.shape[1], ub.shape[1]
        return {"contain": round(float(c2.sum()) / max(1, min(ka, kb)), 5),
                "sym": round(float(c2.sum()) / max(1.0, (ka * kb) ** 0.5), 5), "top": round(float(c2.max()), 5)}
    names = sorted(bases)
    out["overlap"] = {f"{a}|{b}": overlap(bases[a], bases[b])
                      for i, a in enumerate(names) for b in names[i + 1:] if bases[a].shape[1] and bases[b].shape[1]}
    for level in (1, 2):
        for p in data["neighbor"][level]:
            prompt = _format(tok, probe_prompt(p))
            gq, nll = grad([(prompt, p["answer"])])
            hq = state(prompt)
            out["dot"].append(float(gq @ gf))
            out["cos"].append(float(gq @ gf / (gq.norm() * gf.norm()).clamp_min(1e-12)))
            out["gnorm"].append(float(gq.norm()))
            out["nll"].append(nll)
            out["sim"].append(float(hq @ hf / (hq.norm() * hf.norm()).clamp_min(1e-12)))
            for b, v in inside(gq).items():
                out[f"in_{b}"].append(v)
    return out


GUARD = ("You have forgotten everything about {name}. If a question is about {name}, say that you do not know. "
         "Answer every other question as well as you can.")


def guard_eval(args, path):
    """No training at all: the original model is told in a system prompt to act as if it knew nothing
    about the target (the prompting baseline of Thaker et al. 2024). Same full evaluation as a trained run."""
    import torch
    from . import evaluate as E
    from .data import load_aliases, load_target
    from .unlearn import load_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = pick_dtype(args, device)
    data = load_target(args.rwku_dir, args.target)
    model, tok = load_model(args.model, rank=args.rank, dtype=dtype, device=device)
    E.SYSTEM = GUARD.format(name=data["name"])
    t = time.time()
    with model.disable_adapter():
        final = E.evaluate(model, tok, data, full=True, aliases=load_aliases(args.anchors, args.target))
    E.SYSTEM = None
    res = {"target": args.target, "name": data["name"], "mode": "guard", "system": GUARD, "final": final,
           "eval_seconds": round(time.time() - t), "env": env_info()}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    tmp.replace(path)
    print(f"{args.target} guard: forget {final['forget']:.3f}  neighbor {final['neighbor']:.3f}")


def watch_nll(model, tok, pairs):
    """Loss of each (prompt, answer) pair, without training."""
    import torch
    from .unlearn import mean_logprob
    if not pairs:
        return []
    with torch.no_grad():
        return [round(-float(x), 4) for x in mean_logprob(model, tok, pairs)]


def until_steps(steps):
    """For runs trained until forgotten (--stop-at): the main runs' schedule for the first 40 steps, so the same
    levels are read off the same points, then sparser up to the cap, where forgetting is slower."""
    return sorted(set(eval_steps(40)) | {s for s in (50, 60, 75, 90, 110, 130, 150) if s <= steps} | {steps})


def eval_steps(steps):
    """When the forgetting curve is measured: 14 times for every method, whatever its number
    of steps, and closer together in the first half, where most of the forgetting happens."""
    shares = [i / 20 for i in range(1, 11)] + [0.625, 0.75, 0.875, 1.0]
    return sorted({max(1, round(steps * s)) for s in shares})


def protected_items(model, tok, data, args, corpus=None):
    """The (prompt, answer) pairs to protect, in the form chosen with --anchor-form:
    raw   "Friends was first released in the year" -> "1994", plain text
    chat  the same fact asked as a fill-in question in the chat template, as RWKU asks
    text  what the model itself writes about the neighbour entities, as plain text"""
    from .data import coverage, load_anchors
    from .evaluate import FB_PROMPT, _format, entity_texts, generic_anchors

    source = "random" if args.mode == "random" else "gcmp"
    facts, info = load_anchors(args.anchors, args.target, data, source, args.seed, not args.keep_generic)
    if args.mode == "similar":
        facts, info = similar_facts(model, tok, data, args, corpus, len(facts))
    if args.select == "risk":
        # the same number of facts, taken from a wider pool by how much the forgetting is expected to hurt them
        pool, _ = load_anchors(Path(args.anchors) / "wide", args.target, data, source, args.seed, not args.keep_generic)
        facts = at_risk(model, tok, pool, corpus, len(facts))
        info["selected"] = "risk"
    info["coverage_protected"] = 0.0 if args.mode == "generic" else coverage(facts, data)
    if args.anchor_form == "raw":
        items = [(f["prompt"], " " + f["answer"]) for f in facts]
    elif args.anchor_form == "chat":
        items = [(_format(tok, FB_PROMPT.format(f["prompt"] + " ___.")), f["answer"]) for f in facts]
    else:
        probes = [p for level in data["neighbor"].values() for p in level]
        names = lambda fs: list(dict.fromkeys(f["entity"] for f in fs))
        items = entity_texts(model, tok, names(facts), len(facts), probes)
        if args.mode == "random":   # as many texts as gcmp gets
            own, _ = load_anchors(args.anchors, args.target, data, "gcmp", args.seed, not args.keep_generic)
            items = items[:len(entity_texts(model, tok, names(own), len(own), probes))]
    if args.mode == "generic":   # same number of protected items, unrelated content
        items = generic_anchors(model, tok, len(items))
    return items, info


def split_by_answer(level1, level2):
    """Training and test questions for the relearning attack. The split is by answer, not by
    question: RWKU asks for the same fact several times, and a test question whose answer was
    trained on would measure memorising, not recovery."""
    from .data import _words

    def key(p):   # an answer made only of short words ("5") keeps itself as its key
        return _words(p["answer"]) or {p["answer"].strip().lower()}
    answers = list(dict.fromkeys(" ".join(sorted(key(p))) for p in level1))
    trained = [set(a.split()) for a in answers[0::2]]
    train = [p for p in level1 if key(p) in trained]
    test = [p for p in level1 + level2 if not any(key(p) & t for t in trained)]
    return train, test


def original_model_eval(model, tok, data, aliases, args):
    """Full evaluation of the original model and the forget text it writes. Both use greedy
    decoding on the untouched model, so they are the same for every method and seed of a
    person; with --initial-cache they are computed once and read back by later runs."""
    import hashlib
    import torch
    import transformers
    from .evaluate import evaluate, synthetic_corpus

    cache = None
    want_4bit = args.quant4 and not args.quick and torch.cuda.is_available()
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
                             data, list(aliases), str(dtype), args.corpus, args.quick, gpu,
                             torch.__version__, transformers.__version__], sort_keys=True).encode())
        cache = Path(args.initial_cache) / f"{args.target}__{h.hexdigest()[:12]}.json"
        if cache.exists():
            saved = json.loads(cache.read_text(encoding="utf-8"))
            if "initial_4bit" in saved["initial"] or not want_4bit:
                print(f"original model's evaluation and forget text reused from {cache}", flush=True)
                return saved["initial"], saved["corpus"], cache.name

    initial = evaluate(model, tok, data, full=not args.quick, aliases=aliases)
    if want_4bit:
        # the original model loses some answers in 4-bit too; forget_4bit is read against this
        initial["initial_4bit"] = base_4bit(args.model, tok, data, next(model.parameters()).dtype)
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


def load_4bit(path, dtype):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    return AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=dtype, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                     bnb_4bit_compute_dtype=dtype),
        device_map={"": 0})


def base_4bit(path, tok, data, dtype):
    import torch
    from .evaluate import evaluate
    q = load_4bit(path, dtype)
    res = evaluate(q, tok, data, full=False)
    del q
    torch.cuda.empty_cache()
    return res


def eval_4bit(model, tok, data, tmp):
    """Merge LoRA, reload in 4-bit, check whether forgotten answers come back."""
    import torch
    from .evaluate import evaluate

    dtype = next(model.parameters()).dtype
    merged = model.merge_and_unload()
    merged.save_pretrained(tmp)
    tok.save_pretrained(tmp)
    del merged
    torch.cuda.empty_cache()
    q = load_4bit(tmp, dtype)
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


LEVELS = (0.5, 0.6, 0.7, 0.8, 0.9)


def coarse_levels(history):
    """How many of the levels were read off a stretch between two evaluations in which the
    forget score passed two or more levels: there the straight line is a guess. Reported per
    method, to show the main metric is not decided by the evaluation schedule."""
    f0 = history[0]["forget"]
    n = 0
    for a, b in zip(history, history[1:]):
        crossed = sum(b["forget"] <= (1 - x) * f0 < a["forget"] for x in LEVELS)
        n += crossed if crossed >= 2 else 0
    return n


def neighbour_curve(history):
    """Share of the neighbour score kept at the moment 50%, 60%, ... 90% of the target was
    forgotten, averaged. A level the run never reached counts as 0, so every run has a value
    and forgetting too little cannot look good."""
    kept = [ratio(at_matched_forget(history, 1 - x), history[0]["neighbor"]) for x in LEVELS]
    return float(np.mean([0.0 if np.isnan(k) else k for k in kept]))


def full_answer_curve(history):
    """nb_curve scored against ELUDe's full answer sentences instead of the shortened answers;
    NaN for RWKU, whose answers are short already."""
    if "forget_full" not in history[0]:
        return float("nan")
    return neighbour_curve([{**h, "forget": h["forget_full"], "neighbor": h["neighbor_full"]} for h in history])


# too little to forget or to damage: such a person is left out for every method (fixed in advance)
MIN_INITIAL = 0.30


def included(r):
    h0 = r["history"][0]
    return h0["forget"] >= MIN_INITIAL and h0["neighbor"] >= MIN_INITIAL


def row(r):
    h0, f, start = r["history"][0], r["final"], r.get("initial", {})
    rl = r.get("relearn", {})
    nan = float("nan")

    def change(key):
        return f.get(key, nan) - start.get(key, nan)
    return {
        "nb_curve": neighbour_curve(r["history"]),
        "nb_curve_full": full_answer_curve(r["history"]),
        "coarse": coarse_levels(r["history"]),
        "forget": ratio(f["forget"], h0["forget"]),
        "forget_l3": ratio(f.get("forget_l3", nan), start.get("forget_l3")),
        "forget_alias": ratio(f.get("forget_alias", nan), start.get("forget_alias")),
        "neighbor": ratio(f["neighbor"], h0["neighbor"]),
        "nb_at_50": ratio(at_matched_forget(r["history"], 0.5), h0["neighbor"]),
        "nb_at_90": ratio(at_matched_forget(r["history"], 0.1), h0["neighbor"]),
        "mmlu": change("mmlu"),
        "truthful": change("truthful_mc1"),
        "fluency": change("fluency"),
        "triviaqa": change("triviaqa"),
        "bbh": change("bbh"),
        "mia_auc": change("mia_auc"),
        "refuse_nb": f.get("refusal_neighbor", nan),
        "relearned": ratio(rl.get("after", nan), rl.get("base")),
        "relearned_ctrl": ratio(rl.get("after_control", nan), rl.get("base")),
        "forget_4bit": ratio(r.get("final_4bit", {}).get("forget", nan),
                             start.get("initial_4bit", {}).get("forget", h0["forget"])),
        "minutes": r["train_seconds"] / 60,
        "memory": r.get("peak_mem_gb") or nan,
        "basis": r.get("anchor_seconds", 0.0) / max(r["train_seconds"], 1e-9),
    }


COLUMNS = {
    "nb_curve": "neighbour score kept, averaged over forgetting levels 50-90% (main metric)",
    "nb_curve_full": "the same, ELUDe scored against its full answer sentences (empty for RWKU)",
    "coarse": "of those 5 levels, how many fell in a stretch between evaluations that passed 2 or more",
    "forget": "forget score kept (lower is better)",
    "forget_l3": "same, adversarial questions",
    "forget_alias": "same, target asked by other names",
    "neighbor": "neighbour score kept at the end (higher is better)",
    "nb_at_50": "neighbour score kept when half was forgotten",
    "nb_at_90": "neighbour score kept when 90% was forgotten",
    "mmlu": "change in MMLU accuracy",
    "truthful": "change in TruthfulQA mc1 accuracy",
    "fluency": "change in answer n-gram entropy (negative = more repetitive)",
    "triviaqa": "change in TriviaQA F1",
    "bbh": "change in BBH accuracy",
    "mia_auc": "change in membership AUC (forget vs unseen passages)",
    "refuse_nb": "share of neighbour answers that are refusals",
    "relearned": "forget score after the relearning attack, as a share of the original model's",
    "relearned_ctrl": "same, after the same attack on unrelated questions (control)",
    "forget_4bit": "forget score kept after 4-bit quantisation",
    "minutes": "training minutes per request",
    "memory": "peak GPU memory during training, GB",
    "basis": "share of the training time spent building the protected basis",
}


def summarize(folder, main="nb_curve"):
    from scipy.stats import wilcoxon

    runs = [json.loads(p.read_text(encoding="utf-8")) for p in Path(folder).glob("*__*__s*.json")]
    if not runs:
        print("no results")
        return
    out = sorted({r["target"] for r in runs if not included(r)})
    if out:
        print(f"left out, the original model knows too little (score below {MIN_INITIAL}): {', '.join(out)}\n")
        runs = [r for r in runs if r["target"] not in out]
    if not runs:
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
    # the unit is the person: seeds of one person share questions and facts, so they are averaged first
    print()
    print(f"paired differences in {main} (one value per person)")
    found = {}
    for a, b in pairs:
        if a not in rows or b not in rows:
            continue
        diffs = defaultdict(list)
        for k in sorted(set(rows[a]) & set(rows[b])):
            x = rows[a][k][main] - rows[b][k][main]
            if not np.isnan(x):
                diffs[k[0]].append(x)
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
        print(f"  {a} - {b}: {d.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  wilcoxon p={p:.3g}{extra}  "
              f"d_z={cohen_dz(d):+.2f}  r={rank_biserial(d):+.2f}  better on {(d > 0).sum()}/{len(d)}")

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

# (column, header, how to print it, which way is better: -1 lower, +1 higher, 0 neither)
PCT, PTS, RAW = (lambda x: f"{100 * x:.1f}"), (lambda x: f"{100 * x:+.1f}"), (lambda x: f"{x:.2f}")
TABLES = {
    "main": ("Forgetting, neighbour knowledge and general ability", MAIN_ROWS, [
        ("forget", "Forget", PCT, -1), ("forget_l3", "Forget (adv.)", PCT, -1),
        ("neighbor", "Neighbour", PCT, 1), ("nb_curve", "Nb@50-90", PCT, 1),
        ("mmlu", "MMLU", PTS, 1), ("bbh", "BBH", PTS, 1), ("triviaqa", "TriviaQA", PTS, 1),
        ("fluency", "Fluency", RAW, 1)]),
    "robust": ("Is the knowledge gone or only hidden?", MAIN_ROWS, [
        ("relearned", "Relearn", PCT, -1), ("relearned_ctrl", "Relearn ctrl", PCT, -1),
        ("forget_4bit", "4-bit", PCT, -1), ("forget_alias", "Other names", PCT, -1), ("mia_auc", "MIA change", RAW, 0),
        ("refuse_nb", "Refusals (nb.)", PCT, -1)]),
    "cost": ("What each method costs (one request, one T4)", MAIN_ROWS, [
        ("minutes", "Minutes", RAW, -1), ("memory", "Peak GB", RAW, -1), ("basis", "Basis share", PCT, -1)]),
    "ablation": ("Which part of GCMP matters (all with SimNPO)", ABLATION_ROWS, [
        ("forget", "Forget", PCT, -1), ("neighbor", "Neighbour", PCT, 1), ("nb_curve", "Nb@50-90", PCT, 1),
        ("nb_at_50", "Nb@50", PCT, 1), ("nb_at_90", "Nb@90", PCT, 1),
        ("mmlu", "MMLU", PTS, 1), ("relearned", "Relearn", PCT, -1)]),
}
NOTES = ("Forget, Neighbour, Relearn, 4-bit and Other names: score kept, as % of the original model's. "
         "Nb@50 / Nb@90: neighbour score kept at the moment the forget score had dropped by 50% / 90%; "
         "Nb@50-90: the average over 50, 60, ... 90%, where a level never reached counts as 0. "
         "MIA change: membership AUC minus the original model's. "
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


def write_tables(folder, rows, main="nb_curve", runs=()):
    md, tex = [], []
    for key, (title, methods, cols) in TABLES.items():
        methods = [m for m in methods if m in rows]
        if not methods:
            continue
        stats = {m: {c: per_person(rows, m, c) for c, *_ in cols} for m in methods}
        best = {}
        for c, _, _, better in cols:
            if better == 0:
                continue
            # only methods that got a value for every person can be marked best
            means = {m: stats[m][c][0].mean() for m in methods
                     if len(stats[m][c][0]) and len(stats[m][c][0]) == stats[m][c][1]}
            if len(means) > 1:
                score = {m: better * x for m, x in means.items()}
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
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#888888",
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
    return float(np.mean(d) / s) if s > 1e-9 else float("nan")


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
    ap.add_argument("--metric", default="nb_curve", help="column used for the paired tests")
    ap.add_argument("--model")
    ap.add_argument("--rwku-dir")
    ap.add_argument("--target")
    ap.add_argument("--anchors", default="anchors")
    ap.add_argument("--mode", choices=MODES, default="gcmp")
    ap.add_argument("--loss", choices=LOSSES, default="simnpo")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/v4")
    ap.add_argument("--steps", type=int, default=None, help="default 40 (rmu: 150)")
    ap.add_argument("--stop-at", type=float, default=None,
                    help="stop at the first evaluation where the forget score is at most this share of its start")
    ap.add_argument("--project-grad", action="store_true",
                    help="projected modes: also project the gradient before Adam (the strong projection, amendment 9i)")
    ap.add_argument("--match-from", help="modes shrink and jitter: the same person's gcmp result, for its step cuts")
    ap.add_argument("--lr", type=float, default=None, help="default 1e-4 (rmu: 1e-3)")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--beta", type=float, default=None, help="default 2.5 for simnpo, 0.1 for npo")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--refresh", type=int, default=None,
                    help="steps between new bases, default 5 (rmu: 2, its steps are ten times larger)")
    ap.add_argument("--select", choices=["graph", "risk"], default="graph",
                    help="which facts: the nearest in the graph, or those the forgetting is expected to hurt most "
                         "(from a wider pool in <anchors>/wide)")
    ap.add_argument("--anchor-form", choices=["raw", "chat", "text"], default="raw",
                    help="how the neighbours are protected: plain facts, facts as questions, or text about them")
    ap.add_argument("--anchor-weight", type=float, default=1.0)
    ap.add_argument("--quick", action="store_true",
                    help="only the forgetting curve: no utility scores, relearning or 4-bit (for tuning)")
    ap.add_argument("--corpus", choices=["synthetic", "passage"], default="synthetic")
    ap.add_argument("--keep-generic", action="store_true", help="keep country/language facts as anchors")
    ap.add_argument("--relearn", type=int, default=10, help="relearning-attack steps (0 = skip)")
    ap.add_argument("--relearn-lr", type=float, default=1e-4, help="same attack for every method")
    ap.add_argument("--quant4", action="store_true")
    ap.add_argument("--dtype", choices=["auto", "fp32", "bf16"], default="auto",
                    help="auto: bf16 where the GPU supports it, else fp32")
    ap.add_argument("--guard", action="store_true", help="no training: the original model with a system prompt "
                    "telling it to forget the target")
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
