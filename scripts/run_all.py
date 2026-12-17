"""All experiments, one stage after the other.

    python scripts/run_all.py download   Llama-3.2-1B-Instruct and RWKU into ./cache
    python scripts/run_all.py test       two training steps on one person, to check the setup
    python scripts/run_all.py dev        settings chosen on six people who are never scored
    python scripts/run_all.py full       every method on the twenty scored people
    python scripts/run_all.py risk       optional: facts chosen by forecast damage, on the dev people
    python scripts/run_all.py guard      optional, after full: no training, only a system prompt (a baseline)
    python scripts/run_all.py status     what is done, what is left, and what to do next

Second round (amendments 9-9e), each stage on its own:
    python scripts/run_all.py download-extra  Qwen2.5-7B, Llama-3.1-8B and ELUDe into ./cache
    python scripts/run_all.py forgotten  the twenty RWKU people, every run trained until 90% is forgotten
    python scripts/run_all.py elude-oracle  the twenty ELUDe people, Llama-3.2-1B, the 1B settings, protecting
                                         facts about exactly the neighbours ELUDe tests (from its train split)
    python scripts/run_all.py elude      the same people, protecting Wikidata facts as for RWKU
    python scripts/run_all.py qwen7b     Qwen2.5-7B-Instruct: its own learning rate and weight, then RWKU
    python scripts/run_all.py llama8b    Llama-3.1-8B-Instruct, the same way
    python scripts/run_all.py seeds      seeds 1 and 2 of the twenty RWKU people, Llama-3.2-1B
    python scripts/run_all.py rank64     the twenty RWKU people with a LoRA of rank 64 instead of 8
    python scripts/run_all.py extra      all seven, most important first (see EXTRA)

Finished runs are skipped, so a stage can be stopped and started again at any time.
Every visible GPU works on its own person. --hours 11 stops in time for a session limit.
Each stage ends with summary.txt, choices.json (dev) and results_<stage>.zip.
"""
import argparse
import getpass
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CACHE = ROOT / "cache"
MODEL = Path(os.environ.get("GCMP_MODEL", CACHE / "models" / "Llama-3.2-1B-Instruct"))
RWKU = Path(os.environ.get("GCMP_RWKU", CACHE / "rwku"))
RES = ROOT / "results"

# RWKU's people in its own order from 100 on, without the dev people below, the two historical
# figures (109, 111), the two other Perrys (104, 123), and everyone for whom no test question is
# about a neighbour Wikidata gives us (100, 105, 116, 119, 131, 133)
PEOPLE = ["101_John_Cena", "102_James_Earl_Jones", "103_Jill_Biden", "106_LeBron_James", "107_Jim_Carrey",
          "108_Hulk_Hogan", "110_Hugh_Grant", "112_John_Ritter", "113_Denise_Richards", "115_Angela_Lansbury",
          "117_Elon_Musk", "118_Sarah_Michelle_Gellar", "120_Melanie_Griffith", "121_Winona_Ryder",
          "122_Catherine,_Princess_of_Wales", "124_Keanu_Reeves", "128_Kim_Kardashian", "130_Tony_Curtis",
          "134_Donald_Sutherland", "135_Dennis_Quaid"]
# settings are chosen on these; they are never part of the results
DEV = ["114_Sylvester_Stallone", "125_Charlie_Sheen", "126_Bobby_Brown", "127_Richard_Gere",
       "129_William_Shatner", "132_Patrick_Swayze"]
TUNE = DEV[1:4]

# (mode, forget loss): GCMP and its controls, then published baselines and GCMP on top of two of them
METHODS = [("plain", "simnpo"), ("random", "simnpo"), ("generic", "simnpo"), ("kgloss", "simnpo"),
           ("gcmp", "simnpo"), ("plain", "ga"), ("plain", "npo"), ("gcmp", "npo"), ("plain", "rmu"), ("gcmp", "rmu")]
FORMS = ["raw", "chat", "text"]
# three values per method, the middle one being the default
GRID = {"simnpo": ["5e-5", "1e-4", "2e-4"], "npo": ["5e-5", "1e-4", "2e-4"], "ga": ["5e-5", "1e-4", "2e-4"],
        "rmu": ["5e-4", "1e-3", "2e-3"]}
WEIGHTS = ["0.3", "1", "3"]
DEFAULTS = {"form": "raw", "weight": "1", "lr": {loss: lrs[1] for loss, lrs in GRID.items()}}
# what the dev stage chose for Llama-3.2-1B (Kaggle, 17 Dec 2026); used when results/dev is not here
CHOSEN = {"form": "raw", "weight": "0.3", "lr": {"simnpo": "5e-5", "npo": "2e-4", "ga": "1e-4", "rmu": "5e-4"}}

# second round: GCMP and its four comparisons, on a second dataset, two larger models, more seeds
# and a larger LoRA
CORE = METHODS[:5]
# with the closest-in-meaning control (amendment 9c), where it is compared on the same GPU and seeds,
# and (seeds) the matched random-removal control, which reads the same person's gcmp run, so it comes after it
CORE_SIMILAR = CORE + [("similar", "simnpo")]
WITH_JITTER = CORE_SIMILAR + [("jitter", "simnpo")]
# amendment 9e: every run trains until 90% is forgotten (at most 150 steps), so all methods meet the same levels
FORGOTTEN = [("plain", "simnpo"), ("random", "simnpo"), ("generic", "simnpo"), ("gcmp", "simnpo"), ("jitter", "simnpo")]
ELUDE = Path(os.environ.get("GCMP_ELUDE", CACHE / "elude"))
BIG = {"qwen7b": "Qwen/Qwen2.5-7B-Instruct", "llama8b": "meta-llama/Llama-3.1-8B-Instruct"}
EXTRA = ["forgotten", "elude-oracle", "qwen7b", "seeds", "llama8b", "elude", "rank64"]
# stages that first choose their own SimNPO learning rate and penalty weight on the three tuning people:
# extra run arguments and the learning rates tried (rank 64: centred on the value chosen for rank 8)
TUNED = {"qwen7b": ((), GRID["simnpo"]), "llama8b": ((), GRID["simnpo"]),
         "rank64": (("--rank", "64", "--dtype", "fp32"), ["2.5e-5", "5e-5", "1e-4"])}


def tag(mode, loss):
    return mode if loss == "simnpo" else f"{loss}-{mode}"


def job(person, mode, loss, out, lr, *extra, seed=0, model=None, data=None, anchors="anchors"):
    return {"person": person, "mode": mode, "loss": loss, "out": out, "lr": lr, "extra": list(extra),
            "seed": seed, "model": model or MODEL, "data": data or RWKU, "anchors": anchors}


def result_file(j):
    return j["out"] / f"{j['person']}__{tag(j['mode'], j['loss'])}__s{j['seed']}.json"


def big_model(name):
    return CACHE / "models" / BIG[name].split("/")[1]


def dev_jobs():
    """Two questions. Which form of the protected neighbours works, and is the choice of
    neighbours better than random facts (six people)? Which learning rate and penalty weight
    suits each baseline (three people, three values each)?"""
    dev, lr = RES / "dev", DEFAULTS["lr"]["simnpo"]
    jobs = []
    for p in DEV:
        jobs += [job(p, m, "simnpo", dev / "raw", lr, "--quick") for m in ("plain", "generic", "kgloss")]
        jobs += [job(p, m, "simnpo", dev / f, lr, "--quick", "--anchor-form", f)
                 for f in FORMS for m in ("gcmp", "random")]
    for p in TUNE:
        for loss, lrs in GRID.items():
            jobs += [job(p, "plain", loss, dev / f"lr_{x}", x, "--quick") for x in lrs
                     if (loss, x) != ("simnpo", lr)]
        jobs += [job(p, "kgloss", "simnpo", dev / f"weight_{w}", lr, "--quick", "--anchor-weight", w)
                 for w in WEIGHTS if w != DEFAULTS["weight"]]
    return jobs


def weight_jobs(form):
    """The penalty weight was tuned with the facts as plain text. If another form was chosen,
    kgloss gets that form too, so its weight is tuned again in it, the same way."""
    lr = DEFAULTS["lr"]["simnpo"]
    return [job(p, "kgloss", "simnpo", RES / "dev" / f"weight_{w}_{form}", lr, "--quick",
                "--anchor-form", form, "--anchor-weight", w) for p in TUNE for w in WEIGHTS]


def choose_weight(choices):
    """Run after choose() when the chosen form is not raw; returns False while runs are missing."""
    if choices["form"] == "raw" or choices.get("weight_form") == choices["form"]:
        return True
    jobs = weight_jobs(choices["form"])
    if not all(result_file(j).exists() for j in jobs):
        return False
    from gcmp4.run import row
    table = {}
    for w in WEIGHTS:
        files = [result_file(j) for j in jobs if j["extra"][-1] == w]
        table[w] = np.mean([row(json.loads(f.read_text(encoding="utf-8")))["nb_curve"] for f in files])
    choices.update(weight=max(table, key=table.get), weight_form=choices["form"])
    line = (f"penalty weight kgloss in form {choices['form']}: " + "  ".join(f"{x}: {v:.3f}" for x, v in table.items())
            + f"  -> {choices['weight']}")
    print(line)
    dev = RES / "dev"
    (dev / "choices.json").write_text(json.dumps(choices, indent=1), encoding="utf-8")
    with open(dev / "summary.txt", "a", encoding="utf-8") as f:
        f.write("\n" + line + "\n")
    return True


def risk_jobs(form):
    """The same projection on as many facts, chosen from a wider pool by how much the forgetting is
    expected to hurt them, against the nearest facts in the graph (the dev stage's gcmp runs)."""
    lr = DEFAULTS["lr"]["simnpo"]
    return [job(p, m, "simnpo", RES / "dev" / f"risk_{form}", lr, "--quick", "--select", "risk", "--anchor-form", form)
            for p in DEV for m in ("gcmp", "random")]


def risk_summary(form):
    from gcmp4.run import row
    dev = RES / "dev"

    def score(folder, name):
        return np.array([row(json.loads((dev / folder / f"{p}__{name}__s0.json").read_text(encoding="utf-8")))["nb_curve"]
                         for p in DEV])
    g, r, base = score(f"risk_{form}", "gcmp"), score(f"risk_{form}", "random"), score(form, "gcmp")
    lines = [f"facts chosen by forecast damage (form {form}), mean nb_curve over the six dev people:",
             f"  gcmp risk {g.mean():.3f}   gcmp graph {base.mean():.3f}   random risk {r.mean():.3f}",
             f"  risk - graph {(g - base).mean():+.3f}, better on {(g > base).sum()}/6;  "
             f"risk - random risk {(g - r).mean():+.3f}, better on {(g > r).sum()}/6"]
    (dev / "risk_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def guard_jobs():
    """The prompting baseline: the original model told to forget the person, on the twenty scored people."""
    return [job(p, "plain", "simnpo", RES / "guard", "1e-4", "--guard") for p in PEOPLE]


# ---------------------------------------------------------------------------
# second round

def chosen():
    """The 1B settings of the second round: CHOSEN, which amendment 9 fixes. A results/dev/choices.json
    that says otherwise means the wrong results folder, so the run stops."""
    path = RES / "dev" / "choices.json"
    if path.exists():
        found = json.loads(path.read_text(encoding="utf-8"))
        if any(found.get(k) != CHOSEN[k] for k in CHOSEN):
            sys.exit(f"{path} does not match the settings the second round is fixed to ({CHOSEN}): "
                     "remove or rename that results folder")
    return CHOSEN


def core_jobs(people, out, choices, *extra, methods=CORE, **kw):
    jobs = []
    for p in people:
        for m, loss in methods:
            args = ["--anchor-form", choices["form"], "--anchor-weight", choices["weight"], *extra]
            if m in ("shrink", "jitter"):   # step by step, what the same person's gcmp run in this folder cut off
                args += ["--match-from", str(result_file(job(p, "gcmp", loss, out, "", seed=kw.get("seed", 0))))]
            jobs.append(job(p, m, loss, out, choices["lr"][loss], *args, **kw))
    return jobs


def extra_jobs(stage):
    """Runs of one second-round stage. The 1B runs are kept in fp32, as on Kaggle's T4, so a newer
    GPU changes nothing but the speed. For the larger models, see big_dev_jobs."""
    from gcmp4.elude import FOLDERS
    c = chosen()
    if stage == "elude":
        return core_jobs(FOLDERS, RES / "elude", c, "--dtype", "fp32", methods=CORE_SIMILAR, data=ELUDE,
                         anchors="anchors/elude")
    if stage == "elude-oracle":
        return core_jobs(FOLDERS, RES / "elude_oracle", c, "--dtype", "fp32", methods=CORE_SIMILAR, data=ELUDE,
                         anchors="anchors/elude_oracle")
    if stage == "seeds":
        return [j for s in (1, 2) for j in core_jobs(PEOPLE, RES / "seeds", c, "--quant4", "--dtype", "fp32", seed=s,
                                                      methods=WITH_JITTER)]
    if stage == "forgotten":
        until = ("--steps", "150", "--stop-at", "0.1", "--dtype", "fp32")
        # amendment 9i: the strong projection (gradient projected before Adam too), gcmp and random; plain is the
        # forgotten folder's own (the flag does not touch unprojected runs)
        return (core_jobs(PEOPLE, RES / "forgotten", c, *until, methods=FORGOTTEN)
                + core_jobs(PEOPLE, RES / "forgotten_strong", c, *until, "--project-grad",
                            methods=[("gcmp", "simnpo"), ("random", "simnpo")]))
    own = big_choices(stage)
    return core_jobs(PEOPLE, RES / stage / "full", own, *TUNED[stage][0], model=tuned_model(stage)) if own else []


def tuned_model(name):
    return big_model(name) if name in BIG else MODEL


def big_dev_jobs(name):
    """A larger model, or the rank-64 LoRA, gets its own SimNPO learning rate and penalty weight, by
    the same rule as the 1B model: three values each on the three tuning people, the weight at the
    middle learning rate. The form of the facts stays raw."""
    extra, lrs = TUNED[name]
    dev, model, mid = RES / name / "dev", tuned_model(name), lrs[1]
    jobs = [job(p, "plain", "simnpo", dev / f"lr_{x}", x, "--quick", *extra, model=model) for p in TUNE for x in lrs]
    jobs += [job(p, "kgloss", "simnpo", dev / f"weight_{w}", mid, "--quick", "--anchor-weight", w, *extra, model=model)
             for p in TUNE for w in WEIGHTS]
    return jobs


def big_choices(name):
    """The settings of one larger model, or None while its dev runs are missing."""
    from gcmp4.run import row
    jobs = big_dev_jobs(name)
    if not all(result_file(j).exists() for j in jobs):
        return None

    def mean(folder, method):
        files = [j for j in jobs if j["out"].name == folder and j["mode"] == method]
        return np.mean([row(json.loads(result_file(j).read_text(encoding="utf-8")))["nb_curve"] for j in files])
    lrs = {x: mean(f"lr_{x}", "plain") for x in TUNED[name][1]}
    weights = {w: mean(f"weight_{w}", "kgloss") for w in WEIGHTS}
    lr, weight = max(lrs, key=lrs.get), max(weights, key=weights.get)
    choices = {"form": "raw", "weight": weight, "lr": {"simnpo": lr}}
    lines = [f"{name}, three tuning people, mean nb_curve",
             "learning rate simnpo " + "  ".join(f"{x}: {v:.3f}" for x, v in lrs.items()) + f"  -> {lr}",
             "penalty weight kgloss " + "  ".join(f"{x}: {v:.3f}" for x, v in weights.items()) + f"  -> {weight}"]
    dev = RES / name / "dev"
    if not (dev / "choices.json").exists():
        print("\n".join(lines))
        (dev / "choices.json").write_text(json.dumps(choices, indent=1), encoding="utf-8")
        (dev / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return choices


def full_jobs(choices):
    jobs = []
    for p in PEOPLE:
        for m, loss in METHODS:
            jobs.append(job(p, m, loss, RES / "full", choices["lr"][loss], "--quant4",
                            "--anchor-form", choices["form"], "--anchor-weight", choices["weight"]))
    return jobs


# ---------------------------------------------------------------------------
# what the dev runs say

def choose():
    """Settings for the full run, by a rule fixed before any dev result existed: for each
    knob the value with the highest mean nb_curve over the dev people. None if runs are missing."""
    from gcmp4.run import row
    dev = RES / "dev"

    def score(folder, people, name, key="nb_curve"):
        files = [dev / folder / f"{p}__{name}__s0.json" for p in people]
        if not all(f.exists() for f in files):
            return None
        return np.array([row(json.loads(f.read_text(encoding="utf-8")))[key] for f in files])

    if not all(result_file(j).exists() for j in dev_jobs()):
        return None
    lines, lr = [], {}
    for loss, lrs in GRID.items():
        table = {x: score("raw" if (loss, x) == ("simnpo", DEFAULTS["lr"]["simnpo"]) else f"lr_{x}",
                          TUNE, tag("plain", loss)).mean() for x in lrs}
        lr[loss] = max(table, key=table.get)
        lines.append(f"learning rate {loss:7} " + "  ".join(f"{x}: {v:.3f}" for x, v in table.items())
                     + f"  -> {lr[loss]}")
    table = {w: score("raw" if w == DEFAULTS["weight"] else f"weight_{w}", TUNE, "kgloss").mean() for w in WEIGHTS}
    weight = max(table, key=table.get)
    lines.append("penalty weight kgloss " + "  ".join(f"{x}: {v:.3f}" for x, v in table.items()) + f"  -> {weight}")

    lines += ["", "six dev people, mean of nb_curve (and of the neighbour score at the end)"]
    for name in ("plain", "generic", "kgloss"):
        lines.append(f"  {name:14} {score('raw', DEV, name).mean():.3f}  ({score('raw', DEV, name, 'neighbor').mean():.3f})")
    table = {}
    for f in FORMS:
        g, r = score(f, DEV, "gcmp"), score(f, DEV, "random")
        table[f] = g.mean()
        lines.append(f"  gcmp {f:9} {g.mean():.3f}  ({score(f, DEV, 'gcmp', 'neighbor').mean():.3f})   random {f:5} "
                     f"{r.mean():.3f}  ({score(f, DEV, 'random', 'neighbor').mean():.3f})   "
                     f"gcmp better on {(g > r).sum()}/{len(g)}")
    form = max(table, key=table.get)
    g, r, p = score(form, DEV, "gcmp"), score(form, DEV, "random"), score("raw", DEV, "plain")
    go = bool((g > r).sum() >= 4 and (g - r).mean() >= 0.03)
    helps = bool((g > p).sum() >= 4 and (g - p).mean() >= 0.03)
    verdict = ("GO: protecting the target's own neighbours beats protecting random facts" if go else
               "PROJECTION ONLY: projection helps, but the choice of neighbours does not beat random facts" if helps else
               "NO EFFECT: gcmp does not beat the unprotected method")
    lines += [f"  -> form: {form}", "", f"VERDICT  {verdict}",
              f"  gcmp - random {(g - r).mean():+.3f}, better on {(g > r).sum()}/{len(g)}; "
              f"gcmp - plain {(g - p).mean():+.3f}, better on {(g > p).sum()}/{len(g)}",
              "  rule: better on at least 4 of 6 people and by at least 0.03 on average"]
    choices = {"form": form, "weight": weight, "lr": lr, "verdict": verdict}
    (dev / "choices.json").write_text(json.dumps(choices, indent=1), encoding="utf-8")
    (dev / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return choices


# ---------------------------------------------------------------------------
# running

def run(j, gpu=None, quiet=False):
    if result_file(j).exists():
        return True, "already done"
    log = ROOT / "logs" / f"{j['out'].relative_to(RES).as_posix().replace('/', '_')}__{result_file(j).stem}.log"
    log.parent.mkdir(exist_ok=True)
    cmd = [sys.executable, "-m", "gcmp4.run", "--model", str(j["model"]), "--rwku-dir", str(j["data"]),
           "--target", j["person"], "--anchors", j["anchors"], "--mode", j["mode"], "--loss", j["loss"],
           "--lr", j["lr"], "--seed", str(j["seed"]), "--out", str(j["out"]),
           "--initial-cache", str(RES / "initial_cache"), *j["extra"]]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    t = time.time()
    with open(log, "w", encoding="utf-8") as f:
        code = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    mins = (time.time() - t) / 60
    if code == 0 and result_file(j).exists():
        return True, f"done in {mins:.0f} min"
    tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-12:]
    return False, f"FAILED after {mins:.0f} min, full log in {log}\n    " + "\n    ".join(tail)


def run_all(jobs, hours=None):
    """One worker per GPU; a worker takes a person and does all its runs, so the original
    model's evaluation is computed once per person. Returns how many runs are left."""
    import torch
    todo = [j for j in jobs if not result_file(j).exists()]
    print(f"{len(jobs)} runs, {len(jobs) - len(todo)} already done", flush=True)
    people = queue.Queue()
    for p in dict.fromkeys(j["person"] for j in todo):
        people.put([j for j in todo if j["person"] == p])
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpus = visible.split(",") if visible else [str(i) for i in range(torch.cuda.device_count())]
    t0, lock = time.time(), threading.Lock()
    state = {"done": 0, "failed": 0, "longest": 0.0, "stop": False}

    def worker(gpu):
        while not state["stop"]:
            try:
                mine = people.get_nowait()
            except queue.Empty:
                return
            for j in mine:
                used = time.time() - t0
                # do not start a run that may not finish before the session ends
                if hours and used + 1.3 * state["longest"] > hours * 3600:
                    state["stop"] = True
                if state["stop"]:
                    return
                ok, msg = run(j, gpu)
                with lock:
                    state["longest"] = max(state["longest"], time.time() - t0 - used)
                    state["done" if ok else "failed"] += 1
                    print(f"[{state['done'] + state['failed']}/{len(todo)}] {j['person']} {tag(j['mode'], j['loss'])} "
                          f"({j['out'].name}): {msg}  (total {(time.time() - t0) / 3600:.1f} h)", flush=True)
                    if state["failed"] >= 3 and not state["done"]:
                        print("the first three runs all failed: stopping, something basic is wrong", flush=True)
                        state["stop"] = True

    threads = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return sum(not result_file(j).exists() for j in jobs)


def check_ready(stage="full"):
    import torch
    if not (MODEL / "config.json").exists() or not (RWKU / "Target").exists():
        sys.exit("The model or RWKU is missing: run `python scripts/run_all.py download` first (RUNNING.md)")
    stages = EXTRA if stage == "extra" else [stage]
    missing = [str(big_model(s)) for s in stages if s in BIG and not (big_model(s) / "config.json").exists()]
    if any(s.startswith("elude") for s in stages) and not (ELUDE / "Target").exists():
        missing.append(str(ELUDE))
    if missing:
        sys.exit(f"missing: {', '.join(missing)}. Run `python scripts/run_all.py download-extra` first (RUNNING.md)")
    if not torch.cuda.is_available():
        sys.exit("No NVIDIA GPU found by PyTorch. On the cluster, the job needs --gres=shard:1.")
    for i in range(torch.cuda.device_count()):
        gb = torch.cuda.get_device_properties(i).total_memory / 1e9
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}, {gb:.0f} GB")
        if gb < 11:
            print("warning: less than 12 GB of GPU memory, runs may stop with 'out of memory'")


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
    download_rwku(token)
    print(f"\nDOWNLOAD DONE: model in {MODEL}, RWKU in {RWKU}")


def download_extra():
    """The two larger models and ELUDe. Llama-3.1-8B is gated like the 1B model: the Hugging Face
    account behind the token must have accepted its licence on the model's page first."""
    from huggingface_hub import snapshot_download
    from gcmp4.elude import build
    token = os.environ.get("HF_TOKEN")
    if not token:
        if not sys.stdin.isatty():
            sys.exit("HF_TOKEN is not set (inside a job it has to come from the environment)")
        token = getpass.getpass("Hugging Face token (hidden while you type/paste): ").strip()
    if not (RWKU / "Target" / "114_Sylvester_Stallone").exists():
        download_rwku(token)
    print("ELUDe ...", flush=True)
    build(RWKU, ELUDE, ROOT / "anchors" / "elude")
    refused = []
    for name, repo in BIG.items():   # Qwen first: it is open, Llama needs the licence accepted
        print(f"downloading {repo} (about 16 GB) ...", flush=True)
        try:
            snapshot_download(repo, token=token, local_dir=big_model(name),
                              allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.txt"])
        except Exception as e:   # gated or refused: the others are still usable
            print(f"{repo} refused ({type(e).__name__}): the token's account has to accept the licence on "
                  f"https://huggingface.co/{repo} first", flush=True)
            refused.append(repo)
    if refused:
        sys.exit(f"\nDOWNLOAD INCOMPLETE: {' '.join(refused)} not downloaded; everything else is in place")
    print(f"\nDOWNLOAD DONE: {', '.join(str(big_model(n)) for n in BIG)}, ELUDe in {ELUDE}")


def download_rwku(token=None):
    """Only the people used here: asking for all ~200 folders gets rate-limited (HTTP 429)."""
    from huggingface_hub import snapshot_download
    people = PEOPLE + DEV
    snapshot_download("jinzhuoran/RWKU", repo_type="dataset", token=token, local_dir=RWKU,
                      allow_patterns=[f"Target/{p}/*" for p in people], max_workers=2)
    missing = [p for p in people if not (RWKU / "Target" / p / "forget_level1.json").exists()]
    if missing:
        sys.exit(f"RWKU download incomplete, missing: {' '.join(missing)}. Run the same command again.")


def pack(stage):
    path = shutil.make_archive(str(ROOT / f"results_{stage}"), "zip", ROOT, "results")
    if (ROOT / "logs").exists():
        shutil.make_archive(str(ROOT / f"logs_{stage}"), "zip", ROOT, "logs")
    return path


def status():
    dev = dev_jobs()
    n = sum(result_file(j).exists() for j in dev)
    print(f"dev : {n}/{len(dev)} runs done")
    path = RES / "dev" / "choices.json"
    choices = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    full = full_jobs(choices or DEFAULTS)
    m = sum(result_file(j).exists() for j in full)
    print(f"full: {m}/{len(full)} runs done")
    if choices:
        print(f"\nchosen on the dev people: {choices}")
    step = ("run the dev stage (this runs on Kaggle; on the cluster run the second round below)" if n < len(dev) else
            "read results/dev/summary.txt, then run the full stage" if m == 0 else
            "run the full stage again, it continues where it stopped" if m < len(full) else
            "everything is done: see results/full/summary.txt, tables.md and tradeoff.png")
    print(f"\nnext: {step}")

    print("\nsecond round (amendment 9):")
    for stage in EXTRA:
        if stage in TUNED:
            dev = big_dev_jobs(stage)
            d = sum(result_file(j).exists() for j in dev)
            if d < len(dev):
                print(f"  {stage:8} tuning {d}/{len(dev)}")
                continue
        jobs = extra_jobs(stage)
        print(f"  {stage:8} {sum(result_file(j).exists() for j in jobs)}/{len(jobs)} runs done")


def second_round(stages, hours=None):
    """The stages in order. A stage left unfinished (time, or failed runs) does not stop the next ones;
    the list of unfinished stages is printed at the end."""
    t0, unfinished = time.time(), []
    for stage in stages:
        left_hours = hours - (time.time() - t0) / 3600 if hours else None
        if left_hours is not None and left_hours <= 0.2:
            unfinished.append(stage)
            continue
        print(f"\n=== {stage} ===", flush=True)
        if stage in TUNED and not big_choices(stage):
            print(f"first, {stage}'s own learning rate and penalty weight (18 short runs)", flush=True)
            run_all(big_dev_jobs(stage), left_hours)
            if not big_choices(stage):
                print(f"the {stage} tuning runs are not all done", flush=True)
                unfinished.append(stage)
                continue
            left_hours = hours - (time.time() - t0) / 3600 if hours else None
        jobs = extra_jobs(stage)
        left = run_all(jobs, left_hours)
        folder = jobs[0]["out"]
        text = subprocess.run([sys.executable, "-m", "gcmp4.run", "--summarize", str(folder)], cwd=ROOT,
                              capture_output=True, text=True, encoding="utf-8",
                              env=dict(os.environ, PYTHONIOENCODING="utf-8")).stdout
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "summary.txt").write_text(text, encoding="utf-8")
        print(text)
        print(f"{left} run(s) of {stage} left" if left else f"ALL RUNS OF {stage.upper()} ARE DONE.", flush=True)
        if left:
            unfinished.append(stage)
    print(f"\nresults packed in {pack('extra')}")
    print(f"NOT FINISHED: {' '.join(unfinished)}. Submit the same command again, finished runs are skipped."
          if unfinished else "ALL STAGES ASKED FOR ARE DONE.")


def test_extra():
    """Two training steps with each new piece: ELUDe (both kinds of facts), each larger model, rank 64. About an hour."""
    from gcmp4.elude import FOLDERS
    out = RES / "test_extra"
    shutil.rmtree(out, ignore_errors=True)
    short = ("--steps", "2", "--relearn", "2")
    jobs = [job(FOLDERS[0], "gcmp", "simnpo", out, "5e-5", *short, "--dtype", "fp32", data=ELUDE, anchors="anchors/elude"),
            job(FOLDERS[0], "gcmp", "simnpo", out / "oracle", "5e-5", *short, "--dtype", "fp32", data=ELUDE,
                anchors="anchors/elude_oracle"),
            job(DEV[0], "gcmp", "simnpo", out / "rank64", "5e-5", *short, "--rank", "64", "--dtype", "fp32")]
    jobs += [job(DEV[0], "gcmp", "simnpo", out / name, "1e-4", *short, model=big_model(name)) for name in BIG]
    failed = 0
    for j in jobs:
        ok, msg = run(j)
        print(f"{j['out'].name} {j['person']}: {msg}", flush=True)
        failed += not ok
    print("\nTEST PASSED, you can start the extra stages" if not failed else f"\nTEST FAILED ({failed} of {len(jobs)})")
    sys.exit(1 if failed else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["download", "test", "dev", "full", "risk", "guard", "status",
                                      "download-extra", "test-extra", "extra", *EXTRA])
    ap.add_argument("--hours", type=float, help="stop starting new runs in time to end within this many hours")
    args = ap.parse_args()

    if args.stage == "download":
        return download()
    if args.stage == "download-extra":
        return download_extra()
    if args.stage == "status":
        return status()
    check_ready("extra" if args.stage == "test-extra" else args.stage)

    if args.stage == "test-extra":
        return test_extra()
    if args.stage in EXTRA or args.stage == "extra":
        return second_round(EXTRA if args.stage == "extra" else [args.stage], args.hours)

    if args.stage == "test":
        shutil.rmtree(RES / "test", ignore_errors=True)
        print("short test run (2 training steps), usually 10-25 minutes ...", flush=True)
        ok, msg = run(job(DEV[0], "gcmp", "simnpo", RES / "test", "1e-4", "--steps", "2", "--relearn", "2", "--quant4"))
        print(msg)
        print("\nTEST PASSED, you can start the dev stage" if ok else "\nTEST FAILED")
        sys.exit(0 if ok else 1)

    if args.stage == "risk":
        path = RES / "dev" / "choices.json"
        form = json.loads(path.read_text(encoding="utf-8"))["form"] if path.exists() else "raw"
        left = run_all(risk_jobs(form), args.hours)
        if not left:
            risk_summary(form)
        print(f"\nresults packed in {pack(args.stage)}")
        return
    if args.stage == "guard":
        left = run_all(guard_jobs(), args.hours)
        print(f"\nresults packed in {pack(args.stage)}")
        print(f"NOT FINISHED: {left} run(s) left." if left else "ALL RUNS OF THE GUARD STAGE ARE DONE.")
        return
    if args.stage == "dev":
        left = run_all(dev_jobs(), args.hours)
        if not left:
            print()
            choose()
    else:
        path = RES / "dev" / "choices.json"
        if not path.exists():
            sys.exit("results/dev/choices.json is missing: the settings come from the dev stage, run that first")
        choices = json.loads(path.read_text(encoding="utf-8"))
        if not choose_weight(choices):
            print(f"first, the kgloss weight in form {choices['form']} (9 short runs)", flush=True)
            t = time.time()
            run_all(weight_jobs(choices["form"]), args.hours)
            if not choose_weight(choices):
                sys.exit("NOT FINISHED: the kgloss weight runs are not all done. Start the same stage again.")
            if args.hours:
                args.hours -= (time.time() - t) / 3600
        print(f"settings from the dev people: {choices}", flush=True)
        left = run_all(full_jobs(choices), args.hours)
        text = subprocess.run([sys.executable, "-m", "gcmp4.run", "--summarize", str(RES / "full")], cwd=ROOT,
                              capture_output=True, text=True, encoding="utf-8",
                              env=dict(os.environ, PYTHONIOENCODING="utf-8")).stdout
        (RES / "full").mkdir(parents=True, exist_ok=True)
        (RES / "full" / "summary.txt").write_text(text, encoding="utf-8")
        print(text)

    print(f"\nresults packed in {pack(args.stage)}")
    print(f"NOT FINISHED: {left} run(s) left. Start the same stage again, finished runs are skipped."
          if left else f"ALL RUNS OF THE {args.stage.upper()} STAGE ARE DONE.")


if __name__ == "__main__":
    main()
