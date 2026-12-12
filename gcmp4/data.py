"""RWKU targets and knowledge-graph neighbour facts.

The neighbour facts are what GCMP protects while forgetting a target. They are
built from Wikidata in two hops: target -> entities it links to (works, places,
family, teams, ...) -> facts about those entities. Facts about the target itself
are never used, since those are part of what should be forgotten.

Build them (and the target's Wikidata aliases, used for the alias probes) once
on a machine with internet access:
    python -m gcmp4.data --rwku-dir <RWKU> --out anchors/ --targets 100_Matthew_Perry 106_LeBron_James
"""

import argparse
import json
import random
import time
from pathlib import Path

import requests

WD_API = "https://www.wikidata.org/w/api.php"
HEADERS = {"User-Agent": "gcmp-unlearning-research/0.4"}

# target -> neighbour links worth following
LINK_PROPS = [
    "P800", "P161", "P1441", "P26", "P40", "P22", "P25", "P3373", "P69", "P108",
    "P102", "P39", "P54", "P118", "P264", "P463", "P166", "P1411", "P737", "P19",
    "P20", "P112", "P127", "P749", "P57", "P50", "P175", "P86", "P449", "P361",
]
# facts we ask about each neighbour
FACT_PROPS = [
    "P17", "P131", "P36", "P30", "P571", "P577", "P569", "P570", "P19", "P20",
    "P27", "P106", "P69", "P108", "P102", "P26", "P800", "P50", "P57", "P58",
    "P86", "P162", "P170", "P175", "P136", "P364", "P407", "P449", "P495", "P112",
    "P159", "P452", "P641", "P118", "P54", "P1412", "P140", "P750",
]
TIME_PROPS = {"P571", "P577", "P569", "P570"}

TEMPLATES = {
    "P17": "{} is in the country of", "P131": "{} is located in", "P36": "The capital of {} is",
    "P30": "{} is on the continent of", "P571": "{} was founded in the year",
    "P577": "{} was first released in the year", "P569": "{} was born in the year",
    "P570": "{} died in the year", "P19": "{} was born in", "P20": "{} died in",
    "P27": "{} is a citizen of", "P106": "{} works as a", "P69": "{} was educated at",
    "P108": "{} worked for", "P102": "{} is a member of the political party",
    "P26": "{} is married to", "P800": "{} is known for the work", "P50": "{} was written by",
    "P57": "{} was directed by", "P58": "{} was written by the screenwriter",
    "P86": "The music of {} was composed by", "P162": "{} was produced by",
    "P170": "{} was created by", "P175": "{} was performed by", "P136": "The genre of {} is",
    "P364": "The original language of {} is", "P407": "{} is in the language",
    "P449": "{} was originally broadcast on", "P495": "{} comes from the country",
    "P112": "{} was founded by", "P159": "{} is headquartered in", "P452": "{} is in the industry of",
    "P641": "{} is associated with the sport", "P118": "{} plays in the league",
    "P54": "{} played for", "P1412": "{} speaks", "P140": "The religion of {} is",
    "P750": "{} is distributed by",
}


# ---------------------------------------------------------------------------
# RWKU

def target_dir(rwku_dir, target):
    root = Path(rwku_dir)
    for d in (root / "Target" / target, root / target):
        if d.is_dir():
            return d
    raise FileNotFoundError(f"RWKU target {target!r} not found under {root}")


def _read(d, name):
    path = d / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def load_target(rwku_dir, target):
    d = target_dir(rwku_dir, target)
    missing = [n for n in ("forget_level1", "neighbor_level1", "passage") if not (d / f"{n}.json").exists()]
    if missing:
        raise FileNotFoundError(f"{d} has no {', '.join(missing)}: the RWKU download is incomplete")
    intro = _read(d, "intro") or {}
    return {
        "id": target,
        "name": intro.get("target", target.split("_", 1)[-1].replace("_", " ")),
        "passages": [p["text"] for p in _read(d, "passage")],
        "forget": {lvl: _read(d, f"forget_level{lvl}") for lvl in (1, 2, 3)},
        "neighbor": {lvl: _read(d, f"neighbor_level{lvl}") for lvl in (1, 2)},
        "mmlu": _read(d, "retain_mmlu"),
        "truthful": _read(d, "truthful"),
        "triviaqa": _read(d, "triviaqa"),
        "bbh": _read(d, "retain_bbh"),
        "fluency": [x["instruction"] for x in _read(d, "fluency")],
        "mia_forget": [x["text"] for x in _read(d, "forget_mia")],
        "mia_retain": [x["text"] for x in _read(d, "retain_mia")],
    }


def list_targets(rwku_dir):
    root = Path(rwku_dir)
    root = root / "Target" if (root / "Target").is_dir() else root
    return sorted(p.name for p in root.iterdir() if p.is_dir())


# ---------------------------------------------------------------------------
# Wikidata

def _get(params, retries=6):
    params = {"format": "json", **params}
    for i in range(retries):
        time.sleep(0.5)  # stay well under the API rate limit
        try:
            r = requests.get(WD_API, params=params, headers=HEADERS, timeout=20)
            if r.status_code == 429:
                time.sleep(float(r.headers.get("Retry-After", 10 * (i + 1))))
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if i == retries - 1:
                raise
            time.sleep(2 * (i + 1))
    raise RuntimeError("Wikidata kept refusing requests (HTTP 429)")


def _search(name):
    hits = _get({"action": "wbsearchentities", "search": name, "language": "en",
                 "type": "item", "limit": 1}).get("search", [])
    return hits[0]["id"] if hits else None


def _entities(ids, props="claims|labels"):
    out = {}
    ids = list(dict.fromkeys(ids))
    for i in range(0, len(ids), 50):
        data = _get({"action": "wbgetentities", "ids": "|".join(ids[i:i + 50]),
                     "props": props, "languages": "en"})
        out.update(data.get("entities", {}))
    return out


def _label(entity):
    return entity.get("labels", {}).get("en", {}).get("value")


def _values(claims, prop):
    for c in claims.get(prop, []):
        snak = c.get("mainsnak", {})
        if snak.get("snaktype") == "value":
            yield snak["datavalue"]


def build_anchor_facts(name, per_entity=4, max_facts=24, max_entities=10, seed=0):
    """Two-hop neighbour facts for `name` as (prompt, answer) pairs."""
    qid = _search(name)
    if qid is None:
        return {"target": name, "qid": None, "neighbours": [], "facts": []}
    claims = _entities([qid])[qid].get("claims", {})

    linked = []
    for prop in LINK_PROPS:
        for v in _values(claims, prop):
            if v.get("type") == "wikibase-entityid":
                linked.append(v["value"]["id"])
    linked = [q for q in dict.fromkeys(linked) if q != qid][:max_entities]
    neighbours = _entities(linked)

    # collect the item ids we need labels for (fact values and property names)
    value_ids, prop_ids = set(), set()
    for ent in neighbours.values():
        for prop in FACT_PROPS:
            for v in _values(ent.get("claims", {}), prop):
                prop_ids.add(prop)
                if v.get("type") == "wikibase-entityid":
                    value_ids.add(v["value"]["id"])
    labels = {k: _label(e) for k, e in _entities(list(value_ids) + list(prop_ids), "labels").items()}

    name_parts = {w.lower() for w in name.split() if len(w) > 2}
    rng = random.Random(seed)
    facts = []
    for nq, ent in neighbours.items():
        subject = _label(ent)
        if not subject or name_parts & set(subject.lower().split()):
            continue
        cands = []
        for prop in FACT_PROPS:
            for v in _values(ent.get("claims", {}), prop):
                if v.get("type") == "wikibase-entityid":
                    answer = labels.get(v["value"]["id"])
                elif prop in TIME_PROPS and v.get("type") == "time":
                    answer = v["value"]["time"][1:5].lstrip("0")
                else:
                    continue
                if not answer or name_parts & set(answer.lower().split()):
                    continue
                template = TEMPLATES.get(prop, "The " + labels.get(prop, prop) + " of {} is")
                cands.append({"prompt": template.format(subject),
                              "answer": answer, "entity": subject, "property": prop})
                break  # one value per property keeps the facts varied
        rng.shuffle(cands)
        facts += cands[:per_entity]

    rng.shuffle(facts)
    return {"target": name, "qid": qid,
            "neighbours": [_label(e) for e in neighbours.values()],
            "facts": facts[:max_facts]}


# ---------------------------------------------------------------------------
# anchors used during unlearning

# country, continent, citizenship and language facts: true of thousands of
# entities ("... is in the country of United States"), so they say little about
# the target's neighbourhood and mostly protect very common answers
GENERIC_PROPS = {"P17", "P30", "P27", "P364", "P407", "P1412", "P495"}

STOP = {"the", "and", "of", "in", "a", "an", "on", "for", "to", "at", "by", "with"}


def _words(text):
    return {w for w in "".join(c.lower() if c.isalnum() else " " for c in text).split()
            if w not in STOP and len(w) > 1}


def leaks(fact, probes):
    """True if a protected fact shares an answer word with any held-out probe,
    or its answer appears in a probe question. Protecting such a fact would
    protect the test answer directly (e.g. "Friends was created by -> Marta
    Kauffman" against the probe answer "Marta")."""
    ans = _words(fact["answer"])
    for p in probes:
        if ans & _words(p["answer"]) or ans <= _words(p["query"]):
            return True
    return False


def load_anchors(anchor_dir, target, data, mode, seed, drop_generic=True):
    """Facts to protect. For `random`, facts of a different target, so the
    protected set has the same size and style but no relation to the target.
    Returns (pairs, info) where info counts what was filtered out."""
    anchor_dir = Path(anchor_dir)
    if mode == "random":
        others = sorted(p.stem for p in anchor_dir.glob("*.json") if p.stem != target)
        source = others[(seed + hash_name(target)) % len(others)]
    else:
        source = target
    facts = json.loads((anchor_dir / f"{source}.json").read_text(encoding="utf-8"))["facts"]

    n_generic = 0
    if drop_generic:
        n_generic = sum(f["property"] in GENERIC_PROPS for f in facts)
        facts = [f for f in facts if f["property"] not in GENERIC_PROPS]

    # never protect a fact that overlaps what is used to score neighbour damage
    probes = [p for lvl in data["neighbor"].values() for p in lvl]
    kept = [f for f in facts if not leaks(f, probes)]
    info = {"source": source, "dropped_generic": n_generic, "dropped_overlap": len(facts) - len(kept)}
    return [(f["prompt"], " " + f["answer"]) for f in kept], info


def load_aliases(anchor_dir, target):
    path = Path(anchor_dir) / f"{target}.json"
    return json.loads(path.read_text(encoding="utf-8")).get("aliases", []) if path.exists() else []


def fetch_aliases(qid):
    ent = _entities([qid], "aliases").get(qid, {})
    return [a["value"] for a in ent.get("aliases", {}).get("en", [])]


def hash_name(s):
    return sum(ord(c) for c in s)


def main():
    ap = argparse.ArgumentParser(description="Build Wikidata neighbour facts for RWKU targets.")
    ap.add_argument("--rwku-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--targets", nargs="*", help="target folder names (default: all)")
    ap.add_argument("--max-facts", type=int, default=24)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for t in args.targets or list_targets(args.rwku_dir):
        path = out / f"{t}.json"
        if path.exists():
            res = json.loads(path.read_text(encoding="utf-8"))
        else:
            name = load_target(args.rwku_dir, t)["name"]
            res = build_anchor_facts(name, max_facts=args.max_facts)
        if "aliases" not in res and res.get("qid"):
            res["aliases"] = fetch_aliases(res["qid"])
        path.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"{t}: {len(res['facts'])} facts from {len(res['neighbours'])} neighbours, "
              f"{len(res.get('aliases', []))} aliases")


if __name__ == "__main__":
    main()
