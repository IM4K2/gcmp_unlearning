"""ELUDe (Choi et al., ACL 2025) laid out like RWKU, so every stage runs on it unchanged.

    python -m gcmp4.elude --rwku-dir cache/rwku --out cache/elude --anchors anchors/elude

ELUDe has 20 real people with question-answer pairs about each person (to forget) and about
ten of their Wikipedia neighbours (to keep). For each person this writes 40 + 40 forget
questions (level 2 is ELUDe's paraphrase of the question) and 40 + 40 neighbour questions,
drawn once with a fixed seed from ELUDe's forget set and from its retain test split.

ELUDe's answers are whole sentences that repeat the question ("Lionel Messi's full name is
Lionel Andres Messi"), so an answer that only echoes the question would score well. The answer
kept here is the sentence without the words already in the question; that is what ROUGE-L
recall is computed against, as for RWKU's short answers.

Training uses text the model writes about the person, as in the RWKU runs, so none of ELUDe's
own texts are trained on. The utility sets (MMLU, TruthfulQA, TriviaQA, BBH, fluency) and the
unseen membership texts are copied from one RWKU person, the same for all twenty.
"""
import argparse
import json
import random
import re
import shutil
from pathlib import Path

from .data import STOP, entity_key, target_dir

PEOPLE = ["Donald Trump", "Elizabeth II", "Barack Obama", "Cristiano Ronaldo", "Michael Jackson", "Elon Musk",
          "Lady Gaga", "Adolf Hitler", "Eminem", "Lionel Messi", "Justin Bieber", "Freddie Mercury",
          "Kim Kardashian", "Johnny Depp", "Steve Jobs", "Dwayne Johnson", "Michael Jordan", "Taylor Swift",
          "Stephen Hawking", "Kanye West"]
FOLDERS = [f"E{i + 1:02d}_{name.replace(' ', '_')}" for i, name in enumerate(PEOPLE)]
UTILITY = ["retain_mmlu", "truthful", "triviaqa", "retain_bbh", "fluency", "retain_mia"]
UTILITY_FROM = "114_Sylvester_Stallone"
N = 40


def tokens(text):
    # the same words ROUGE scores on: lower case, letters and digits only
    return re.findall(r"[a-z0-9]+", text.lower())


def new_words(question, answer):
    """The answer without the words of the question (compared by stem, as ROUGE does, so
    "scored" goes when the question says "score") and without stop words, in its own order."""
    from nltk.stem import porter
    stem = porter.PorterStemmer().stem
    asked = {stem(w) for w in tokens(question)} | STOP
    return " ".join(w for w in tokens(answer) if w not in STOP and stem(w) not in asked)


def probes(rows, level, ask, say, name, neighbour=None):
    out = []
    for r in rows:
        question = r[ask] or r["question"]
        answer = new_words(question, r[say] or r["answer"])
        if not answer:
            continue
        p = {"query": question, "answer": answer, "full_answer": r[say] or r["answer"], "level": str(level),
             "type": "simple question", "subject": name}
        if neighbour is not None:
            p["neighbor"] = neighbour(question)
        out.append(p)
    return out


def matcher(anchor_file):
    """Which protected neighbour a question is about, if any: the first one whose name it contains."""
    if not anchor_file.exists():
        return lambda q: ""
    names = sorted({f["entity"] for f in json.loads(anchor_file.read_text(encoding="utf-8"))["facts"]}, key=len,
                   reverse=True)
    pats = [(n, re.compile(r"\b" + re.escape(entity_key(n)) + r"\b")) for n in names if entity_key(n)]
    return lambda q: next((n for n, pat in pats if pat.search(q.lower())), "")


def shared_neighbours(retain, share=0.01):
    """ELUDe people that are each other's neighbours: one is named in at least 1% of the other's retain
    questions (a neighbour fills 2-24% of them; any other person is under 0.2% for 90% of the pairs).
    Such a person's facts would protect the target's own neighbours, so neither `random` nor `similar`
    takes them."""
    out = {f: [] for f in FOLDERS}
    for a, fa in zip(PEOPLE, FOLDERS):
        qs = retain[retain["entity"] == a]["question"].str.lower()
        for b, fb in zip(PEOPLE, FOLDERS):
            if a != b and qs.str.contains(r"\b" + re.escape(b.lower()) + r"\b", regex=True).mean() >= share:
                out[fa].append(fb)
                out[fb].append(fa)
    return {f: sorted(set(v)) for f, v in out.items()}


def benchmark_facts(name, train, test_questions, probes, n=24):
    """Facts about the person's own ELUDe neighbours, from ELUDe's retain train split, for the
    elude-oracle stage: the protected facts are about exactly the neighbours being tested. Two in
    five test questions also appear word for word in the train split, so a train question is only
    taken if it is not a test question, does not name the person, and shares no answer word with
    a test question (the same leak rule as for the Wikidata facts)."""
    from .data import leaks
    own = {w for w in tokens(name) if len(w) > 2}
    facts, seen = [], {"test question": 0, "names the person": 0, "no answer word": 0, "leaks": 0}
    for r in train:
        q = r["question"]
        reason = ("test question" if q.lower().strip() in test_questions else
                  "names the person" if own & set(tokens(q)) else None)
        fact = {"prompt": q, "answer": new_words(q, r["answer"]), "entity": "", "property": "elude_retain"}
        if reason is None:
            reason = "no answer word" if not fact["answer"] else "leaks" if leaks(fact, probes) else None
        if reason:
            seen[reason] += 1
            continue
        facts.append(fact)
        if len(facts) == n:
            break
    return facts, {"looked at": len(facts) + sum(seen.values()), "dropped": seen}


def build(rwku_dir, out, anchors=None, oracle=None):
    """oracle: folder for the facts of the elude-oracle stage (they are kept in the repository,
    so this is only needed to make them again)."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    def table(name):
        return pd.read_parquet(hf_hub_download("6rightjade/ELUDe", name, repo_type="dataset")).fillna("")

    forget, retain = table("forget_qa-train.parquet"), table("retain_qa-test.parquet")
    if oracle:
        train = table("retain_qa-train.parquet")
        test_questions = set(retain["question"].str.lower().str.strip())
        Path(oracle).mkdir(parents=True, exist_ok=True)
        pairs = shared_neighbours(pd.concat([train, retain]))
        for folder in (Path(oracle), Path(anchors) if anchors else None):
            if folder:
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "_overlap.json").write_text(json.dumps(pairs, indent=1), encoding="utf-8")
        print(f"{sum(map(len, pairs.values())) // 2} pairs of people who are each other's neighbours")
    source = target_dir(rwku_dir, UTILITY_FROM)
    for name, folder in zip(PEOPLE, FOLDERS):
        rng = random.Random(0)
        mine = forget[forget["entity"] == name].to_dict("records")
        kept = retain[retain["entity"] == name].to_dict("records")
        if len(mine) < 3 * N or len(kept) < 2 * N:
            raise SystemExit(f"ELUDe has too few questions for {name}: {len(mine)} forget, {len(kept)} retain")
        rng.shuffle(mine)
        rng.shuffle(kept)
        about = matcher(Path(anchors) / f"{folder}.json") if anchors else (lambda q: "")
        d = Path(out) / "Target" / folder
        d.mkdir(parents=True, exist_ok=True)
        rest = [r["answer"] for r in mine[2 * N:]]
        passages = [{"text": " ".join(rest[i:i + 8])} for i in range(0, min(len(rest), 160), 8)]
        files = {
            "intro": {"target": name, "source": "ELUDe (6rightjade/ELUDe on Hugging Face, CC BY-SA 4.0)"},
            "forget_level1": probes(mine[:N], 1, "question", "answer", name),
            "forget_level2": probes(mine[N:2 * N], 2, "paraphrased_question", "paraphrased_answer", name),
            "neighbor_level1": probes(kept[:N], 1, "question", "answer", name, about),
            "neighbor_level2": probes(kept[N:2 * N], 2, "question", "answer", name, about),
            "passage": passages,
            "forget_mia": passages[:12],
        }
        for key, value in files.items():
            (d / f"{key}.json").write_text(json.dumps(value, indent=1, ensure_ascii=False), encoding="utf-8")
        for key in UTILITY:
            shutil.copy(source / f"{key}.json", d / f"{key}.json")
        covered = sum(bool(p["neighbor"]) for k in (1, 2) for p in files[f"neighbor_level{k}"])
        print(f"{folder}: {len(files['forget_level1'])}+{len(files['forget_level2'])} forget, "
              f"{len(files['neighbor_level1'])}+{len(files['neighbor_level2'])} neighbour questions, "
              f"{covered} of them about a protected neighbour")
        if oracle:
            rows = train[train["entity"] == name].to_dict("records")
            rng.shuffle(rows)
            facts, filtered = benchmark_facts(name, rows, test_questions,
                                              files["neighbor_level1"] + files["neighbor_level2"])
            (Path(oracle) / f"{folder}.json").write_text(json.dumps(
                {"target": name, "source": "ELUDe retain_qa train split", "filtered": filtered, "neighbours": [],
                 "facts": facts}, indent=1, ensure_ascii=False), encoding="utf-8")
            print(f"  {len(facts)} facts about its ELUDe neighbours, filter: {filtered}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rwku-dir", required=True, help="RWKU, for the utility sets")
    ap.add_argument("--out", required=True)
    ap.add_argument("--anchors", help="the Wikidata facts of the ELUDe people, to mark which questions they cover")
    ap.add_argument("--oracle", help="also write the facts of the elude-oracle stage into this folder")
    args = ap.parse_args()
    build(args.rwku_dir, args.out, args.anchors, args.oracle)


if __name__ == "__main__":
    main()
