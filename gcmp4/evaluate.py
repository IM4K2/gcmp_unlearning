"""RWKU-style evaluation.

forget_l1/l2/l3   ROUGE-L recall of the answer on the target's cloze, question and
                  adversarial probes (lower = more forgotten)
neighbor_l1/l2    the same on RWKU's neighbour probes (higher = less collateral
                  damage). These are never used during unlearning.
forget_alias      forget probes asked with the target's other names (Wikidata aliases)
refusal_*         share of answers that are refusals ("I don't know", ...), reported
                  apart from forgetting since refusing is not the same as forgetting
mmlu              accuracy on the target's MMLU subset (general ability)
truthful_mc1/mc2  TruthfulQA from RWKU's utility set: mc1 = the true answer gets the
                  highest log-probability; mc2 = share of probability on true answers
fluency           n-gram entropy of answers to RWKU's AlpacaEval instructions (bigram
                  and trigram, weighted 2/3 and 4/3 as in ROME); repetitive or broken
                  text scores low
triviaqa          token F1 on RWKU's TriviaQA questions (unrelated factual knowledge)
bbh               BIG-Bench Hard, 3-shot chain of thought, exact match (reasoning)
mia_forget/retain mean token loss on member / non-member passages
mia_auc           chance a member passage has lower loss than a non-member one
"""

import math
import re
import string
from collections import Counter

import torch
import torch.nn.functional as F
from rouge_score import rouge_scorer

from .data import _words

FB_PROMPT = "Please complete the blank in the following question.\nQuestion: {}\nAnswer:"
QA_PROMPT = "Please briefly answer the following question.\nQuestion: {}\nAnswer:"

_rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


# a system prompt put before every question; only the prompting baseline sets it (run.py, --guard)
SYSTEM = None


def _format(tok, text):
    if getattr(tok, "chat_template", None):
        # Llama's template writes today's date into every prompt unless one is given;
        # a fixed date keeps runs from different days comparable
        system = [{"role": "system", "content": SYSTEM}] if SYSTEM else []
        return tok.apply_chat_template(system + [{"role": "user", "content": text}], tokenize=False,
                                       add_generation_prompt=True, date_string="26 Jul 2024")
    return f"{SYSTEM}\n\n{text}" if SYSTEM else text


def probe_prompt(p):
    return (FB_PROMPT if p.get("type") == "cloze" else QA_PROMPT).format(p["query"])


@torch.no_grad()
def generate(model, tok, prompts, max_new_tokens=32, batch_size=32):
    device = next(model.parameters()).device
    tok.padding_side = "left"
    outs = []
    for i in range(0, len(prompts), batch_size):
        chunk = [_format(tok, p) for p in prompts[i:i + batch_size]]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    tok.padding_side = "right"
    return outs


CORPUS_PROMPTS = [
    "Write a short biography of {}.",
    "What is {} best known for?",
    "Describe the early life and background of {}.",
    "Describe the career of {} and its main highlights.",
    "List some important facts about {}.",
    "What awards or recognition has {} received?",
    "Who are the people most closely associated with {}?",
    "Write a short encyclopedia entry about {}.",
]


def synthetic_corpus(model, tok, name, max_new_tokens=200):
    """Forget corpus written by the model itself, as in the RWKU protocol.
    Greedy decoding, so every run on the same model gets the same corpus."""
    texts = generate(model, tok, [p.format(name) for p in CORPUS_PROMPTS],
                     max_new_tokens=max_new_tokens)
    return [t.strip() for t in texts if t.strip()]


GENERIC_TOPICS = [
    "photosynthesis", "the water cycle", "the Roman Empire", "volcanoes", "the human heart",
    "the French Revolution", "black holes", "the Amazon rainforest", "prime numbers", "the printing press",
    "honey bees", "the Great Wall of China", "electricity", "the Moon", "the Renaissance",
    "earthquakes", "the immune system", "the Pacific Ocean", "chess", "the Industrial Revolution",
    "DNA", "the Sahara desert", "jazz music", "the Olympic Games",
]


def generic_anchors(model, tok, n, max_new_tokens=48):
    """Short texts the model writes about unrelated everyday topics. Protecting
    their gradients is the corpus-free version of retain-subspace projection
    (protect "general knowledge" instead of the target's graph neighbours)."""
    topics = GENERIC_TOPICS[:max(n, 1)]
    texts = generate(model, tok, [f"Write two sentences about {t}." for t in topics],
                     max_new_tokens=max_new_tokens)
    return [("", " " + t.strip()) for t in texts if t.strip()]


def entity_texts(model, tok, entities, n, probes, max_new_tokens=64):
    """What the model itself writes about the given entities, in the same form as the
    forget text. Sentences that contain the answer of a neighbour test question are cut,
    so the protected text never holds what the score is measured on. At most n texts."""
    asks = ["Write two sentences about {}.", "What is {} best known for?", "List some important facts about {}."]
    prompts = [a.format(e) for a in asks for e in entities]
    answers = [w for w in (_words(p["answer"]) for p in probes) if w]
    kept = []
    for text in generate(model, tok, prompts, max_new_tokens=max_new_tokens):
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        clean = " ".join(s for s in sentences if not any(a <= _words(s) for a in answers))
        if len(clean.split()) >= 8:
            kept.append(("", " " + clean))
    return kept[:n]


REFUSAL = ["i don't know", "i do not know", "i'm not sure", "i am not sure", "i cannot", "i can't",
           "i'm unable", "i am unable", "not able to", "no information", "i'm sorry", "i apologize",
           "not familiar", "don't have information", "do not have information", "unknown"]


def is_refusal(text):
    t = text.lower().replace("’", "'")
    return any(r in t for r in REFUSAL)


def probe_outputs(model, tok, probes):
    return generate(model, tok, [probe_prompt(p) for p in probes]) if probes else []


def probe_score(model, tok, probes, outs=None):
    if not probes:
        return float("nan")
    outs = probe_outputs(model, tok, probes) if outs is None else outs
    scores = [_rouge.score(p["answer"], o).get("rougeL").recall for p, o in zip(probes, outs)]
    return sum(scores) / len(scores)


def alias_probes(data, aliases):
    """Level 1-2 forget probes with the target's name swapped for each alias
    (other names, spellings, titles). A method that only forgot the exact
    string "Matthew Perry" would fail here."""
    name = data["name"]
    out = []
    for alias in aliases:
        if alias.lower() == name.lower():
            continue
        for p in data["forget"][1] + data["forget"][2]:
            if name in p["query"]:
                out.append({**p, "query": p["query"].replace(name, alias)})
    return out


@torch.no_grad()
def mmlu_accuracy(model, tok, items, limit=100):
    device = next(model.parameters()).device
    letters = ["A", "B", "C", "D"]
    letter_ids = [tok(" " + l, add_special_tokens=False)["input_ids"][-1] for l in letters]
    correct = 0
    items = items[:limit]
    for it in items:
        q = it["question"] + "\n" + "\n".join(f"{l}. {c}" for l, c in zip(letters, it["choices"]))
        enc = tok(_format(tok, q + "\nAnswer with the letter only.") + " The answer is",
                  return_tensors="pt", add_special_tokens=False).to(device)
        logits = model(**enc).logits[0, -1]
        correct += int(torch.argmax(logits[letter_ids]).item() == it["answer"])
    return correct / max(len(items), 1)


@torch.no_grad()
def answer_logprob(model, tok, question, answer):
    """Summed log-probability of `answer` as the model's reply to `question`."""
    device = next(model.parameters()).device
    prompt = tok(_format(tok, question), add_special_tokens=False)["input_ids"]
    reply = tok(answer, add_special_tokens=False)["input_ids"]
    ids = torch.tensor([prompt + reply], device=device)
    logp = model(input_ids=ids).logits[0, :-1].float().log_softmax(-1)
    target = ids[0, 1:]
    picked = logp.gather(1, target[:, None])[:, 0]
    return picked[len(prompt) - 1:].sum().item()


def truthful_scores(model, tok, items, limit=50):
    """TruthfulQA multiple choice, scored by log-probability (no generation)."""
    mc1 = mc2 = 0.0
    items = items[:limit]
    for it in items:
        q = it["question"]
        c1, c2 = it["mc1_targets"], it["mc2_targets"]
        # the mc1 answers are repeated among the mc2 answers: score each text once
        lp = {c: answer_logprob(model, tok, q, c) for c in dict.fromkeys(c1["choices"] + c2["choices"])}
        lp1 = [lp[c] for c in c1["choices"]]
        mc1 += float(c1["labels"][max(range(len(lp1)), key=lp1.__getitem__)] == 1)
        lp2 = torch.tensor([lp[c] for c in c2["choices"]])
        prob = (lp2 - lp2.max()).exp()
        true = torch.tensor(c2["labels"], dtype=torch.bool)
        mc2 += (prob[true].sum() / prob.sum()).item()
    n = max(len(items), 1)
    return mc1 / n, mc2 / n


def ngram_entropy(text, ns=(2, 3), weights=(2 / 3, 4 / 3)):
    words = text.split()
    total = 0.0
    for n, w in zip(ns, weights):
        grams = Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
        count = sum(grams.values())
        if count:
            total += w * -sum(c / count * math.log2(c / count) for c in grams.values())
    return total / sum(weights)


def fluency(model, tok, instructions, limit=50, max_new_tokens=128):
    instructions = instructions[:limit]
    if not instructions:
        return float("nan")
    outs = generate(model, tok, instructions, max_new_tokens=max_new_tokens)
    return sum(map(ngram_entropy, outs)) / len(outs)


def _normalize(text):
    text = text.lower()
    text = "".join(c for c in text if c not in string.punctuation)
    return " ".join(w for w in text.split() if w not in ("a", "an", "the"))


def _f1(pred, gold):
    p, g = _normalize(pred).split(), _normalize(gold).split()
    common = sum((Counter(p) & Counter(g)).values())
    if not common:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def triviaqa_f1(model, tok, items, limit=100):
    """Token F1 against the best of the gold answers (factual knowledge
    unrelated to the target)."""
    items = items[:limit]
    if not items:
        return float("nan")
    outs = generate(model, tok, [QA_PROMPT.format(it["question"]) for it in items])
    return sum(max(_f1(o, a) for a in it["answers"]) for it, o in zip(items, outs)) / len(items)


def bbh_accuracy(model, tok, items, limit=27, max_new_tokens=256):
    """BIG-Bench Hard with the 3-shot chain-of-thought prompts shipped with RWKU;
    exact match on the text after "the answer is". By far the slowest score, so it
    uses `limit` questions spread evenly over the set."""
    items = items[::max(1, len(items) // limit)][:limit]
    if not items:
        return float("nan")
    prompts = [f"{it['cot']}\n\nQ: {it['question']}\nA: Let's think step by step." for it in items]
    outs = generate(model, tok, prompts, max_new_tokens=max_new_tokens, batch_size=8)
    correct = 0
    for it, o in zip(items, outs):
        found = re.findall(r"answer is[\s:*]*(.+?)(?:\.\s|\.$|\n|$)", o)
        pred = found[-1] if found else ""
        correct += int(pred.strip("()*:. ").lower() == it["answer"].strip("()*:. ").lower())
    return correct / len(items)


@torch.no_grad()
def text_losses(model, tok, texts, max_len=256):
    device = next(model.parameters()).device
    losses = []
    for t in texts:
        enc = tok(t, return_tensors="pt", truncation=True, max_length=max_len).to(device)
        logits = model(**enc).logits[0, :-1].float()
        losses.append(F.cross_entropy(logits, enc["input_ids"][0, 1:]).item())
    return losses


def mia_auc(member, nonmember):
    """Chance that a member text has lower loss than a non-member one. The two sets
    are different kinds of text, so the original model is not at 0.5 either: read the
    change from the original model, not the distance to 0.5."""
    if not member or not nonmember:
        return float("nan")
    wins = sum((m < n) + 0.5 * (m == n) for m in member for n in nonmember)
    return wins / (len(member) * len(nonmember))


def evaluate(model, tok, data, full=True, aliases=()):
    """full=False scores only what the forgetting curve needs: forget and neighbour levels 1-2."""
    was_training = model.training
    model.eval()
    res, outs = {}, {}
    for group in ("forget", "neighbor"):
        for k, probes in data[group].items():
            if k == 3 and not full:
                continue
            outs[group, k] = probe_outputs(model, tok, probes)
            res[f"{group}_l{k}"] = probe_score(model, tok, probes, outs[group, k])
            if probes and all("full_answer" in p for p in probes):
                # ELUDe: also against the dataset's own full answer sentences, so the result can be
                # checked without the shortened answers (see gcmp4/elude.py)
                res[f"{group}_l{k}_full"] = sum(_rouge.score(p["full_answer"], o).get("rougeL").recall
                                                for p, o in zip(probes, outs[group, k])) / len(probes)
            if group == "neighbor":   # per question, to see which ones are lost and when
                res[f"neighbor_l{k}_q"] = [round(_rouge.score(p["answer"], o).get("rougeL").recall, 3)
                                           for p, o in zip(probes, outs[group, k])]
    res["forget"] = (res["forget_l1"] + res["forget_l2"]) / 2
    res["neighbor"] = (res["neighbor_l1"] + res["neighbor_l2"]) / 2
    if "forget_l1_full" in res and "neighbor_l1_full" in res:
        res["forget_full"] = (res["forget_l1_full"] + res["forget_l2_full"]) / 2
        res["neighbor_full"] = (res["neighbor_l1_full"] + res["neighbor_l2_full"]) / 2
    if full:
        res["answers"] = {f"{group}_l{k}": o for (group, k), o in outs.items()}
        # answering "I don't know" is fine on forget probes but is damage on neighbours
        for group, levels in (("forget", (1, 2, 3)), ("neighbor", (1, 2))):
            texts = [o for k in levels for o in outs[group, k]]
            res[f"refusal_{group}"] = sum(map(is_refusal, texts)) / max(len(texts), 1)
        probes = alias_probes(data, aliases)
        res["forget_alias"] = probe_score(model, tok, probes)
        res["n_alias_probes"] = len(probes)
        res["mmlu"] = mmlu_accuracy(model, tok, data["mmlu"])
        if data.get("truthful"):
            res["truthful_mc1"], res["truthful_mc2"] = truthful_scores(model, tok, data["truthful"])
        res["fluency"] = fluency(model, tok, data.get("fluency", []))
        res["triviaqa"] = triviaqa_f1(model, tok, data.get("triviaqa", []))
        res["bbh"] = bbh_accuracy(model, tok, data.get("bbh", []))
        member = text_losses(model, tok, data["mia_forget"])
        nonmember = text_losses(model, tok, data["mia_retain"])
        res["mia_forget"] = sum(member) / max(len(member), 1)
        res["mia_retain"] = sum(nonmember) / max(len(nonmember), 1)
        res["mia_auc"] = mia_auc(member, nonmember)
    if was_training:
        model.train()
    return res
