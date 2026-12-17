"""LoRA unlearning with a forget loss and an optional neighbour guard.

Forget losses: simnpo (default), npo, ga (gradient ascent), rmu (activations of
forget text pushed to a random direction, retain text held in place).

Guards (the `mode`)
    plain    the forget loss alone
    kgloss   + NLL on the neighbour facts (protection through the loss, as in GONE)
    gcmp     every optimiser step projected off the span of the neighbour-fact
             gradients (protection through geometry)
    random   same as gcmp, but the protected facts belong to another target
    generic  same as gcmp, but protecting short texts on unrelated topics; the
             corpus-free version of retain-subspace projection (NSRU, COP)
    similar  same as gcmp, but protecting the other people's facts that are closest in
             meaning to the forget text (graph link or only closeness in meaning?)
    shrink   no protection, but every step shortened to the length gcmp's projection left for the
             same person, step by step (is the projection more than a shorter step?)
    jitter   no protection, but every step loses the same share as gcmp's, along a random direction
             (does the facts' direction matter, or would any change of that size do?)

For gcmp we project the actual parameter step taken by AdamW, not the raw
gradient. Adam rescales each coordinate, so a projected gradient no longer gives
a projected step; projecting the step keeps <g_i, delta> = 0 for every anchor i,
which is the first-order guarantee of the method.
"""

import os
import time

# recent transformers fetch compiled kernels from the Hub by default; keep runs self-contained
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(path, rank=8, dtype=torch.bfloat16, device="cuda"):
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype).to(device)
    cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0,
                     target_modules="all-linear", task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    return model, tok


def lora_params(model):
    return [p for p in model.parameters() if p.requires_grad]


# ---------------------------------------------------------------------------
# losses

def _encode_pairs(tok, pairs, max_len, device):
    """Token ids for prompt+answer, with labels only on the answer tokens."""
    ids, labels = [], []
    for prompt, answer in pairs:
        # a prompt in the chat template already starts with the BOS token
        chat = bool(tok.bos_token) and prompt.startswith(tok.bos_token)
        p = tok(prompt, add_special_tokens=not chat)["input_ids"]
        a = tok(answer, add_special_tokens=False)["input_ids"]
        if prompt and len(a) > 1 and not tok.decode(a[:1]).strip():
            p, a = p + a[:1], a[1:]   # " 1994" splits into " ", "199", "4": the space is not part of the fact
        x = (p + a)[:max_len]
        y = ([-100] * len(p) + a)[:max_len]
        ids.append(x)
        labels.append(y)
    n = max(len(x) for x in ids)
    pad = tok.pad_token_id
    input_ids = torch.tensor([x + [pad] * (n - len(x)) for x in ids], device=device)
    labels = torch.tensor([y + [-100] * (n - len(y)) for y in labels], device=device)
    attn = torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x in ids], device=device)
    return input_ids, labels, attn


def mean_logprob(model, tok, pairs, max_len=256, reduce="mean"):
    """Per-example log-probability of the answer tokens (average, or sum)."""
    device = next(model.parameters()).device
    input_ids, labels, attn = _encode_pairs(tok, pairs, max_len, device)
    logits = model(input_ids=input_ids, attention_mask=attn).logits[:, :-1].float()
    labels = labels[:, 1:]
    mask = labels != -100
    lp = torch.gather(F.log_softmax(logits, -1), 2, labels.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    total = (lp * mask).sum(1)
    return total if reduce == "sum" else total / mask.sum(1).clamp_min(1)


def forget_loss(model, tok, texts, loss="simnpo", beta=2.5, gamma=0.0, max_len=256):
    # forget passages are plain text: empty prompt, the whole passage is the "answer"
    pairs = [("", t) for t in texts]
    if loss == "simnpo":
        lp = mean_logprob(model, tok, pairs, max_len)
        return -(2.0 / beta) * F.logsigmoid(-beta * lp - gamma).mean()
    if loss == "npo":
        # the reference model is the same network with the LoRA switched off
        lp = mean_logprob(model, tok, pairs, max_len, reduce="sum")
        with torch.no_grad(), model.disable_adapter():
            ref = mean_logprob(model, tok, pairs, max_len, reduce="sum")
        return -(2.0 / beta) * F.logsigmoid(-beta * (lp - ref)).mean()
    if loss == "ga":
        return mean_logprob(model, tok, pairs, max_len).mean()
    raise ValueError(loss)


def _hidden(model, tok, texts, layer, max_len):
    device = next(model.parameters()).device
    input_ids, _, attn = _encode_pairs(tok, [("", t) for t in texts], max_len, device)
    h = model(input_ids=input_ids, attention_mask=attn, output_hidden_states=True).hidden_states[layer]
    # the first position is an attention sink with a norm ~100x the others
    # (1650 vs 12 in Qwen2.5 layer 5); left in, it dominates both MSE terms
    attn = attn.clone()
    attn[:, 0] = 0
    return h.float(), attn.unsqueeze(-1).float()


def rmu_loss(model, tok, texts, retain, layer, control, alpha, max_len=256):
    """RMU (Li et al., 2024). On forget text the hidden states after `layer` are
    pulled towards a fixed random vector `control`; on retain text they are kept
    equal to the original model's (LoRA switched off)."""
    h, m = _hidden(model, tok, texts, layer, max_len)
    forget = (((h - control) ** 2).mean(-1, keepdim=True) * m).sum() / m.sum()
    with torch.no_grad(), model.disable_adapter():
        ref, _ = _hidden(model, tok, retain, layer, max_len)
    h, m = _hidden(model, tok, retain, layer, max_len)
    keep = (((h - ref) ** 2).mean(-1, keepdim=True) * m).sum() / m.sum()
    return forget + alpha * keep


def anchor_nll(model, tok, anchors):
    return -mean_logprob(model, tok, anchors).mean()


# ---------------------------------------------------------------------------
# the projection

def _flat_grad(params):
    return torch.cat([p.grad.reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1)
                      for p in params])


def anchor_basis(model, tok, anchors, params, rel_tol=1e-4):
    """Orthonormal basis of span{grad of each anchor's NLL}.

    Uses the N x N Gram matrix rather than an SVD of the d x N matrix: d is a few
    million LoRA parameters and N is ~20, so this is the cheap way round."""
    cols = []
    for pair in anchors:
        model.zero_grad(set_to_none=True)
        anchor_nll(model, tok, [pair]).backward()
        cols.append(_flat_grad(params).float())
    model.zero_grad(set_to_none=True)
    G = torch.stack(cols, 1)                            # d x N
    # unit length, so a fact the model is sure of (tiny gradient) is not cut from the basis
    G = G / G.norm(dim=0).clamp_min(1e-12)
    gram = (G.T @ G).double()
    evals, evecs = torch.linalg.eigh(gram)
    keep = evals > rel_tol * evals.max()
    s = evals[keep].sqrt()
    U = (G.double() @ (evecs[:, keep] / s)).float()     # d x r, orthonormal columns
    return U


def _project_grad(params, U):
    """Takes the part along U out of the gradient, in place, before the optimiser step."""
    with torch.no_grad():
        g = _flat_grad(params).to(U.dtype)
        g = g - U @ (U.T @ g)
        i = 0
        for p in params:
            n = p.numel()
            if p.grad is not None:
                p.grad.copy_(g[i:i + n].view_as(p).to(p.grad.dtype))
            i += n


def _project_step(params, before, U):
    """Takes the part along U out of the step just made. Returns the length of the removed part."""
    after = torch.cat([p.detach().reshape(-1) for p in params])
    step = after - before
    cut = U @ (U.T @ step)
    step = step - cut
    new = before + step
    i = 0
    for p in params:
        n = p.numel()
        p.data.copy_(new[i:i + n].view_as(p))
        i += n
    return float(cut.norm())


# ---------------------------------------------------------------------------
# training

PROJECTED = ("gcmp", "random", "generic", "similar")


def _match_step(params, before, kind, c, noise):
    """Change the step just taken so that a share c of it goes, as gcmp's projection took a share c off: by
    shortening it (shrink) or by removing that much along a random direction (jitter). Returns the length removed."""
    c = float(min(max(c, 0.0), 1.0))
    with torch.no_grad():
        s = torch.cat([p.detach().reshape(-1) for p in params]).float() - before.float()
        n = s.norm()
        if c == 0 or n == 0:
            return 0.0
        if kind == "shrink":
            new = s * (1 - c * c) ** 0.5
        else:
            u = s / n
            q = torch.randn(s.shape, generator=noise).to(s.device)
            q -= (q @ u) * u
            r = c * u + (1 - c * c) ** 0.5 * q / q.norm()
            new = s - (s @ r) * r
        i = 0
        for p in params:
            k = p.numel()
            p.copy_((before[i:i + k].float() + new[i:i + k]).view_as(p).to(p.dtype))
            i += k
    return float(c * n)


def unlearn(model, tok, passages, anchors, mode, loss="simnpo", steps=40, lr=1e-4, batch_size=4,
            beta=2.5, gamma=0.0, anchor_weight=1.0, refresh=5, seed=0,
            eval_fn=None, eval_steps=(), initial=None, rmu=None, stop_at=None, match=None, project_grad=False):
    """`eval_steps`: the steps after which eval_fn is called.
    `rmu` is only used with loss="rmu": dict(retain=texts, layer=int, control=vector, alpha=float).
    `stop_at`: stop after the first evaluation where the forget score is at most this share of its start.
    `project_grad`: also take the part along U out of the gradient before Adam sees it (a stronger projection,
    as in gradient-projection methods; the step is still projected after), so Adam's moments never hold it.
    `match`: (kind, shares), the share c_t of each step that the same person's gcmp run cut off, step by step
    (the last one after its end). kind "shrink": every step shortened to sqrt(1 - c_t^2) of its length, same
    direction. kind "jitter": the component of length c_t |s| along a random direction in the plane of the step
    and a fresh random vector is removed, so the step keeps gcmp's length but loses a part unrelated to any facts."""
    params = lora_params(model)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    gen = torch.Generator().manual_seed(seed)
    noise = torch.Generator().manual_seed(seed + 1)   # jitter's own draws, so the batches stay those of plain
    history = [{"step": 0, **(initial or eval_fn())}] if eval_fn else []
    projected = mode in PROJECTED and len(anchors) > 0
    U, t_anchor, ranks = None, 0.0, []
    # per step: length of the step Adam proposed, length the projection took out, distance from the start;
    # to tell "the projection protects" from "the projection only makes the steps shorter"
    flat = lambda: torch.cat([p.detach().reshape(-1) for p in params]).float()
    start, moves = flat(), []

    # cost of the method only: the evaluations in between are timed and kept out
    # of train_seconds, and the peak memory is taken over the training steps alone
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    peak, t_eval = 0, 0.0
    t0 = time.time()
    model.train()
    for step in range(1, steps + 1):
        # again at step 2: LoRA's B starts at zero, so at step 1 the A weights have no gradient yet
        if projected and ((step - 1) % refresh == 0 or step == 2):
            t = time.time()
            U = anchor_basis(model, tok, anchors, params)
            ranks.append(U.shape[1])
            t_anchor += time.time() - t

        idx = torch.randint(len(passages), (min(batch_size, len(passages)),), generator=gen)
        batch = [passages[i] for i in idx]
        if loss == "rmu":
            r = torch.randint(len(rmu["retain"]), (len(batch),), generator=gen)
            value = rmu_loss(model, tok, batch, [rmu["retain"][i] for i in r],
                             rmu["layer"], rmu["control"], rmu["alpha"])
        else:
            value = forget_loss(model, tok, batch, loss, beta, gamma)
        if mode == "kgloss" and anchors:
            value = value + anchor_weight * anchor_nll(model, tok, anchors)

        opt.zero_grad(set_to_none=True)
        value.backward()
        if projected and project_grad and U is not None:
            _project_grad(params, U)
        before = torch.cat([p.detach().reshape(-1) for p in params])
        opt.step()
        proposed = float((flat() - before.float()).norm())
        removed = _project_step(params, before, U) if projected else 0.0
        if match and match[1]:
            removed = _match_step(params, before, match[0], match[1][min(step, len(match[1])) - 1], noise)
        moves.append([round(proposed, 6), round(removed, 6), round(float((flat() - start).norm()), 6)])

        if eval_fn and step in eval_steps:
            model.eval()
            h = {"step": step, "loss": value.item()}   # .item() also waits for the step to finish
            if cuda:
                peak = max(peak, torch.cuda.max_memory_allocated())
            t = time.time()
            h.update(eval_fn())
            t_eval += time.time() - t
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            history.append(h)
            print(f"  step {step:3d}  loss {h['loss']:.3f}  forget {h['forget']:.3f}  neighbor {h['neighbor']:.3f}",
                  flush=True)
            model.train()
            if stop_at is not None and h["forget"] <= stop_at * history[0]["forget"]:
                break
    model.eval()
    if cuda:
        torch.cuda.synchronize()
        peak = max(peak, torch.cuda.max_memory_allocated())

    return {
        "history": history,
        "train_seconds": time.time() - t0 - t_eval,
        "eval_seconds": t_eval,
        "anchor_seconds": t_anchor,
        "peak_mem_gb": peak / 2**30 if cuda else None,
        "subspace_rank": ranks,
        "moves": moves,
        "trainable_params": sum(p.numel() for p in params),
    }


def relearn(model, tok, pairs, steps=10, lr=1e-4, batch_size=4, seed=0):
    """Relearning attack: plain fine-tuning of the unlearned model on a few of
    the forgotten facts. Knowledge that was only hidden comes back quickly."""
    params = lora_params(model)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    gen = torch.Generator().manual_seed(seed + 1)
    model.train()
    for _ in range(steps):
        idx = torch.randint(len(pairs), (min(batch_size, len(pairs)),), generator=gen)
        opt.zero_grad(set_to_none=True)
        anchor_nll(model, tok, [pairs[i] for i in idx]).backward()
        opt.step()
    model.eval()
