"""Batched dual-stream decoding: visual stream + contrast stream, with Trust-Gated Self-Correction.

modes:
    "greedy" : plain greedy decoding on the visual stream (baseline)
    "always" : contrastive correction at every step
    "tgsc"   : correction applied ONLY when BTS score > tau on a content token (ours)
contrast:
    "blind"  : the same prompt with the image removed (language prior; ours)
    "noise"  : the image corrupted with diffusion noise (VCD; Leng et al., 2024)

Content tokens: word-initial alphabetic tokens that are not function words, plus digits.
Sub-word continuations ("c|ouch") and function words ("the", "on") are fixed by the text
itself, so their BTS score is high for a trivial reason; gating them wastes compute and
cannot fix a hallucination.

All examples in a batch are left-padded; position ids are derived from the attention mask so
batched and single-example decoding produce the same tokens.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import torch

from .model import build_batch_inputs
from .score import bts_score

STOPWORDS = set("""
a an the of on in at to for from by with without about above below between into onto over under
up down out off near and or but nor so yet if then than as is are was were be been being am
do does did has have had having can could will would shall should may might must
it its this that these those there here which who whom whose what when where why how
i you he she we they me him her us them my your his our their mine yours ours theirs
also very just only too not some any each every all both either neither such other another
s t ll re ve d m
""".split())  # "yes"/"no" deliberately kept as content (POPE answers)

_MASK_CACHE: dict = {}


def content_mask(tokenizer, device) -> torch.Tensor:
    """Boolean mask over the vocabulary: True for content tokens."""
    key = (id(tokenizer), str(device))
    if key not in _MASK_CACHE:
        toks = tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))
        mask = []
        for t in toks:
            t = t or ""
            w = t.lstrip("▁").lstrip("Ġ")
            word_start = t.startswith("▁") or t.startswith("Ġ")
            mask.append((word_start and w.isalpha() and w.lower() not in STOPWORDS) or w.isdigit())
        _MASK_CACHE[key] = torch.tensor(mask, dtype=torch.bool, device=device)
    return _MASK_CACHE[key]


@dataclass
class DecodeResult:
    text: str
    token_ids: list[int] = field(default_factory=list)
    tokens: list[str] = field(default_factory=list)
    bts: list[float] = field(default_factory=list)      # BTS of the visual top-1 at each step (if tracked)
    content: list[bool] = field(default_factory=list)   # whether the visual top-1 is a content token
    gated: list[bool] = field(default_factory=list)     # whether correction was applied
    changed: list[bool] = field(default_factory=list)   # whether correction changed the token
    pmi: list[float] = field(default_factory=list)      # log p_vis(top) - log p_contrast(top) at each step


def contrastive_logits(logits_vis, logits_con, alpha: float = 1.0, beta: float = 0.1):
    """(1+a)*vis - a*contrast, restricted to the plausible set {p_vis >= beta * max p_vis}."""
    logits_vis, logits_con = logits_vis.float(), logits_con.float()
    probs = logits_vis.softmax(-1)
    plausible = probs >= beta * probs.max(-1, keepdim=True).values
    out = (1 + alpha) * logits_vis - alpha * logits_con
    return out.masked_fill(~plausible, float("-inf"))


def add_diffusion_noise(pixel_values: torch.Tensor, noise_step: int = 500, seeds=None) -> torch.Tensor:
    """Forward diffusion q(x_t | x_0) on the processed image, as in the VCD implementation
    (sigmoid beta schedule over 1000 steps, t = noise_step). One generator per example (seeds)."""
    betas = torch.sigmoid(torch.linspace(-6, 6, 1000)) * (0.5e-2 - 1e-5) + 1e-5
    a_bar = torch.cumprod(1 - betas, 0)[noise_step]
    x = pixel_values.float()
    noise = torch.empty_like(x, device="cpu")
    for i in range(x.shape[0]):
        g = torch.Generator().manual_seed(int(seeds[i]) if seeds is not None else i)
        noise[i] = torch.randn(x[i].shape, generator=g)
    noisy = a_bar.sqrt() * x + (1 - a_bar).sqrt() * noise.to(x.device)
    return noisy.to(pixel_values.dtype)


def _prefill(model, inputs):
    am = inputs["attention_mask"]
    pos = (am.long().cumsum(-1) - 1).clamp(min=0)
    out = model(**inputs, position_ids=pos, use_cache=True)
    return out.past_key_values, out.logits[:, -1], am


def _step(model, token_ids, past, am):
    am = torch.cat([am, am.new_ones(am.shape[0], 1)], 1)
    pos = am.long().sum(-1, keepdim=True) - 1
    out = model(input_ids=token_ids[:, None], attention_mask=am, position_ids=pos,
                past_key_values=past, use_cache=True)
    return out.past_key_values, out.logits[:, -1], am


def _seed(key) -> int:
    return zlib.crc32(str(key).encode()) & 0x7FFFFFFF


@torch.no_grad()
def generate_batch(model, processor, images, questions, mode: str = "tgsc",
                   max_new_tokens: int = 64, tau: float = 0.5, alpha: float = 1.0,
                   beta: float = 0.1, gate_on: str = "content", contrast: str = "blind",
                   track_bts: bool = True, noise_step: int = 500, keys=None,
                   gate_signal: str = "bts") -> list[DecodeResult]:
    """beta = plausibility cut-off (gamma in the paper).
    gate_on:   "content" (default) or "all" tokens.
    gate_signal: "bts" opens the gate when BTS > tau; "pmi" when log p_vis(top) - log p_contrast(top) < -tau,
               i.e. the image lowered the probability of the token that is still ranked first.
    track_bts: for mode="greedy", False skips the contrast stream entirely (true baseline latency).
    keys:      per-example ids, used to seed the VCD noise reproducibly.
    """
    assert mode in {"greedy", "always", "tgsc"} and gate_on in {"content", "all"}
    assert contrast in {"blind", "noise"} and gate_signal in {"bts", "pmi"}
    tok = processor.tokenizer
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    B = len(questions)
    need_c = mode != "greedy" or track_bts

    vis = build_batch_inputs(model, processor, images, questions, with_image=True)
    past_v, lv, am_v = _prefill(model, vis)
    if need_c:
        if contrast == "blind":
            con = build_batch_inputs(model, processor, images, questions, with_image=False)
        else:
            con = dict(vis)
            seeds = [_seed(k) for k in keys] if keys is not None else None
            con["pixel_values"] = add_diffusion_noise(vis["pixel_values"], noise_step, seeds)
        past_c, lc, am_c = _prefill(model, con)
    cmask = content_mask(tok, lv.device)
    V = cmask.numel()

    results = [DecodeResult(text="") for _ in range(B)]
    done = [False] * B
    for _ in range(max_new_tokens):
        top = lv.argmax(-1)
        is_c = cmask[top.clamp(max=V - 1)] & (top < V)
        if need_c:
            s = bts_score(lv, lc, top)
            pmi = (lv.float().log_softmax(-1) - lc.float().log_softmax(-1)).gather(-1, top[:, None])[:, 0]
            if mode == "always":
                apply = torch.ones_like(is_c)
            elif mode == "tgsc":
                fired = (s > tau) if gate_signal == "bts" else (pmi < -tau)
                apply = fired & (is_c | (gate_on == "all"))
            else:
                apply = torch.zeros_like(is_c)
            nxt = torch.where(apply, contrastive_logits(lv, lc, alpha, beta).argmax(-1), top)
            s_l, pmi_l = s.tolist(), pmi.tolist()
        else:
            apply = torch.zeros_like(is_c)
            nxt = top
        top_l, nxt_l, c_l, a_l = top.tolist(), nxt.tolist(), is_c.tolist(), apply.tolist()
        for i in range(B):
            if done[i]:
                nxt_l[i] = pad_id
                continue
            r = results[i]
            if need_c:
                r.bts.append(s_l[i])
                r.pmi.append(pmi_l[i])
            r.content.append(c_l[i])
            r.gated.append(a_l[i])
            r.changed.append(bool(a_l[i] and nxt_l[i] != top_l[i]))
            r.token_ids.append(nxt_l[i])
            if nxt_l[i] == eos_id:
                done[i] = True
        if all(done):
            break
        step_ids = torch.tensor(nxt_l, device=lv.device)
        past_v, lv, am_v = _step(model, step_ids, past_v, am_v)
        if need_c:
            past_c, lc, am_c = _step(model, step_ids, past_c, am_c)

    for r in results:
        ids = [t for t in r.token_ids if t != eos_id]
        r.tokens = tok.convert_ids_to_tokens(ids)
        r.text = tok.decode(ids, skip_special_tokens=True).strip()
    return results


def generate(model, processor, image, question: str, **kwargs) -> DecodeResult:
    """Single-example convenience wrapper (same code path as the batched version)."""
    return generate_batch(model, processor, [image], [question], **kwargs)[0]
