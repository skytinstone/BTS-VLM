"""Dual-stream decoding: visual stream + blind stream, with Trust-Gated Self-Correction.

modes:
    "greedy" : plain greedy decoding on the visual stream (baseline)
    "always" : contrastive correction at every step (VCD-style, text-only blind stream)
    "tgsc"   : correction applied ONLY when BTS score > tau on a content token (ours)

Content tokens: word-initial alphabetic tokens that are not function words, plus digits.
Sub-word continuations ("c|ouch") and function words ("the", "on") are fixed by the text
itself, so their BTS score is high for a trivial reason; gating them wastes compute and
cannot fix a hallucination.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .model import build_inputs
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


def _is_content(mask, token_id: int) -> bool:
    return bool(mask[token_id].item()) if token_id < mask.numel() else False


@dataclass
class DecodeResult:
    text: str
    token_ids: list[int] = field(default_factory=list)
    tokens: list[str] = field(default_factory=list)
    bts: list[float] = field(default_factory=list)      # BTS of the visual top-1 at each step (if tracked)
    content: list[bool] = field(default_factory=list)   # whether the visual top-1 is a content token
    gated: list[bool] = field(default_factory=list)     # whether correction was applied
    changed: list[bool] = field(default_factory=list)   # whether correction changed the token


def contrastive_logits(logits_vis, logits_blind, alpha: float = 1.0, beta: float = 0.1):
    """(1+a)*vis - a*blind, restricted to the plausible set {p_vis >= beta * max p_vis}."""
    logits_vis, logits_blind = logits_vis.float(), logits_blind.float()
    probs = logits_vis.softmax(-1)
    plausible = probs >= beta * probs.max(-1, keepdim=True).values
    out = (1 + alpha) * logits_vis - alpha * logits_blind
    return out.masked_fill(~plausible, float("-inf"))


@torch.no_grad()
def generate(model, processor, image, question: str, mode: str = "tgsc",
             max_new_tokens: int = 64, tau: float = 0.5, alpha: float = 1.0,
             beta: float = 0.1, gate_on: str = "content", track_bts: bool = True) -> DecodeResult:
    """beta = plausibility cut-off (gamma in the paper).
    gate_on: "content" (default) or "all" tokens.
    track_bts: for mode="greedy", False skips the blind stream entirely (true baseline latency).
    """
    assert mode in {"greedy", "always", "tgsc"} and gate_on in {"content", "all"}
    tok = processor.tokenizer
    eos_id = tok.eos_token_id
    need_blind = mode != "greedy" or track_bts

    vis_inputs = build_inputs(model, processor, image, question, with_image=True)
    out_v = model(**vis_inputs, use_cache=True)
    past_v, lv = out_v.past_key_values, out_v.logits[:, -1]
    cmask = content_mask(tok, lv.device)
    if need_blind:
        blind_inputs = build_inputs(model, processor, image, question, with_image=False)
        out_b = model(**blind_inputs, use_cache=True)
        past_b, lb = out_b.past_key_values, out_b.logits[:, -1]

    res = DecodeResult(text="")
    for _ in range(max_new_tokens):
        top_vis = lv.argmax(-1)
        is_c = _is_content(cmask, top_vis.item())
        apply = False
        if need_blind:
            s = bts_score(lv, lb, top_vis).item()
            res.bts.append(s)
            apply = mode == "always" or (mode == "tgsc" and s > tau and (gate_on == "all" or is_c))
        next_tok = contrastive_logits(lv, lb, alpha, beta).argmax(-1) if apply else top_vis

        res.content.append(is_c)
        res.gated.append(apply)
        res.changed.append(bool(apply and next_tok.item() != top_vis.item()))
        res.token_ids.append(next_tok.item())
        if next_tok.item() == eos_id:
            break

        step = next_tok.view(1, 1)
        out_v = model(input_ids=step, past_key_values=past_v, use_cache=True)
        past_v, lv = out_v.past_key_values, out_v.logits[:, -1]
        if need_blind:
            out_b = model(input_ids=step, past_key_values=past_b, use_cache=True)
            past_b, lb = out_b.past_key_values, out_b.logits[:, -1]

    ids = [t for t in res.token_ids if t != eos_id]
    res.tokens = tok.convert_ids_to_tokens(ids)
    res.text = tok.decode(ids, skip_special_tokens=True).strip()
    return res
