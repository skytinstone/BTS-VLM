"""Dual-stream decoding: visual stream + blind stream, with Trust-Gated Self-Correction.

modes:
    "greedy" : plain greedy decoding on the visual stream (baseline)
    "always" : contrastive correction at every step (VCD-style, text-only blind stream)
    "tgsc"   : correction applied ONLY when BTS score > tau  (ours)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .model import build_inputs
from .score import bts_score


@dataclass
class DecodeResult:
    text: str
    token_ids: list[int] = field(default_factory=list)
    tokens: list[str] = field(default_factory=list)
    bts: list[float] = field(default_factory=list)      # BTS score of the visual top-1 at each step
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
             beta: float = 0.1) -> DecodeResult:
    assert mode in {"greedy", "always", "tgsc"}
    tok = processor.tokenizer
    eos_id = tok.eos_token_id

    vis_inputs = build_inputs(model, processor, image, question, with_image=True)
    blind_inputs = build_inputs(model, processor, image, question, with_image=False)

    out_v = model(**vis_inputs, use_cache=True)
    out_b = model(**blind_inputs, use_cache=True)
    past_v, past_b = out_v.past_key_values, out_b.past_key_values
    lv, lb = out_v.logits[:, -1], out_b.logits[:, -1]

    res = DecodeResult(text="")
    for _ in range(max_new_tokens):
        top_vis = lv.argmax(-1)
        s = bts_score(lv, lb, top_vis).item()
        apply = mode == "always" or (mode == "tgsc" and s > tau)
        if apply:
            next_tok = contrastive_logits(lv, lb, alpha, beta).argmax(-1)
        else:
            next_tok = top_vis

        res.bts.append(s)
        res.gated.append(apply)
        res.changed.append(bool(apply and next_tok.item() != top_vis.item()))
        res.token_ids.append(next_tok.item())
        if next_tok.item() == eos_id:
            break

        step = next_tok.view(1, 1)
        out_v = model(input_ids=step, past_key_values=past_v, use_cache=True)
        out_b = model(input_ids=step, past_key_values=past_b, use_cache=True)
        past_v, past_b = out_v.past_key_values, out_b.past_key_values
        lv, lb = out_v.logits[:, -1], out_b.logits[:, -1]

    ids = [t for t in res.token_ids if t != eos_id]
    res.tokens = tok.convert_ids_to_tokens(ids)
    res.text = tok.decode(ids, skip_special_tokens=True).strip()
    return res
