"""BTS score: token-level diagnosis of Blind Trust Syndrome.

Intuition: if the next-token distribution *with* the image is almost the same
as the distribution *without* the image (blind), and the blind model is already
confident about the chosen token, the model is relying on its language prior
rather than on visual evidence.

    BTS_t = p_blind(y_t) * (1 - JSD(p_vis || p_blind) / ln 2)      in [0, 1]

High BTS_t  -> the token is "blindly trusted" (prior-driven)
Low  BTS_t  -> the image changed the prediction (visually grounded)
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def js_divergence(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    """Jensen-Shannon divergence (natural log) between two logit tensors [..., V]."""
    logp = F.log_softmax(logits_p.float(), dim=-1)
    logq = F.log_softmax(logits_q.float(), dim=-1)
    p, q = logp.exp(), logq.exp()
    logm = torch.log((p + q) / 2 + 1e-12)
    return 0.5 * ((p * (logp - logm)).sum(-1) + (q * (logq - logm)).sum(-1))


def bts_score(logits_vis: torch.Tensor, logits_blind: torch.Tensor,
              token_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Compute BTS score.

    Args:
        logits_vis:   [..., V] image-conditioned logits
        logits_blind: [..., V] image-ablated (blind) logits
        token_ids:    [...]    chosen tokens; defaults to argmax of logits_vis
    """
    if token_ids is None:
        token_ids = logits_vis.argmax(-1)
    p_blind = F.softmax(logits_blind.float(), dim=-1)
    p_blind_tok = p_blind.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1)
    agreement = 1.0 - js_divergence(logits_vis, logits_blind) / math.log(2)
    return (p_blind_tok * agreement.clamp(0, 1)).clamp(0, 1)
