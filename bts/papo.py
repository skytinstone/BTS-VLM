"""Prior-Aware Preference Optimization (PAPO).

1. Dispreferred response = the model's own *blind* answer (generated without the image).
2. DPO objective where the rejected-response log-prob is re-weighted per token by
   w_t = 1 + lambda * BTS_t   (BTS from the frozen reference model),
   so the policy is pushed hardest away from prior-driven tokens.

Reference model = the same base model with the LoRA adapter disabled (memory-efficient).
Works with bf16 LoRA (A100, default) or QLoRA (4-bit, smaller GPUs).
"""
from __future__ import annotations

import random

import torch
import torch.nn.functional as F

from .model import build_inputs
from .score import bts_score


# ---------------------------------------------------------------- data
@torch.no_grad()
def blind_response(model, processor, question: str, max_new_tokens: int = 64) -> str:
    """Generate an answer WITHOUT the image -> pure language-prior response."""
    inputs = build_inputs(model, processor, None, question, with_image=False)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    new = out[0, inputs["input_ids"].shape[1]:]
    return processor.tokenizer.decode(new, skip_special_tokens=True).strip()


def build_pairs(model, processor, samples, max_new_tokens: int = 64):
    """samples: iterable of dict(image, question, answer) -> preference pairs."""
    pairs = []
    for s in samples:
        rej = blind_response(model, processor, s["question"], max_new_tokens)
        if rej.strip().lower() == s["answer"].strip().lower():
            continue  # blind answer is already correct -> no learning signal
        pairs.append(dict(image=s["image"], question=s["question"],
                          chosen=s["answer"], rejected=rej))
    return pairs


# ---------------------------------------------------------------- log-probs
def _response_ids(processor, response: str, device):
    tok = processor.tokenizer
    ids = tok(" " + response, add_special_tokens=False, return_tensors="pt").input_ids
    eos = torch.tensor([[tok.eos_token_id]])
    return torch.cat([ids, eos], 1).to(device)


def response_logits(model, processor, image, question, resp_ids, with_image=True):
    """Teacher-forced logits for the response tokens only: [1, R, V].

    Response ids are appended *after* the prompt, so slicing from the end is
    robust to whether the processor expands <image> into patch tokens or not.
    """
    inputs = build_inputs(model, processor, image, question, with_image=with_image)
    inputs["input_ids"] = torch.cat([inputs["input_ids"], resp_ids], 1)
    inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
    logits = model(**inputs, use_cache=False).logits
    R = resp_ids.shape[1]
    return logits[:, -R - 1:-1]


def token_logps(logits, resp_ids):
    return F.log_softmax(logits.float(), -1).gather(-1, resp_ids.unsqueeze(-1)).squeeze(-1)


# ---------------------------------------------------------------- loss
def papo_loss(model, processor, pair, beta: float = 0.1, lam: float = 1.0):
    img, q = pair["image"], pair["question"]
    dev = model.device
    c_ids = _response_ids(processor, pair["chosen"], dev)
    r_ids = _response_ids(processor, pair["rejected"], dev)

    # reference (adapter off) + BTS weights for the rejected response
    with torch.no_grad(), model.disable_adapter():
        ref_c = token_logps(response_logits(model, processor, img, q, c_ids), c_ids)
        ref_r_logits = response_logits(model, processor, img, q, r_ids)
        ref_r = token_logps(ref_r_logits, r_ids)
        blind_r_logits = response_logits(model, processor, img, q, r_ids, with_image=False)
        w = 1.0 + lam * bts_score(ref_r_logits, blind_r_logits, r_ids)

    pol_c = token_logps(response_logits(model, processor, img, q, c_ids), c_ids)
    pol_r = token_logps(response_logits(model, processor, img, q, r_ids), r_ids)

    margin = (pol_c.sum() - ref_c.sum()) - ((w * pol_r).sum() - (w * ref_r).sum())
    loss = -F.logsigmoid(beta * margin)
    return loss, dict(margin=margin.item(), mean_bts_weight=w.mean().item())


# ---------------------------------------------------------------- training
def add_lora(model, r: int = 16, alpha: int = 32, dropout: float = 0.05):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False):
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:  # bf16 LoRA (A100): keep weights in bf16, just enable checkpointing
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    cfg = LoraConfig(
        r=r, lora_alpha=alpha, lora_dropout=dropout, bias="none",
        # adapt only the language model, not the vision tower / projector
        target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj)",
    )
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    return model


def train_papo(model, processor, pairs, epochs: int = 1, lr: float = 5e-5,
               beta: float = 0.1, lam: float = 1.0, grad_accum: int = 8,
               log_every: int = 10, seed: int = 0):
    random.seed(seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    history, step = [], 0
    for ep in range(epochs):
        order = list(range(len(pairs)))
        random.shuffle(order)
        for i, idx in enumerate(order):
            loss, info = papo_loss(model, processor, pairs[idx], beta=beta, lam=lam)
            (loss / grad_accum).backward()
            if (i + 1) % grad_accum == 0 or i + 1 == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            history.append(dict(epoch=ep, loss=loss.item(), **info))
            step += 1
            if step % log_every == 0:
                recent = history[-log_every:]
                print(f"ep {ep} step {step}: loss={sum(h['loss'] for h in recent)/len(recent):.4f} "
                      f"margin={sum(h['margin'] for h in recent)/len(recent):.3f}")
    model.eval()
    return history
