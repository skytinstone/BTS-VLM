"""Prior-Aware Preference Optimization (PAPO).

1. Dispreferred response = the model's own *blind* answer (generated without the image).
2. DPO objective where the rejected-response log-prob is re-weighted per token by
   w_t = 1 + lambda * BTS_t   (BTS from the frozen reference model),
   so the policy is pushed hardest away from prior-driven tokens.

Reference model = the same base model with the LoRA adapter disabled (memory-efficient).
Works with bf16 LoRA (A100, default) or QLoRA (4-bit, smaller GPUs).

Every stage is resumable: samples are cached to Drive, pairs are logged per sample,
and training saves an atomic checkpoint (adapter + optimizer + RNG + position).
"""
from __future__ import annotations

import json
import random
import re
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F

from .decoding import content_mask
from .model import build_batch_inputs, build_inputs
from .score import bts_score


# ================================================================= data
def cache_samples(run, sample_iter, n: int, monitor=None, stage: str = "cache",
                  label: str = "학습 데이터 캐시"):
    """Save the first n samples of `sample_iter` (dicts with image/question/answer) to Drive.

    Resumable: already cached ids are skipped. Images are stored as JPEG and
    loaded lazily later, so a 2k-sample set does not need to sit in RAM.
    """
    img_dir = run.path("cache", "train_images")
    img_dir.mkdir(parents=True, exist_ok=True)
    log = run.log("train_samples")
    done = log.done_keys()
    if monitor is not None:
        monitor.start(stage, total=n, done=min(len(done), n), label=label)
    if len(done) < n:
        for i, s in enumerate(sample_iter):
            if i >= n:
                break
            sid = f"{i:06d}"
            if sid in done:
                continue
            path = img_dir / f"{sid}.jpg"
            s["image"].convert("RGB").save(path, quality=95)
            log.append(dict(id=sid, image=str(path), question=s["question"], answer=s["answer"]))
            if monitor is not None:
                monitor.update(1)
    if monitor is not None:
        monitor.finish()
    return sorted(log.records(), key=lambda r: r["id"])[:n]


# LLaVA-1.5's standard short-answer instruction: chosen and rejected then share one format,
# so the preference signal is about *content* (grounding), not length or style.
SHORT_ANSWER = "Answer the question using a single word or phrase."

_REFUSAL = re.compile(r"\b(cannot|can't|can not|unable|sorry|as an ai|text-based|language model|"
                      r"not possible|don't know|do not know|no image|without (?:the|an|seeing)|"
                      r"not sure|unclear)\b", re.I)


_NUM = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten".split())}


def normalize_answer(s: str) -> str:
    """VQA-style normalization: lowercase, no punctuation/articles, number words -> digits."""
    s = re.sub(r"[^\w\s]", " ", s.lower())
    return " ".join(_NUM.get(w, w) for w in s.split() if w not in {"a", "an", "the"})


def classify_blind(blind: str, answer: str, max_words: int = 6):
    """None -> keep as a dispreferred sample; otherwise the reason it is skipped."""
    b, a = normalize_answer(blind), normalize_answer(answer)
    if not b:
        return "empty"
    if not blind.isascii() or _REFUSAL.search(blind) or "question:" in blind.lower():
        return "invalid"
    if len(b.split()) > max_words:
        return "too_long"
    if b == a or (a and re.search(rf"\b{re.escape(a)}\b", b)):
        return "blind_correct"   # answerable from the language prior alone
    return None


@torch.no_grad()
def blind_responses(model, processor, questions, max_new_tokens: int = 10) -> list[str]:
    """Answers generated WITHOUT the image (batched, greedy) -> pure language-prior responses."""
    tok = processor.tokenizer
    inputs = build_batch_inputs(model, processor, [None] * len(questions), questions, with_image=False)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    new = out[:, inputs["input_ids"].shape[1]:]
    return [tok.decode(n, skip_special_tokens=True).strip() for n in new]


def blind_response(model, processor, question: str, max_new_tokens: int = 10) -> str:
    return blind_responses(model, processor, [question], max_new_tokens)[0]


def pair_stats(recs) -> dict:
    from collections import Counter
    c = Counter(r.get("skip_reason") or "kept" for r in recs)
    valid = c["kept"] + c["blind_correct"]
    return dict(total=len(recs), **c,
                prior_answerable_rate=c["blind_correct"] / valid if valid else float("nan"))


def build_pairs(model, processor, samples, run=None, monitor=None, max_new_tokens: int = 10,
                batch_size: int = 32, stage: str = "pairs", label: str = "선호 쌍 생성 (blind response)"):
    """samples: list of dict(id, image, question, answer) -> preference pairs (resumable).

    Questions should already carry SHORT_ANSWER. A blind answer that matches the reference
    is dropped (no learning signal) and counted: its rate is the share of questions that the
    language prior alone answers correctly.
    """
    from .runtime import JsonlLog, resumable_map

    log = run.log("pairs") if run is not None else JsonlLog(None)

    def batch_fn(items, keys):
        rejs = blind_responses(model, processor, [s["question"] for s in items], max_new_tokens)
        return [dict(question=s["question"], chosen=s["answer"], rejected=rej,
                     skip_reason=classify_blind(rej, s["answer"])) for s, rej in zip(items, rejs)]

    def live(recs):
        st = pair_stats(recs)
        return dict(kept=st.get("kept", 0), blind_correct=st.get("blind_correct", 0),
                    invalid=st.get("invalid", 0) + st.get("too_long", 0) + st.get("empty", 0))

    recs = resumable_map(samples, [s["id"] for s in samples], None, log, monitor=monitor,
                         stage=stage, label=label, run=run, metric_fn=live,
                         batch_fn=batch_fn, batch_size=batch_size)
    by_id = {s["id"]: s for s in samples}
    pairs = [dict(id=r["id"], image=by_id[r["id"]]["image"], question=r["question"],
                  chosen=r["chosen"], rejected=r["rejected"])
             for r in recs if not r.get("skip_reason") and r["id"] in by_id]
    return sorted(pairs, key=lambda p: p["id"]), pair_stats(recs)


# ================================================================= log-probs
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


# ================================================================= loss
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
        is_content = content_mask(processor.tokenizer, r_ids.device)[r_ids].float()
        w = 1.0 + lam * bts_score(ref_r_logits, blind_r_logits, r_ids) * is_content

    pol_c = token_logps(response_logits(model, processor, img, q, c_ids), c_ids)
    pol_r = token_logps(response_logits(model, processor, img, q, r_ids), r_ids)

    margin = (pol_c.sum() - ref_c.sum()) - ((w * pol_r).sum() - (w * ref_r).sum())
    loss = -F.logsigmoid(beta * margin)
    return loss, dict(margin=margin.item(), bts_w=w.mean().item())


# ================================================================= LoRA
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


# ================================================================= checkpoint
def _save_ckpt(model, opt, ckpt: Path, meta: dict):
    """Atomic save: write to *_tmp, then swap. A crash mid-save never corrupts 'latest'."""
    tmp, old = ckpt.with_name(ckpt.name + "_tmp"), ckpt.with_name(ckpt.name + "_old")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    model.save_pretrained(tmp)
    torch.save(opt.state_dict(), tmp / "optimizer.pt")
    rng = dict(python=random.getstate(), torch=torch.get_rng_state())
    if torch.cuda.is_available():
        rng["cuda"] = torch.cuda.get_rng_state_all()
    torch.save(rng, tmp / "rng.pt")
    (tmp / "trainer_state.json").write_text(json.dumps(meta, indent=1))
    if ckpt.exists():
        shutil.rmtree(old, ignore_errors=True)
        ckpt.rename(old)
    tmp.rename(ckpt)
    shutil.rmtree(old, ignore_errors=True)


def _load_ckpt(model, opt, ckpt: Path):
    """Return trainer meta if a checkpoint exists (falls back to *_old after a crash mid-swap)."""
    for c in (ckpt, ckpt.with_name(ckpt.name + "_old")):
        if (c / "trainer_state.json").exists():
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file
            set_peft_model_state_dict(model, load_file(str(c / "adapter_model.safetensors")))
            opt.load_state_dict(torch.load(c / "optimizer.pt", map_location="cpu"))
            rng = torch.load(c / "rng.pt", weights_only=False)
            random.setstate(rng["python"])
            torch.set_rng_state(rng["torch"])
            if "cuda" in rng and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(rng["cuda"])
            return json.loads((c / "trainer_state.json").read_text())
    return None


# ================================================================= training
def train_papo(model, processor, pairs, run=None, monitor=None, epochs: int = 1,
               lr: float = 5e-5, beta: float = 0.1, lam: float = 1.0, grad_accum: int = 8,
               seed: int = 0, save_every: int = 25, sync_every_min: float = 30,
               tag: str = "papo", stage: str = "train", label: str = "PAPO 학습"):
    """Train with automatic resume.

    save_every:      checkpoint every N optimizer steps (to Drive)
    sync_every_min:  push the training log/curves to Git at most every N minutes
    Re-running the same cell after a disconnect continues from the last checkpoint.
    """
    from .runtime import JsonlLog

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    ckpt = run.path("ckpt", f"{tag}_latest") if run is not None else None
    hist = run.log(f"{tag}_history", key="step") if run is not None else JsonlLog(None, key="step")

    meta = _load_ckpt(model, opt, ckpt) if ckpt is not None else None
    ep0, pos0, opt_step, micro = (meta["epoch"], meta["pos"], meta["opt_step"], meta["micro_step"]) \
        if meta else (0, 0, 0, 0)
    total = epochs * len(pairs)
    if monitor is not None:
        monitor.start(stage, total=total, done=micro, label=label)
        if meta:
            monitor.event(f"체크포인트 복구: epoch {ep0 + 1}, step {micro}/{total}")

    def checkpoint(ep, pos):
        if ckpt is None:
            return
        _save_ckpt(model, opt, ckpt, dict(epoch=ep, pos=pos, opt_step=opt_step, micro_step=micro,
                                          n_pairs=len(pairs), epochs=epochs, lr=lr, beta=beta,
                                          lam=lam, grad_accum=grad_accum, seed=seed))
        if monitor is not None:
            monitor.event(f"💾 체크포인트 저장 (step {micro}, opt_step {opt_step})")

    model.train()
    recent = []
    finished = False
    try:
        for ep in range(ep0, epochs):
            order = list(range(len(pairs)))
            random.Random(seed + ep).shuffle(order)  # deterministic per epoch -> exact resume
            for i in range(pos0 if ep == ep0 else 0, len(order)):
                loss, info = papo_loss(model, processor, pairs[order[i]], beta=beta, lam=lam)
                (loss / grad_accum).backward()
                micro += 1
                rec = dict(step=micro, epoch=ep, loss=loss.item(), **info)
                hist.append(rec)
                recent = (recent + [rec])[-50:]
                if (i + 1) % grad_accum == 0 or i + 1 == len(order):
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    opt_step += 1
                    if opt_step % save_every == 0:
                        checkpoint(ep, i + 1)
                        if run is not None:
                            run.maybe_sync(sync_every_min,
                                           f"[{run.name}] {tag}: step {micro}/{total}")
                if monitor is not None:
                    monitor.update(1, epoch=f"{ep + 1}/{epochs}", opt_step=opt_step,
                                   loss=sum(r["loss"] for r in recent) / len(recent),
                                   margin=sum(r["margin"] for r in recent) / len(recent),
                                   bts_w=sum(r["bts_w"] for r in recent) / len(recent))
            checkpoint(ep + 1, 0)  # epoch boundary
        finished = True
    finally:
        model.eval()
        if monitor is not None:
            monitor.finish("done" if finished else "failed")
        if run is not None and not finished:
            run.sync(f"[{run.name}] {tag}: interrupted at step {micro}/{total}")
    return sorted(hist.records(), key=lambda r: r["step"])
