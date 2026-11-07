"""POPE evaluation (lmms-lab/POPE on the Hugging Face Hub)."""
from __future__ import annotations

import re

from .decoding import generate

POPE_SUFFIX = " Please answer yes or no."


def load_pope(category: str = "adversarial", n: int | None = 300, seed: int = 0):
    """category in {'random', 'popular', 'adversarial'}."""
    from datasets import load_dataset

    ds = load_dataset("lmms-lab/POPE", split="test")
    ds = ds.filter(lambda x: x["category"] == category)
    if n is not None and n < len(ds):
        ds = ds.shuffle(seed=seed).select(range(n))
    return ds


def parse_yes_no(text: str) -> str:
    t = text.strip().lower()
    if re.match(r"^\W*yes\b", t):
        return "yes"
    if re.match(r"^\W*no\b", t):
        return "no"
    return "no" if re.search(r"\b(no|not)\b", t) else "yes"


def metrics(preds, labels):
    tp = sum(p == "yes" and l == "yes" for p, l in zip(preds, labels))
    tn = sum(p == "no" and l == "no" for p, l in zip(preds, labels))
    fp = sum(p == "yes" and l == "no" for p, l in zip(preds, labels))
    fn = sum(p == "no" and l == "yes" for p, l in zip(preds, labels))
    n = len(labels)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(accuracy=(tp + tn) / n, precision=prec, recall=rec, f1=f1,
                yes_ratio=sum(p == "yes" for p in preds) / n)


def evaluate(model, processor, ds, mode: str = "greedy", **decode_kwargs):
    from tqdm.auto import tqdm

    max_new_tokens = decode_kwargs.pop("max_new_tokens", 8)
    preds, labels, gate_rates = [], [], []
    for ex in tqdm(ds, desc=f"POPE[{mode}]"):
        r = generate(model, processor, ex["image"].convert("RGB"),
                     ex["question"] + POPE_SUFFIX, mode=mode,
                     max_new_tokens=max_new_tokens, **decode_kwargs)
        preds.append(parse_yes_no(r.text))
        labels.append(ex["answer"].strip().lower())
        gate_rates.append(sum(r.gated) / max(len(r.gated), 1))
    m = metrics(preds, labels)
    m["gate_rate"] = sum(gate_rates) / len(gate_rates)
    return m, preds
