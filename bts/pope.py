"""POPE evaluation (lmms-lab/POPE on the Hugging Face Hub), resumable per sample."""
from __future__ import annotations

import re

from .decoding import generate_batch

POPE_SUFFIX = " Please answer yes or no."


def load_pope(category: str = "adversarial", n: int | None = 300, seed: int = 0, part: str = "test"):
    """category in {'random', 'popular', 'adversarial'}.

    One fixed permutation (seed) per category; part="test" takes the first n questions,
    part="val" the last n. Hyper-parameters (tau, alpha, gamma) are selected on "val" only,
    so tuning never sees the test questions as long as n_test + n_val <= 3000.
    """
    from datasets import load_dataset

    assert part in {"test", "val"}
    ds = load_dataset("lmms-lab/POPE", split="test")
    ds = ds.filter(lambda x: x["category"] == category).shuffle(seed=seed)
    if n is None or n >= len(ds):
        return ds
    idx = range(n) if part == "test" else range(len(ds) - n, len(ds))
    return ds.select(idx)


def pope_keys(ds):
    if "question_id" in ds.column_names:
        return [str(k) for k in ds["question_id"]]
    return [str(i) for i in range(len(ds))]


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
    n = max(len(labels), 1)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(accuracy=(tp + tn) / n, precision=prec, recall=rec, f1=f1,
                yes_ratio=sum(p == "yes" for p in preds) / n,
                fp=fp, fn=fn)  # FP = "yes" on an absent object (the prior-driven error BTS targets)


def summarize(records):
    m = metrics([r["pred"] for r in records], [r["label"] for r in records])
    m["gate_rate"] = sum(r["gate_rate"] for r in records) / max(len(records), 1)
    m["latency_ms"] = 1000 * sum(r["latency_s"] for r in records) / max(len(records), 1)
    m["n"] = len(records)
    return m


def evaluate(model, processor, ds, mode: str = "greedy", run=None, monitor=None,
             name: str | None = None, label: str | None = None, max_new_tokens: int = 8,
             batch_size: int = 16, **decode_kwargs):
    """Evaluate on POPE in batches. With `run`, each answer is logged to Drive and re-running
    skips finished samples (resume after disconnect). Returns (metrics, records)."""
    from .runtime import JsonlLog, resumable_map

    tau = decode_kwargs.get("tau", 0.5)
    name = name or (f"pope_{mode}" + (f"_tau{tau}" if mode == "tgsc" else ""))
    log = run.log(name) if run is not None else JsonlLog(None)

    def batch_fn(exs, keys):
        rs = generate_batch(model, processor, [e["image"].convert("RGB") for e in exs],
                            [e["question"] + POPE_SUFFIX for e in exs], mode=mode,
                            max_new_tokens=max_new_tokens, keys=keys, **decode_kwargs)
        return [dict(pred=parse_yes_no(r.text), label=e["answer"].strip().lower(), text=r.text,
                     question=e["question"],
                     bts0=r.bts[0] if r.bts else None,
                     pmi0=r.pmi[0] if r.pmi else None,
                     gate_rate=sum(r.gated) / max(len(r.gated), 1),
                     changed=int(sum(r.changed)))
                for e, r in zip(exs, rs)]

    def live(recs):
        m = summarize(recs)
        return dict(acc=m["accuracy"], f1=m["f1"], gate=m["gate_rate"])

    recs = resumable_map(ds, pope_keys(ds), None, log, monitor=monitor, stage=name,
                         label=label or name, run=run, metric_fn=live,
                         batch_fn=batch_fn, batch_size=batch_size)
    m = summarize(recs)
    if run is not None:
        run.save_json(m, name)
    return m, recs
