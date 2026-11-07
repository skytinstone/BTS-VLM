"""Paper-ready figures. Every function returns a matplotlib Figure (save with run.save_fig)."""
from __future__ import annotations

import textwrap

import numpy as np

COLORS = {"greedy": "#6b7280", "always": "#f59e0b", "tgsc": "#2563eb",
          "correct": "#10b981", "halluc": "#ef4444", "base": "#9ca3af", "papo": "#2563eb"}


def paper_style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "font.size": 10, "axes.titlesize": 11,
        "axes.labelsize": 10, "legend.fontsize": 9, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "pdf.fonttype": 42, "ps.fonttype": 42,  # editable text in PDF (camera-ready)
    })


def token_bts(tokens, scores, content=None, title="Per-token BTS score"):
    """Content tokens in red (gated by TGSC), sub-word continuations / function words in grey."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    n = len(tokens)
    fig, ax = plt.subplots(figsize=(max(8, n * 0.22), 2.8))
    s = np.asarray(scores[:n])
    c = np.ones(n, bool) if content is None else np.asarray(content[:n], bool)
    colors = [plt.cm.Reds(0.25 + 0.75 * v) if ci else (0.75, 0.75, 0.75, 1.0) for v, ci in zip(s, c)]
    ax.bar(range(n), s, color=colors)
    if content is not None:
        ax.legend(handles=[Patch(color=plt.cm.Reds(0.8), label="content token"),
                           Patch(color=(0.75, 0.75, 0.75), label="sub-word / function word")],
                  loc="upper right", fontsize=7, ncol=2)
    ax.set_xticks(range(n))
    ax.set_xticklabels([t.replace("▁", "") for t in tokens], rotation=90, fontsize=7)
    ax.set_ylabel("BTS score"), ax.set_ylim(0, 1), ax.set_title(title)
    fig.tight_layout()
    return fig


def bts_over_length(score_lists, max_len=80):
    """Mean BTS by generation step over many captions (does blind trust accumulate?)."""
    import matplotlib.pyplot as plt
    L = min(max_len, max(len(s) for s in score_lists))
    M = np.full((len(score_lists), L), np.nan)
    for i, s in enumerate(score_lists):
        M[i, :min(L, len(s))] = s[:L]
    import warnings
    with warnings.catch_warnings():   # steps where no caption has a content token -> NaN (expected)
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean, sd = np.nanmean(M, 0), np.nanstd(M, 0)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(mean, color=COLORS["halluc"])
    ax.fill_between(range(L), mean - sd, mean + sd, alpha=.15, color=COLORS["halluc"])
    ax.set_xlabel("generation step"), ax.set_ylabel("BTS score"), ax.set_title("BTS vs. length")
    fig.tight_layout()
    return fig


def bts_hist(scores, wrong):
    import matplotlib.pyplot as plt
    s, w = np.asarray(scores), np.asarray(wrong)
    fig, ax = plt.subplots(figsize=(4.5, 3))
    bins = np.linspace(0, 1, 26)
    ax.hist(s[w == 0], bins=bins, alpha=.6, density=True, label="correct", color=COLORS["correct"])
    ax.hist(s[w == 1], bins=bins, alpha=.6, density=True, label="hallucinated", color=COLORS["halluc"])
    ax.set_xlabel("BTS score at answer token"), ax.set_ylabel("density"), ax.legend()
    fig.tight_layout()
    return fig


def bts_roc(curves):
    """curves: {name: (wrong, scores)}"""
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_auc_score, roc_curve
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    for name, (y, s) in curves.items():
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y, s):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#9ca3af", lw=1)
    ax.set_xlabel("FPR"), ax.set_ylabel("TPR"), ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def training_curves(history, window=25):
    import matplotlib.pyplot as plt
    import pandas as pd
    h = pd.DataFrame(history).set_index("step")
    cols = [c for c in ["loss", "margin", "bts_w"] if c in h]
    fig, axes = plt.subplots(1, len(cols), figsize=(4 * len(cols), 2.8))
    for ax, c in zip(np.atleast_1d(axes), cols):
        ax.plot(h.index, h[c], alpha=.2, color="#6b7280")
        ax.plot(h.index, h[c].rolling(window, min_periods=1).mean(), color=COLORS["papo"])
        ax.set_title(c), ax.set_xlabel("step")
    fig.tight_layout()
    return fig


def tau_sensitivity(df):
    """df rows: mode, tau, accuracy, f1, gate_rate (tgsc rows have tau; baselines tau=None)."""
    import matplotlib.pyplot as plt
    t = df[df["mode"] == "tgsc"].sort_values("tau")
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    ax.plot(t["tau"], t["f1"], "o-", color=COLORS["tgsc"], label="TGSC F1")
    for mode in ["greedy", "always"]:
        r = df[df["mode"] == mode]
        if len(r):
            ax.axhline(r["f1"].iloc[0], ls="--", color=COLORS[mode], label=f"{mode} F1")
    ax.set_xlabel(r"gate threshold $\tau$"), ax.set_ylabel("POPE F1")
    ax2 = ax.twinx()
    ax2.bar(t["tau"], t["gate_rate"], width=0.05, alpha=.2, color=COLORS["tgsc"])
    ax2.set_ylabel("gate rate"), ax2.set_ylim(0, 1), ax2.grid(False)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    return fig


def qualitative(image, texts: dict, question: str = "", width: int = 60):
    """Image on the left, one generated text per decoding mode on the right."""
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(11, 4))
    ax = fig.add_axes([0.0, 0.05, 0.33, 0.9])
    ax.imshow(image), ax.axis("off")
    y = 0.95
    if question:
        fig.text(0.36, y, f"Q: {question}", fontsize=9, style="italic", va="top")
        y -= 0.08
    for mode, txt in texts.items():
        body = textwrap.fill(txt, width)
        fig.text(0.36, y, f"[{mode}]", fontsize=9, weight="bold", color=COLORS.get(mode, "k"), va="top")
        fig.text(0.44, y, body, fontsize=8.5, va="top")
        y -= 0.06 * (body.count("\n") + 1) + 0.04
    return fig


def ablation_bars(df, metric="f1"):
    """df rows: model(base/papo), mode(greedy/tgsc), split, metric."""
    import matplotlib.pyplot as plt
    splits = list(dict.fromkeys(df["split"]))
    combos = [("base", "greedy"), ("base", "tgsc"), ("papo", "greedy"), ("papo", "tgsc")]
    names = {("base", "greedy"): "baseline", ("base", "tgsc"): "+TGSC",
             ("papo", "greedy"): "+PAPO", ("papo", "tgsc"): "BTS (full)"}
    combos = [c for c in combos if ((df["model"] == c[0]) & (df["mode"] == c[1])).any()]
    x = np.arange(len(splits))
    w = 0.8 / max(len(combos), 1)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for j, c in enumerate(combos):
        vals = [df[(df["model"] == c[0]) & (df["mode"] == c[1]) & (df["split"] == s)][metric].mean()
                for s in splits]
        ax.bar(x + j * w - 0.4 + w / 2, vals, w, label=names[c],
               color=["#d1d5db", "#93c5fd", "#60a5fa", "#1d4ed8"][j % 4])
    ax.set_xticks(x), ax.set_xticklabels(splits), ax.set_ylabel(f"POPE {metric.upper()}")
    lo = np.nanmin(df[metric]) - 0.03
    ax.set_ylim(max(0, lo), min(1, np.nanmax(df[metric]) + 0.02))
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.tight_layout()
    return fig
