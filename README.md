![IEEE TMM submission: Blind Trust Syndrome](docs/figures/banner.svg)

**English** | [한국어](README.ko.md)

# BTS: Blind Trust Syndrome in Vision-Language Models (VLMs) via Pointwise Mutual Information and Image-Free Contrastive Decoding

**Code and per-sample logs for an IEEE Transactions on Multimedia submission (public, under review)**

> The preprint is on arXiv ([2611.38980](https://arxiv.org/abs/2611.38980)). Every number in the paper's tables and
> figures is computed from the logs in [`results/`](results/). Author: **Minseok Shin**, Horcrux Technologies, Seoul.

[![arXiv](https://img.shields.io/badge/arXiv-2611.38980-b31b1b.svg)](https://arxiv.org/abs/2611.38980)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/skytinstone/BTS-VLM/blob/main/notebooks/00_run_all.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Dashboard: IEEE TMM review progress

The journal does not publish a fixed review schedule, so later steps are dated when they happen.
Source: the IEEE submission portal (checked 2026-12-04).

| Done | Item | Date | Notes |
|:---:|---|---|---|
| ✅ | **Preprint posted on arXiv** | **2026-11-28** | [arXiv:2611.38980](https://arxiv.org/abs/2611.38980) v1; cs.LG, cross-listed in cs.CV and cs.CL; DOI [10.48550/arXiv.2611.38980](https://doi.org/10.48550/arXiv.2611.38980) |
| ✅ | **Submitted to IEEE TMM** | **2026-11-29** | Regular Paper, Manuscript ID MM-033265 |
| ✅ | Repository prepared for review | 2026-12-04 | README, license, results used in the paper only |
| ⬜ | Editorial screening | not announced | |
| ⬜ | Peer review | not announced | |
| ⬜ | **First decision** | not announced | |
| ⬜ | Revision and response to reviewers | not announced | if requested |
| ⬜ | **Final decision** | not announced | |

✅ done · ⬜ open (updated as we go)

Format: the submitted manuscript uses the IEEE journal template. The LaTeX source in [`paper/`](paper/) is the arXiv
version, in the preprint layout.

## What this is about

A VLM can answer as if it had not looked at the image. We call this *Blind Trust Syndrome* and measure it by running the same model twice at every decoding step: once with the image (visual stream) and once with the image removed (blind stream).

| Component | What it does | Code |
|---|---|---|
| **BTS score** | Jensen–Shannon divergence between the visual and blind next-token distributions, combined with the blind model's confidence in the chosen token | [`bts/score.py`](bts/score.py) |
| **PMI** | log p(token \| image) − log p(token \| no image); the simpler detector that the paper finds stronger | [`bts/decoding.py`](bts/decoding.py) |
| **TGSC** (Trust-Gated Self-Correction) | Image-free contrastive decoding, applied only on content tokens whose gate (PMI or BTS) fires | [`bts/decoding.py`](bts/decoding.py) |
| **VCD baseline** | Noised-image contrastive decoding, run under the same greedy baseline | [`bts/decoding.py`](bts/decoding.py) |
| **PAPO** (Prior-Aware Preference Optimization) | DPO + LoRA with the model's own blind answers as dispreferred responses, weighted per token by BTS | [`bts/papo.py`](bts/papo.py) |

## What the paper claims

| # | Claim | Evidence |
|---|---|---|
| 1 | **Blind trust is measurable and predicts errors.** Comparing the model's next-token distribution with and without the image identifies wrong answers. | On LLaVA-1.5-7B, the BTS score detects wrong POPE answers with AUROC 0.71–0.77. PMI does better, 0.78–0.81, on every split. |
| 2 | **Image-free contrastive decoding is exactly PMI re-ranking.** | The paper derives the exact condition under which the contrast changes a token, and proves that a zero-threshold PMI gate loses no answer flip when the image-free distribution is concentrated on two answers. |
| 3 | **Gating keeps the gain while editing far fewer outputs.** | Across 7,200 POPE test questions, the gated decoder changes no yes/no answer relative to always-on correction, yet edits 70–76% fewer responses. |
| 4 | **Removing the image is a better contrast than noising it.** | On LLaVA-1.5-7B, adversarial POPE accuracy rises from 83.58% to 84.50% with image-removed contrast (exact McNemar p = 0.004) but falls to 80.71% with noised-image contrast (VCD) under the same greedy baseline. |
| 5 | **The gain is consistent but small, and it does not transfer to captions.** | Image-removed contrast is at least as accurate as greedy decoding on all 9 model–split pairs and significantly better on 4 after Bonferroni correction. It does not reduce CHAIR hallucination in long captions, and PAPO training does not help. |

## Key figures

**Detecting wrong answers (LLaVA-1.5-7B, POPE, 1,000 questions per split).** Left three panels: ROC of PMI and BTS at
the answer token; PMI is higher on every split. Right: BTS at the answer token for correct and wrong answers on the
adversarial split.

![detection of wrong POPE answers](docs/figures/detection.png)

<table><tr>
<td width="50%" valign="top">

**Which answers change (LLaVA-1.5-7B, 2,400 questions per split).** Relative to greedy decoding, image-removed
contrast changes 28–54 answers per split in both directions. Noised-image contrast changes 108–173, mostly from
"no" to "yes", which raises false positives.

![answers flipped relative to greedy decoding](docs/figures/flips.png)

</td>
<td width="50%" valign="top">

**Blind trust grows along a caption (50 COCO captions).** Mean BTS on content tokens rises from 0.34 (tokens 0–24)
to 0.46 (25–49) and 0.52 (50 onward): the further the model writes, the more it follows its language prior.
Bars: 95% bootstrap intervals.

![mean BTS by position in a caption](docs/figures/caption_bts.png)

</td>
</tr></table>

All figures are in [`paper/figures/`](paper/figures/) (PDF) and are computed from the logs in [`results/`](results/).

## Strengths of this work

| Strength | Why it matters |
|---|---|
| **No training and no extra model** | The correction reuses the same VLM with the image removed. No auxiliary network, external detector or fine-tuning is needed. |
| **Theory, not only tuning** | The flip criterion and the lossless-gate proof explain when and why the correction changes an answer, instead of relying only on hyper-parameter search. |
| **Validated against ground truth** | The diagnostic is tested per answer against POPE labels, with bootstrap intervals and within each answer polarity. |
| **Controlled, paired comparison** | All methods run on the same questions under a greedy baseline, compared per sample with exact McNemar tests, across three models (LLaVA-1.5-7B, LLaVA-1.5-13B, LLaVA-NeXT-Mistral-7B). |
| **Selective correction** | The PMI gate applies the correction only to content tokens where it is needed, so far fewer responses are edited. |
| **Honest reporting of limits** | Negative results (captions, PAPO) are reported, along with how a reported gain depends on the decoding baseline. |
| **Fully open** | Code, a one-click Colab notebook and every per-sample log behind the tables and figures are released. |

## Repository layout

```
bts/                    Library code
  model.py              Model loading (bf16 or 4-bit); visual and blind inputs
  score.py              BTS score (JSD-based)
  decoding.py           Two-stream decoding: greedy, VCD, always-on contrast, TGSC
  papo.py               Blind preference pairs, BTS-weighted DPO, resumable LoRA training
  pope.py               POPE loading, resumable evaluation, metrics
  chair.py              CHAIR on COCO val2014
  stats.py              Bootstrap confidence intervals, exact McNemar test
  pipeline.py           Config, staged Pipeline, run_suite (all models in sequence)
  runtime.py            Resumable run state, JSONL logs, figure/table export
  monitor.py, plots.py  Progress panel; per-run figures
notebooks/
  00_run_all.ipynb      Single entry point that runs every experiment (generated by scripts/)
scripts/
  build_notebooks.py    Regenerates the notebook
results/                Outputs of the runs reported in the paper (see below)
paper/                  LaTeX source of the manuscript (main.tex, references.bib, figures/)
```

## Results used in the paper

| Run directory | Model | Experiments |
|---|---|---|
| [`results/llava15-7b_v4/`](results/llava15-7b_v4/) | `llava-hf/llava-1.5-7b-hf` (main model) | Diagnosis, gate selection, POPE, CHAIR, PAPO (λ = 1 and λ = 0) |
| [`results/llava15-13b_v4/`](results/llava15-13b_v4/) | `llava-hf/llava-1.5-13b-hf` | Diagnosis, gate selection, POPE |
| [`results/llava16-mistral7b_v4/`](results/llava16-mistral7b_v4/) | `llava-hf/llava-v1.6-mistral-7b-hf` | Diagnosis, gate selection, POPE |

Each run directory contains:

- `logs/*.jsonl`: one line per question or caption, with the prediction, label, generated text, scores and latency. These are the raw data behind every number in the paper.
- `metrics/*.json`: aggregate metrics for each log.
- `tables/*.{csv,md,tex}`: the tables, computed from the logs.
- `figures/*.{png,pdf}`: per-run diagnostic figures.
- `manifest.json`, `state.json`: the run configuration and which stages finished.

Where to find each result in the paper:

| In the paper | File |
|---|---|
| Detection of wrong POPE answers, LLaVA-1.5-7B (AUROC of BTS and PMI) | `llava15-7b_v4/tables/diag_auroc.*`, `logs/diag_pope_*.jsonl` |
| Detection on LLaVA-1.5-13B and LLaVA-NeXT | `diag_auroc.*` in the other two run directories |
| BTS along generated captions | `llava15-7b_v4/logs/diag_captions.jsonl` |
| POPE main results, LLaVA-1.5-7B | `llava15-7b_v4/tables/main_pope.*`, `logs/eval_base_*.jsonl` |
| Paired comparisons (improved / worsened, exact McNemar, bootstrap intervals) | `tables/stats_pope.*` in each run directory |
| POPE on LLaVA-1.5-13B and LLaVA-NeXT | `main_pope.*` and `stats_pope.*` in the other two run directories |
| CHAIR on 500 COCO val2014 images | `llava15-7b_v4/tables/chair.*`, `logs/chair_*.jsonl` |
| PAPO ablation | `llava15-7b_v4/tables/ablation_pope.*`, `logs/eval_papo_*.jsonl` |
| PAPO training curves | `llava15-7b_v4/logs/papo_lam*_history.jsonl` |
| PAPO preference-pair examples | `llava15-7b_v4/tables/pairs_examples.*`, `logs/pairs.jsonl` |
| Gate and threshold selection (validation questions only) | `tables/dec_tau_sweep.*`, `tables/dec_alpha_gamma.*`, `logs/dec_*.jsonl` |

The gate threshold τ and the contrast strengths α and γ are selected only on POPE questions that do not overlap the test questions (`n_eval + n_sweep ≤ 3000` is asserted in [`bts/pipeline.py`](bts/pipeline.py)).

## Reproducing the experiments

The experiments were run on Google Colab with one A100 GPU and high RAM, with models loaded in bf16 and no quantization. The full suite takes about 10 A100 hours.

1. Open [`notebooks/00_run_all.ipynb`](notebooks/00_run_all.ipynb) in Colab with the badge above.
2. Select **Runtime → Change runtime type → A100 GPU, High-RAM**.
3. Run all cells. Start with `QUICK_TEST = True` (a few minutes per model, written to separate `*_quick` directories). Then set it to `False` for the full runs.

Notes:

- **Data** is downloaded automatically: POPE (`lmms-lab/POPE`) and VQAv2 (`lmms-lab/VQAv2`, PAPO training pairs) from the Hugging Face Hub, and COCO val2014 annotations and images (CHAIR) from cocodataset.org.
- **State** is kept on Google Drive (`MyDrive/BTS-VLM/runs/<run_name>/`). If the session disconnects, run all cells again. Finished stages are skipped, evaluation resumes per sample, and training resumes from the last checkpoint.
- **Experiment settings** for each model are in `default_suite()` in [`bts/pipeline.py`](bts/pipeline.py).
- **Smaller GPUs:** call `load_model(..., load_in_4bit=True, dtype=torch.float16)`. Results may then differ slightly from the paper.
- **Uploading results to GitHub** happens only if a `GITHUB_TOKEN` secret with write access is set in Colab. Without one, results stay on Drive and everything else runs the same.
- **Language:** the notebook text and some progress messages are in Korean. Code, docstrings and outputs (tables, logs) are in English.

To edit the notebook, change `scripts/build_notebooks.py` and run `python scripts/build_notebooks.py`.

## Building the paper

```bash
cd paper
latexmk -pdf main.tex
```

## Citation

```bibtex
@misc{shin2026bts,
  title         = {{BTS}: Blind Trust Syndrome in Vision-Language Models ({VLMs}) via Pointwise Mutual Information and Image-Free Contrastive Decoding},
  author        = {Shin, Minseok},
  year          = {2026},
  eprint        = {2611.38980},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2611.38980},
  url           = {https://arxiv.org/abs/2611.38980}
}
```

## License

Code is released under the [MIT License](LICENSE). POPE, VQAv2, COCO and the LLaVA model weights are subject to their own licenses.
