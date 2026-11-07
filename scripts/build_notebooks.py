"""Generate the Colab notebooks in notebooks/. Run: python scripts/build_notebooks.py"""
import copy
import json
from pathlib import Path

REPO = "skytinstone/BTS-VLM"
RUN_NAME = "llava15-7b_v1"
OUT = Path(__file__).resolve().parent.parent / "notebooks"


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n")}


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": src.strip("\n")}


def badge(name):
    return (f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
            f"(https://colab.research.google.com/github/{REPO}/blob/main/notebooks/{name})")


RESUME_NOTE = md("""
> 🔁 **세션이 끊겼다면:** 런타임을 다시 연결하고 **런타임 > 모두 실행 (Ctrl+F9)** 하세요.
> 완료된 단계는 ✅로 건너뛰고, 진행 중이던 단계는 Drive에 저장된 지점부터 이어서 실행됩니다.
> 완료된 결과(그림·표·지표·로그)는 GitHub `results/<RUN_NAME>/`에 자동 업로드됩니다.
""")

SETUP = code(f'''
# ▶ 런타임 > 런타임 유형 변경 > A100 GPU + 높은 RAM
# 🔑 Secrets에 GITHUB_TOKEN 추가 (fine-grained PAT, 이 레포에 Contents: Read and write)
#    → 비공개 레포 clone + 결과 자동 업로드에 사용됩니다.
import os
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
REPO = "{REPO}"
try:
    from google.colab import userdata
    _tok = userdata.get("GITHUB_TOKEN")
except Exception:
    _tok = None
_url = f"https://{{_tok}}@github.com/{{REPO}}.git" if _tok else f"https://github.com/{{REPO}}.git"
if not os.path.exists("/content/BTS-VLM"):
    !git clone -q {{_url}} /content/BTS-VLM
!git -C /content/BTS-VLM remote set-url origin {{_url}}
!git -C /content/BTS-VLM pull -q --rebase
!git -C /content/BTS-VLM config user.name "skytinstone (colab)"
!git -C /content/BTS-VLM config user.email "skytinstone@users.noreply.github.com"
%cd /content/BTS-VLM
!pip install -q -r requirements.txt
print("✅ setup done |", "자동 업로드 ON" if _tok else "⚠️ GITHUB_TOKEN 없음 → 자동 업로드 OFF")
''')

RUN = code(f'''
from google.colab import drive
drive.mount("/content/drive")

from bts.runtime import Run, resumable_map
from bts.monitor import Monitor, show_status
from bts import plots
plots.paper_style()

RUN_NAME = "{RUN_NAME}"   # ★ 같은 이름으로 다시 실행하면 끊긴 곳부터 이어서 진행
run = Run(RUN_NAME)       # Drive: MyDrive/BTS-VLM/runs/<RUN_NAME>/
print(run)
show_status(run)          # 이전 세션의 마지막 진행 상태 (있다면)
''')

LOAD = code('''
import torch
from bts import load_model
MODEL_ID = "llava-hf/llava-1.5-7b-hf"   # A100이면 "llava-hf/llava-1.5-13b-hf"도 가능
model, processor = load_model(MODEL_ID, dtype=torch.bfloat16)   # A100: bf16, 양자화 없음
print(torch.cuda.get_device_name(0), "| dtype", model.dtype,
      f"| GPU mem {torch.cuda.memory_allocated()/1e9:.1f} GB")
''')

STATUS = code('''
# 📊 언제든 실행: Drive에 저장된 마지막 진행 상태 + 완료 단계 확인
show_status(run); print(run)
''')

notebooks = {}

# ================================================================== 01
name = "01_diagnosis_bts_score.ipynb"
notebooks[name] = [
    md(f"""
# 01. Diagnosis — BTS score
{badge(name)}

**목표 (기여 C1):** 언어 사전지식 맹신(Blind Trust Syndrome)이 측정 가능함을 보입니다.

$$\\mathrm{{BTS}}_t = p_{{\\text{{blind}}}}(y_t)\\cdot\\Big(1-\\tfrac{{\\mathrm{{JSD}}(p_{{\\text{{vis}}}}\\,\\|\\,p_{{\\text{{blind}}}})}}{{\\ln 2}}\\Big)$$

| 단계 | 산출물 (→ 논문 위치, `paper/04_experiments_tbd.md` 참고) |
|---|---|
| A. 예시 캡션 | `diag_token_bts` → **Figure 2** |
| B. 캡션 50장 BTS 추이 | `diag_bts_over_length` → **Figure 3(b)** |
| C. POPE 3 split | `diag_bts_hist` → **Figure 3(a)**, `diag_bts_roc` → **Figure 3(c)**, `diag_auroc` → **Table 2** |
"""),
    RESUME_NOTE, SETUP, RUN, LOAD,
    code('''
SPLITS = ["random", "popular", "adversarial"]
N_POPE, N_CAPTION = 300, 50
mon = Monitor("01 Diagnosis — BTS score", run=run, stages={
    "diag_example": "A. 예시 캡션",
    "diag_captions": "B. 캡션 BTS 추이",
    **{f"diag_pope_{s}": f"C. POPE {s}" for s in SPLITS},
    "diag_figures": "그림·표 저장",
})
'''),
    md("## A. 예시 캡션의 토큰별 BTS → Figure 2"),
    code('''
import requests, json
from PIL import Image
from bts.decoding import generate

if not run.is_done("diag_example"):
    url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    image = Image.open(requests.get(url, stream=True).raw).convert("RGB")
    mon.start("diag_example", total=1)
    r = generate(model, processor, image, "Describe this image in detail.", mode="greedy", max_new_tokens=80)
    mon.update(1); mon.finish()
    print(r.text)
    run.save_json(dict(text=r.text, tokens=r.tokens, bts=r.bts), "diag_example")
    run.save_fig(plots.token_bts(r.tokens, r.bts), "diag_token_bts", stage="diag_example",
                 caption="Per-token BTS score on a COCO caption.", paper="Figure 2")
    run.complete("diag_example", monitor=mon)
else:
    print("✅ 이미 완료 — 건너뜀")
'''),
    md("## B. 생성 길이에 따른 BTS 추이 (캡션 50장) → Figure 3(b)"),
    code('''
from bts.pope import load_pope, pope_keys
cap_ds = load_pope("random", n=N_CAPTION, seed=1)

def caption_fn(ex):
    r = generate(model, processor, ex["image"].convert("RGB"), "Describe this image in detail.",
                 mode="greedy", max_new_tokens=96)
    return dict(text=r.text, bts=r.bts)

cap_recs = resumable_map(cap_ds, pope_keys(cap_ds), caption_fn, run.log("diag_captions"),
                         monitor=mon, stage="diag_captions", run=run,
                         metric_fn=lambda rs: dict(mean_bts=sum(sum(r["bts"]) / len(r["bts"]) for r in rs) / len(rs)))
run.complete("diag_captions", monitor=mon, sync=False)
'''),
    md("## C. POPE: 오답(환각)일 때 BTS가 더 높은가? → Figure 3(a)(c), Table 2"),
    code('''
from bts.pope import evaluate
diag = {}
for s in SPLITS:
    _, recs = evaluate(model, processor, load_pope(s, n=N_POPE), mode="greedy", run=run,
                       monitor=mon, name=f"diag_pope_{s}", label=f"C. POPE {s}", max_new_tokens=3)
    diag[s] = recs
    run.complete(f"diag_pope_{s}", monitor=mon)
'''),
    md("## 그림·표 저장 (매번 로그에서 다시 그리므로 언제든 재실행 가능)"),
    code('''
import pandas as pd
from sklearn.metrics import roc_auc_score

rows, curves = [], {}
for s, recs in diag.items():
    y = [int(r["pred"] != r["label"]) for r in recs]
    sc = [r["bts0"] for r in recs]
    curves[s] = (y, sc)
    rows.append(dict(split=s, n=len(y), error_rate=sum(y) / len(y),
                     auroc=roc_auc_score(y, sc) if 0 < sum(y) < len(y) else float("nan")))
auroc = pd.DataFrame(rows).set_index("split")
display(auroc)

run.save_table(auroc, "diag_auroc", stage="diag_figures", paper="Table 2",
               caption="AUROC of the BTS score for detecting hallucinated POPE answers.")
y, sc = curves["adversarial"]
run.save_fig(plots.bts_hist(sc, y), "diag_bts_hist", stage="diag_figures", paper="Figure 3(a)",
             caption="BTS score distribution for correct vs. hallucinated answers (POPE adversarial).")
run.save_fig(plots.bts_over_length([r["bts"] for r in cap_recs]), "diag_bts_over_length",
             stage="diag_figures", paper="Figure 3(b)",
             caption="Mean BTS score over generation steps (blind trust accumulates).")
run.save_fig(plots.bts_roc(curves), "diag_bts_roc", stage="diag_figures", paper="Figure 3(c)",
             caption="ROC curves of BTS-based hallucination detection on POPE.")
run.complete("diag_figures", monitor=mon, auroc=auroc["auroc"].round(4).to_dict())
'''),
    STATUS,
]

# ================================================================== 02
name = "02_training_papo.ipynb"
notebooks[name] = [
    md(f"""
# 02. Training — Prior-Aware Preference Optimization (PAPO)
{badge(name)}

**목표 (기여 C2):** 모델이 *이미지를 보지 않고* 낸 답(blind response)을 dispreferred 샘플로 쓰고,
rejected 토큰마다 $w_t = 1 + \\lambda\\cdot\\mathrm{{BTS}}_t$ 로 가중한 DPO로 **bf16 LoRA** 학습합니다.

- 🔁 학습은 `SAVE_EVERY` optimizer step마다 Drive에 체크포인트 저장 → 끊겨도 그 지점부터 이어서
- ☁️ 학습 로그와 곡선은 `SYNC_EVERY_MIN`분마다 GitHub에 업로드
- ⚠️ POPE 등 **평가용 데이터로 학습하지 마세요.**

| 산출물 | 논문 위치 |
|---|---|
| `train_curves_<TAG>` | **Figure A1** (Appendix) |
| `pairs_examples` | **Table A1** (Appendix) |
| LoRA adapter | Drive `runs/<RUN>/adapter_<TAG>/` (Git 제외) |
"""),
    RESUME_NOTE, SETUP, RUN, LOAD,
    md("## 0. 설정"),
    code('''
DATASET = "lmms-lab/VQAv2"   # ← 실행 전 컬럼 이름 확인 필요
N_TRAIN = 2000               # 동작 확인은 200
LAM = 1.0                    # 0.0 → 일반 DPO (ablation)
TAG = f"papo_lam{LAM}".replace(".", "p")   # e.g. papo_lam1p0 (no dots: safe for LaTeX file names)
HP = dict(epochs=1, lr=5e-5, beta=0.1, lam=LAM, grad_accum=8, save_every=25, sync_every_min=30)

mon = Monitor(f"02 Training — {TAG}", run=run, stages={
    "cache": "1. 학습 데이터 캐시", "pairs": "2. 선호 쌍 생성",
    f"train_{TAG}": "3. PAPO 학습", f"figures_{TAG}": "4. 그림·표 저장",
})
'''),
    md("## 1. 학습 데이터 캐시 (Drive에 이미지 저장 → 재시작 시 다시 받지 않음)"),
    code('''
from datasets import load_dataset
from bts.papo import cache_samples

def train_iter():
    ds = load_dataset(DATASET, split="validation", streaming=True)
    first = True
    for ex in ds:
        if first: print("columns:", list(ex.keys())); first = False
        ans = ex.get("multiple_choice_answer") or ex.get("answer")
        if not ans or str(ans).lower() in {"yes", "no"}:   # 개방형 답변 위주
            continue
        yield dict(image=ex["image"], question=ex["question"], answer=str(ans))

samples = cache_samples(run, train_iter(), N_TRAIN, monitor=mon)
run.complete("cache", monitor=mon, n=len(samples))
'''),
    md("## 2. Blind response로 선호 쌍 만들기"),
    code('''
import pandas as pd
from bts.papo import build_pairs
pairs = build_pairs(model, processor, samples, run=run, monitor=mon, max_new_tokens=32)
print(len(pairs), "pairs")
ex = pd.DataFrame(pairs[:8])[["question", "chosen", "rejected"]]
display(ex)
run.save_table(ex, "pairs_examples", stage="pairs", paper="Table A1", index=False,
               caption="Examples of PAPO preference pairs (rejected = blind response).")
run.complete("pairs", monitor=mon, n_pairs=len(pairs))
'''),
    md("## 3. PAPO 학습 (자동 체크포인트 · 이어서 학습)"),
    code('''
from bts.papo import add_lora, train_papo
ADAPTER_DIR = run.path(f"adapter_{TAG}")

if run.is_done(f"train_{TAG}"):
    print("✅ 학습 완료됨 — adapter:", ADAPTER_DIR)
    history = sorted(run.log(f"{TAG}_history", key="step").records(), key=lambda r: r["step"])
else:
    model = add_lora(model, r=16, alpha=32)
    history = train_papo(model, processor, pairs, run=run, monitor=mon, tag=TAG,
                         stage=f"train_{TAG}", **HP)
    model.save_pretrained(ADAPTER_DIR)
    run.complete(f"train_{TAG}", monitor=mon, steps=len(history), **HP)
'''),
    md("## 4. 학습 곡선 저장 → Figure A1"),
    code('''
fig = plots.training_curves(history)
run.save_fig(fig, f"train_curves_{TAG}", stage=f"figures_{TAG}", paper="Figure A1",
             caption=f"PAPO training curves (lambda={LAM}): loss, preference margin, mean BTS weight.")
run.complete(f"figures_{TAG}", monitor=mon)
'''),
    md("""
### Ablation 체크리스트
- [ ] `LAM=0.0` (BTS 가중치 없는 일반 DPO) → 같은 RUN_NAME으로 실행하면 TAG가 달라 따로 저장됩니다
- [ ] rejected를 blind response 대신 노이즈 이미지 응답으로 (POVID식 비교)
- [ ] 데이터 크기 500 / 2k / 10k
"""),
    STATUS,
]

# ================================================================== 03
name = "03_decoding_tgsc.ipynb"
notebooks[name] = [
    md(f"""
# 03. Decoding — Trust-Gated Self-Correction (TGSC)
{badge(name)}

**목표 (기여 C3):** BTS score가 임계값 $\\tau$를 넘을 때만 blind 분포 대비 contrastive 보정을 적용합니다.

$$\\tilde{{\\ell}}_t = (1+\\alpha)\\,\\ell^{{\\text{{vis}}}}_t - \\alpha\\,\\ell^{{\\text{{blind}}}}_t \\quad \\text{{if }} \\mathrm{{BTS}}_t > \\tau$$

| 산출물 | 논문 위치 |
|---|---|
| `dec_qualitative_*` | **Figure 5** |
| `dec_tau_sensitivity` | **Figure 4** |
| `dec_tau_sweep` (F1·gate rate·latency) | **Table 5** |
"""),
    RESUME_NOTE, SETUP, RUN, LOAD,
    code('''
TAUS = [0.2, 0.35, 0.5, 0.65, 0.8]
N_SWEEP = 300
CONFIGS = [("greedy", None), ("always", None)] + [("tgsc", t) for t in TAUS]
cfg_name = lambda m, t: f"dec_{m}" + (f"_tau{t}" if t is not None else "")
mon = Monitor("03 Decoding — TGSC", run=run, stages={
    "dec_qualitative": "정성 비교",
    **{cfg_name(m, t): f"τ sweep: {m}" + (f" τ={t}" if t is not None else "") for m, t in CONFIGS},
    "dec_figures": "그림·표 저장",
})
'''),
    md("## 정성 비교 (같은 이미지, 세 가지 디코딩) → Figure 5"),
    code('''
from bts.decoding import generate
from bts.pope import load_pope
qual_ds = load_pope("adversarial", n=3, seed=7)
Q = "Describe this image in detail."

if not run.is_done("dec_qualitative"):
    mon.start("dec_qualitative", total=len(qual_ds) * 3)
    out = []
    for i, ex in enumerate(qual_ds):
        img = ex["image"].convert("RGB")
        texts = {}
        for mode in ["greedy", "always", "tgsc"]:
            r = generate(model, processor, img, Q, mode=mode, max_new_tokens=80, tau=0.5)
            texts[mode] = r.text
            mon.update(1)
        out.append(texts)
        run.save_fig(plots.qualitative(img, texts, Q), f"dec_qualitative_{i}", stage="dec_qualitative",
                     paper="Figure 5", caption="Qualitative comparison of greedy, always-on contrastive, and TGSC decoding.")
    mon.finish()
    run.save_json(out, "dec_qualitative")
    run.complete("dec_qualitative", monitor=mon)
else:
    print("✅ 이미 완료 — 건너뜀")
'''),
    md("## τ 민감도 (POPE adversarial) — 설정별로 이어서 실행됨"),
    code('''
import pandas as pd
from bts.pope import evaluate
sweep_ds = load_pope("adversarial", n=N_SWEEP)
rows = []
for m, t in CONFIGS:
    kw = dict(tau=t) if t is not None else {}
    res, _ = evaluate(model, processor, sweep_ds, mode=m, run=run, monitor=mon,
                      name=cfg_name(m, t), **kw)
    rows.append(dict(mode=m, tau=t, **res))
    run.complete(cfg_name(m, t), monitor=mon, sync=False)
sweep = pd.DataFrame(rows)
display(sweep)
'''),
    md("## 그림·표 저장 → Figure 4, Table 5"),
    code('''
cols = ["mode", "tau", "accuracy", "f1", "yes_ratio", "gate_rate", "latency_ms"]
run.save_table(sweep[cols], "dec_tau_sweep", stage="dec_figures", paper="Table 5", index=False,
               caption="Effect of the gate threshold tau on POPE (adversarial): accuracy, F1, gate rate and latency.")
run.save_fig(plots.tau_sensitivity(sweep), "dec_tau_sensitivity", stage="dec_figures", paper="Figure 4",
             caption="Sensitivity of TGSC to the gate threshold tau. Bars: fraction of gated tokens.")
best = sweep[sweep["mode"] == "tgsc"].sort_values("f1", ascending=False).iloc[0]
run.complete("dec_figures", monitor=mon, best_tau=float(best["tau"]))
print("best tau =", best["tau"])
'''),
    md("""
### TODO
- [ ] α, β(plausibility) 그리드 탐색
- [ ] 문장 단위 재검증(retrospective self-correction)
"""),
    STATUS,
]

# ================================================================== 04
name = "04_evaluation_pope.ipynb"
notebooks[name] = [
    md(f"""
# 04. Evaluation — 학습 × 디코딩 ablation (POPE)
{badge(name)}

**목표 (기여 C4):** 학습만 / 디코딩만 / 둘 다 를 비교해 두 단계가 서로 보완함을 보입니다.

| | greedy | tgsc |
|---|---|---|
| base | baseline | 디코딩만 |
| + PAPO | 학습만 | **BTS (full)** |

| 산출물 | 논문 위치 |
|---|---|
| `main_pope` | **Table 3** (main results) |
| `ablation_pope` | **Table 4** + `ablation_bars` → **Figure 6** |
"""),
    RESUME_NOTE, SETUP, RUN, LOAD,
    code('''
N = 500              # split당 샘플 수 (전체 3000: None)
TAG = "papo_lam1p0"  # 02에서 학습한 adapter
TAU = run.state().get("dec_figures", {}).get("best_tau", 0.5)   # 03에서 고른 τ (없으면 0.5)
SPLITS = ["random", "popular", "adversarial"]
MODELS = ["base", "papo"]
MODES = ["greedy", "tgsc"]
key = lambda mdl, s, mode: f"eval_{mdl}_{s}_{mode}"
mon = Monitor("04 Evaluation — POPE ablation", run=run, stages={
    **{key(mdl, s, mode): f"{mdl}·{s}·{mode}" for mdl in MODELS for s in SPLITS for mode in MODES},
    "eval_tables": "그림·표 저장",
})
print("tau =", TAU)
'''),
    code('''
import pandas as pd
from bts.pope import load_pope, evaluate
rows = []

def run_model(m, tag):
    for s in SPLITS:
        ds = load_pope(s, n=N)
        for mode in MODES:
            k = key(tag, s, mode)
            res, _ = evaluate(m, processor, ds, mode=mode, tau=TAU, run=run, monitor=mon, name=k)
            rows.append(dict(model=tag, split=s, mode=mode, **res))
            run.complete(k, monitor=mon)

run_model(model, "base")
ADAPTER_DIR = run.path(f"adapter_{TAG}")
if ADAPTER_DIR.exists():
    from peft import PeftModel
    run_model(PeftModel.from_pretrained(model, str(ADAPTER_DIR)).eval(), "papo")
else:
    print("⚠️ adapter 없음 — 02 노트북을 먼저 완료하세요. base만 저장합니다.")
'''),
    md("## 그림·표 저장 → Table 3, Table 4, Figure 6"),
    code('''
df = pd.DataFrame(rows)
name_map = {("base", "greedy"): "Baseline", ("base", "tgsc"): "+ TGSC",
            ("papo", "greedy"): "+ PAPO", ("papo", "tgsc"): "BTS (full)"}
df["method"] = [name_map[(a, b)] for a, b in zip(df["model"], df["mode"])]
main = df.pivot_table(index="method", columns="split", values=["accuracy", "f1"]).round(4)
main = main.reindex([v for v in name_map.values() if v in main.index])
display(main)
run.save_table(main, "main_pope", stage="eval_tables", paper="Table 3",
               caption=f"POPE results (N={N} per split, tau={TAU}).")
abl = df[["method", "split", "accuracy", "f1", "yes_ratio", "gate_rate", "latency_ms"]]
run.save_table(abl, "ablation_pope", stage="eval_tables", paper="Table 4", index=False,
               caption="Ablation of training (PAPO) and decoding (TGSC).")
run.save_fig(plots.ablation_bars(df, "f1"), "ablation_bars", stage="eval_tables", paper="Figure 6",
             caption="Complementarity of PAPO and TGSC on POPE F1.")
run.complete("eval_tables", monitor=mon)
'''),
    md("""
### 추가할 평가 (TODO)
- [ ] CHAIR (COCO val2014 500장, max_new_tokens=512)
- [ ] AMBER, HallusionBench, MMHal-Bench
- [ ] 일반 성능: MME, MMBench → [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) 연동 검토
"""),
    STATUS,
]

OUT.mkdir(exist_ok=True)
for fname, cells in notebooks.items():
    cells = copy.deepcopy(cells)  # shared cells (SETUP/RUN/LOAD/...)
    for c in cells:  # nbformat expects list-of-lines
        c["source"] = [l + "\n" for l in c["source"].split("\n")]
        c["source"][-1] = c["source"][-1].rstrip("\n")
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 0,
          "metadata": {"accelerator": "GPU",
                       "colab": {"provenance": [], "gpuType": "A100", "machine_shape": "hm"},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"},
                       "language_info": {"name": "python"}}}
    (OUT / fname).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", fname)
