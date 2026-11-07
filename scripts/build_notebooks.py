"""Generate the Colab notebooks in notebooks/. Run: python scripts/build_notebooks.py"""
import json
from pathlib import Path

REPO = "skytinstone/BTS-VLM"
OUT = Path(__file__).resolve().parent.parent / "notebooks"


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n")}


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": src.strip("\n")}


def badge(name):
    return (f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
            f"(https://colab.research.google.com/github/{REPO}/blob/main/notebooks/{name})")


SETUP = code(f'''
# ▶ 런타임 > 런타임 유형 변경 > A100 GPU + 높은 RAM
# 비공개 레포라면: 왼쪽 🔑(Secrets)에 GITHUB_TOKEN 추가 + 노트북 액세스 허용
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
else:
    !git -C /content/BTS-VLM pull -q
%cd /content/BTS-VLM
!pip install -q -r requirements.txt
''')

LOAD = code('''
import torch, bts
from bts import load_model
MODEL_ID = "llava-hf/llava-1.5-7b-hf"   # A100이면 "llava-hf/llava-1.5-13b-hf"도 가능
model, processor = load_model(MODEL_ID, dtype=torch.bfloat16)   # A100: bf16, 양자화 없음
print(torch.cuda.get_device_name(0), "| dtype", model.dtype,
      f"| GPU mem {torch.cuda.memory_allocated()/1e9:.1f} GB")
''')

DRIVE = code('''
from google.colab import drive
drive.mount("/content/drive")
SAVE_DIR = "/content/drive/MyDrive/BTS-VLM"
os.makedirs(SAVE_DIR, exist_ok=True)
''')

notebooks = {}

# ------------------------------------------------------------------ 01
name = "01_diagnosis_bts_score.ipynb"
notebooks[name] = [
    md(f"""
# 01. Diagnosis — BTS score
{badge(name)}

**목표 (기여 C1):** 언어 사전지식 맹신(Blind Trust Syndrome)이 측정 가능함을 보입니다.

$$\\mathrm{{BTS}}_t = p_{{\\text{{blind}}}}(y_t)\\cdot\\Big(1-\\tfrac{{\\mathrm{{JSD}}(p_{{\\text{{vis}}}}\\,\\|\\,p_{{\\text{{blind}}}})}}{{\\ln 2}}\\Big)$$

- `p_vis`: 이미지를 보고 낸 다음 토큰 분포, `p_blind`: 이미지를 **빼고** 낸 분포
- 실험 A: 캡션 생성 중 토큰별 BTS 시각화
- 실험 B: POPE에서 **오답일 때 BTS가 더 높은가?** → AUROC
"""),
    SETUP, LOAD,
    md("## 실험 A. 토큰별 BTS 시각화"),
    code('''
import requests
from PIL import Image
from bts.decoding import generate

url = "http://images.cocodataset.org/val2017/000000039769.jpg"
image = Image.open(requests.get(url, stream=True).raw).convert("RGB")
r = generate(model, processor, image, "Describe this image in detail.", mode="greedy", max_new_tokens=80)
print(r.text)
'''),
    code('''
import matplotlib.pyplot as plt
n = len(r.tokens)
plt.figure(figsize=(max(10, n * 0.25), 3))
plt.bar(range(n), r.bts[:n])
plt.xticks(range(n), r.tokens, rotation=90, fontsize=7)
plt.ylabel("BTS score"); plt.title("Per-token Blind Trust"); plt.tight_layout(); plt.show()

# 생성 길이에 따른 BTS 누적 추이 (환각이 뒤쪽에서 늘어나는지 확인)
import numpy as np
plt.figure(figsize=(6, 3))
plt.plot(np.cumsum(r.bts[:n]) / np.arange(1, n + 1))
plt.xlabel("step"); plt.ylabel("running mean BTS"); plt.show()
'''),
    md("## 실험 B. POPE 정답/오답과 BTS의 관계 (AUROC)"),
    code('''
from sklearn.metrics import roc_auc_score
from bts.pope import load_pope, parse_yes_no, POPE_SUFFIX

ds = load_pope("adversarial", n=200)
scores, wrong = [], []
for ex in ds:
    r = generate(model, processor, ex["image"].convert("RGB"), ex["question"] + POPE_SUFFIX,
                 mode="greedy", max_new_tokens=3)
    pred = parse_yes_no(r.text)
    scores.append(r.bts[0])                       # BTS at the yes/no answer token
    wrong.append(int(pred != ex["answer"].strip().lower()))

print(f"error rate = {sum(wrong)/len(wrong):.3f}")
print(f"AUROC(BTS -> hallucination) = {roc_auc_score(wrong, scores):.3f}")
'''),
    code('''
import numpy as np
s, w = np.array(scores), np.array(wrong)
plt.hist(s[w == 0], bins=20, alpha=.6, label="correct", density=True)
plt.hist(s[w == 1], bins=20, alpha=.6, label="hallucinated", density=True)
plt.xlabel("BTS score"); plt.legend(); plt.show()
'''),
    md("""
### 다음 단계 (TODO)
- [ ] CHAIR: COCO 캡션에서 환각 객체 토큰 vs 실제 객체 토큰의 BTS 비교
- [ ] 시각 토큰 attention 비율과 BTS의 상관 (`attn_implementation="eager"` 필요)
- [ ] blind 조건 변형 비교: 텍스트 전용 vs 노이즈 이미지 vs 검은 이미지
"""),
]

# ------------------------------------------------------------------ 02
name = "02_training_papo.ipynb"
notebooks[name] = [
    md(f"""
# 02. Training — Prior-Aware Preference Optimization (PAPO)
{badge(name)}

**목표 (기여 C2):** 모델이 *이미지를 보지 않고* 했을 답(blind response)을 dispreferred 샘플로 사용하고,
rejected 토큰마다 $w_t = 1 + \\lambda\\cdot\\mathrm{{BTS}}_t$ 로 가중한 DPO로 **bf16 LoRA** 학습합니다.

- Reference 모델 = 같은 모델에서 LoRA를 끈 상태 (메모리 절약)
- 환경: **A100 + 높은 RAM** (bf16, 양자화 없음). 처음엔 `N_TRAIN=200`으로 동작 확인 후 늘리세요.
- ⚠️ POPE 등 **평가용 데이터로 학습하지 마세요.**
"""),
    SETUP, DRIVE, LOAD,
    md("""
## 1. 학습 데이터 준비
아래 `load_train_samples`가 `dict(image, question, answer)` 리스트를 돌려주기만 하면 됩니다.
기본값은 VQAv2 validation 스트리밍 예시이며, **실행 전 데이터셋 컬럼 이름을 반드시 확인**하세요.
"""),
    code('''
from datasets import load_dataset

DATASET = "lmms-lab/VQAv2"   # ← 확인/변경 필요
N_TRAIN = 2000       # A100 기준; 동작 확인용은 200

def load_train_samples(n=N_TRAIN):
    ds = load_dataset(DATASET, split="validation", streaming=True)
    out = []
    for ex in ds:
        print_once = len(out) == 0
        if print_once: print("columns:", list(ex.keys()))
        ans = ex.get("multiple_choice_answer") or ex.get("answer")
        if not ans or ans.lower() in {"yes", "no"}:   # 개방형 답변 위주로
            continue
        out.append(dict(image=ex["image"].convert("RGB"), question=ex["question"],
                        answer=ans))
        if len(out) >= n: break
    return out

samples = load_train_samples()
len(samples)
'''),
    md("## 2. Blind response로 선호 쌍 만들기"),
    code('''
from bts.papo import build_pairs
pairs = build_pairs(model, processor, samples, max_new_tokens=32)
print(len(pairs), "pairs")
for p in pairs[:3]:
    print("Q:", p["question"], "| chosen:", p["chosen"], "| rejected(blind):", p["rejected"])
'''),
    md("## 3. LoRA (bf16) + PAPO 학습"),
    code('''
from bts.papo import add_lora, train_papo
model = add_lora(model, r=16, alpha=32)
history = train_papo(model, processor, pairs, epochs=1, lr=5e-5, beta=0.1,
                     lam=1.0,          # lam=0 → 일반 DPO (ablation)
                     grad_accum=8)
'''),
    code('''
import matplotlib.pyplot as plt, pandas as pd
h = pd.DataFrame(history)
h[["loss", "margin"]].rolling(20).mean().plot(subplots=True, figsize=(8, 4)); plt.show()

ADAPTER_DIR = f"{SAVE_DIR}/papo_lora_lam1.0"
model.save_pretrained(ADAPTER_DIR)
h.to_csv(f"{ADAPTER_DIR}/history.csv", index=False)
print("saved to", ADAPTER_DIR)
'''),
    md("""
### Ablation 체크리스트
- [ ] `lam=0` (BTS 가중치 없는 일반 DPO)
- [ ] rejected를 blind response 대신 노이즈 이미지 응답으로 (POVID식 비교)
- [ ] 데이터 크기 500 / 2k / 10k
"""),
]

# ------------------------------------------------------------------ 03
name = "03_decoding_tgsc.ipynb"
notebooks[name] = [
    md(f"""
# 03. Decoding — Trust-Gated Self-Correction (TGSC)
{badge(name)}

**목표 (기여 C3):** BTS score가 임계값 $\\tau$를 넘을 때만 blind 분포 대비 contrastive 보정을 적용합니다.

$$\\tilde{{\\ell}}_t = (1+\\alpha)\\,\\ell^{{\\text{{vis}}}}_t - \\alpha\\,\\ell^{{\\text{{blind}}}}_t \\quad \\text{{if }} \\mathrm{{BTS}}_t > \\tau$$

| mode | 설명 |
|---|---|
| `greedy` | 기본 디코딩 (baseline) |
| `always` | 매 토큰 보정 (VCD 스타일, 비교군) |
| `tgsc` | **게이트가 열릴 때만 보정 (ours)** |
"""),
    SETUP, LOAD,
    code('''
import requests, time
from PIL import Image
from bts.decoding import generate

url = "http://images.cocodataset.org/val2017/000000039769.jpg"
image = Image.open(requests.get(url, stream=True).raw).convert("RGB")
q = "Describe this image in detail."
for mode in ["greedy", "always", "tgsc"]:
    t0 = time.time()
    r = generate(model, processor, image, q, mode=mode, max_new_tokens=80, tau=0.5, alpha=1.0)
    print(f"[{mode}] {time.time()-t0:.1f}s | gate rate {sum(r.gated)/len(r.gated):.2f} "
          f"| changed {sum(r.changed)}\\n{r.text}\\n")
'''),
    md("## τ 민감도 (POPE adversarial, 소규모)"),
    code('''
from bts.pope import load_pope, evaluate
import pandas as pd

ds = load_pope("adversarial", n=150)
rows = []
m, _ = evaluate(model, processor, ds, mode="greedy"); rows.append(dict(mode="greedy", tau=None, **m))
m, _ = evaluate(model, processor, ds, mode="always"); rows.append(dict(mode="always", tau=None, **m))
for tau in [0.2, 0.35, 0.5, 0.65, 0.8]:
    m, _ = evaluate(model, processor, ds, mode="tgsc", tau=tau)
    rows.append(dict(mode="tgsc", tau=tau, **m))
df = pd.DataFrame(rows); df
'''),
    md("""
### TODO
- [ ] α, β(plausibility) 그리드 탐색
- [ ] 문장 단위 재검증(retrospective self-correction): 게이트가 연속으로 열린 구간을 되돌아가 재생성
- [ ] 지연 시간 측정: blind 스트림 비용 vs VCD (이미지 2회 인코딩)
"""),
]

# ------------------------------------------------------------------ 04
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
"""),
    SETUP, DRIVE, LOAD,
    code('''
from bts.pope import load_pope, evaluate
import pandas as pd

N = 500              # split당 샘플 수 (전체 3000: None, 시간이 오래 걸림)
TAU = 0.5            # 03 노트북에서 고른 값
ADAPTER_DIR = f"{SAVE_DIR}/papo_lora_lam1.0"   # 02 노트북 결과 (없으면 base만 평가)

def run_all(m, tag):
    rows = []
    for split in ["random", "popular", "adversarial"]:
        ds = load_pope(split, n=N)
        for mode in ["greedy", "tgsc"]:
            res, _ = evaluate(m, processor, ds, mode=mode, tau=TAU)
            rows.append(dict(model=tag, split=split, mode=mode, **res))
    return rows

rows = run_all(model, "base")
'''),
    code('''
if os.path.exists(ADAPTER_DIR):
    from peft import PeftModel
    papo_model = PeftModel.from_pretrained(model, ADAPTER_DIR).eval()
    rows += run_all(papo_model, "papo")
else:
    print("adapter not found — skip PAPO rows")

df = pd.DataFrame(rows)
df.to_csv(f"{SAVE_DIR}/pope_results.csv", index=False)
df.pivot_table(index=["model", "mode"], columns="split", values=["accuracy", "f1"]).round(4)
'''),
    md("""
### 추가할 평가 (TODO)
- [ ] CHAIR (COCO val2014 500장, max_new_tokens=512)
- [ ] AMBER, HallusionBench, MMHal-Bench
- [ ] 일반 성능: MME, MMBench → [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) 연동 검토
"""),
]

OUT.mkdir(exist_ok=True)
import copy
for fname, cells in notebooks.items():
    cells = copy.deepcopy(cells)  # SETUP/LOAD/DRIVE are shared between notebooks
    for c in cells:  # nbformat expects list-of-lines
        c["source"] = [l + "\n" for l in c["source"].split("\n")]
        c["source"][-1] = c["source"][-1].rstrip("\n")
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 0,
          "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "A100", "machine_shape": "hm"},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"},
                       "language_info": {"name": "python"}}}
    (OUT / fname).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", fname)
