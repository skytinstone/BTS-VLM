"""Generate the Colab notebooks in notebooks/. Run: python scripts/build_notebooks.py

00_run_all.ipynb runs the whole experiment in one notebook.
01-04 run single stages; all of them call the same functions in bts/pipeline.py
and share the same Drive run directory, so they can be mixed freely.
"""
import copy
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


# ---------------------------------------------------------------- shared cells
RESUME_NOTE = md("""
> 🔁 **세션이 끊겼다면:** 런타임을 다시 연결하고 **런타임 > 모두 실행 (Ctrl+F9)** 하세요.
> 완료된 단계는 ✅로 건너뛰고, 진행 중이던 단계는 Drive에 저장된 지점부터 이어서 실행됩니다.
> 완료된 결과(그림·표·지표·로그)는 GitHub `results/<RUN_NAME>/`에 자동 업로드됩니다.
""")

SETUP = code(f'''
# ▶ 런타임 > 런타임 유형 변경 > A100 GPU + 높은 RAM
# 🔑 Secrets에 GITHUB_TOKEN 추가 (fine-grained PAT, 이 레포에 Contents: Read and write)
import os
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
REPO = "{REPO}"
_tok = None
try:
    from google.colab import userdata
    for _name in ("GITHUB_TOKEN", "GH_TOKEN"):   # 둘 중 등록한 이름을 사용
        try:
            _tok = userdata.get(_name)
            break
        except Exception:
            pass
except Exception:
    pass
_url = f"https://{{_tok}}@github.com/{{REPO}}.git" if _tok else f"https://github.com/{{REPO}}.git"
if not os.path.exists("/content/BTS-VLM"):
    !git clone -q {{_url}} /content/BTS-VLM
!git -C /content/BTS-VLM remote set-url origin {{_url}}
!git -C /content/BTS-VLM pull -q --rebase
!git -C /content/BTS-VLM config user.name "skytinstone (colab)"
!git -C /content/BTS-VLM config user.email "skytinstone@users.noreply.github.com"
%cd /content/BTS-VLM
# Colab의 구버전 torchao(0.10)는 최신 peft의 LoRA 생성 시 ImportError를 일으킴 → 제거 (이 프로젝트는 torchao 미사용)
!pip uninstall -y -q torchao
!pip install -q -r requirements.txt
print("✅ setup done |", "자동 업로드 ON" if _tok else "⚠️ GITHUB_TOKEN 없음 → 자동 업로드 OFF")
''')

CONFIG = code('''
# ⚙️ 실험 설정 — 모든 노트북(00~04)이 같은 설정이면 같은 Drive 폴더를 공유합니다.
QUICK_TEST = True   # ★ 처음엔 True: 아주 작은 규모로 전체 흐름 점검 (별도 폴더 *_quick)
                    #   문제가 없으면 False로 바꾸고 다시 '모두 실행' → 본 실험

from bts.pipeline import Config, Pipeline
cfg = Config(
    run_name="llava15-7b_v2",              # 같은 이름으로 다시 실행하면 이어서 진행
    model_id="llava-hf/llava-1.5-7b-hf",   # A100이면 "llava-hf/llava-1.5-13b-hf"도 가능
    n_diag_pope=300, n_caption=50,         # 1. 진단
    n_sweep=300,                           # 2. 디코딩 튜닝용 POPE val 문항 (test와 겹치지 않음)
    taus=(0.2, 0.35, 0.5, 0.65, 0.8), alphas=(1.0, 2.0, 3.0), gammas=(0.1, 0.01),
    gate_on="content",                     #    "all" → 게이트를 모든 토큰에 (ablation)
    n_eval=500,                            # 3/5. POPE test 평가 (split당, n_eval + n_sweep ≤ 3000)
    train_dataset="lmms-lab/VQAv2",        # 4. 학습 데이터 (컬럼 이름 확인 필요)
    n_train=2000, lam=1.0,                 #    lam=0.0 → 일반 DPO (ablation)
)
if QUICK_TEST:
    cfg = cfg.quick()
print(cfg)
''')

RUN = code('''
from google.colab import drive
drive.mount("/content/drive")

from bts.runtime import Run
from bts.monitor import show_status
from bts import plots
plots.paper_style()

run = Run(cfg.run_name)   # Drive: MyDrive/BTS-VLM/runs/<run_name>/
print(run)
show_status(run)          # 이전 세션의 마지막 진행 상태 (있다면)
''')

LOAD = code('''
import torch
from bts import load_model
model, processor = load_model(cfg.model_id, dtype=torch.bfloat16)   # A100: bf16, 양자화 없음
print(torch.cuda.get_device_name(0), "| dtype", model.dtype,
      f"| GPU mem {torch.cuda.memory_allocated()/1e9:.1f} GB")
pipe = Pipeline(cfg, model, processor, run)
''')

STATUS = code('''
# 📊 언제든 실행: Drive에 저장된 마지막 진행 상태 + 완료 단계 확인
show_status(run); print(run)
''')

COMMON = [RESUME_NOTE, SETUP, CONFIG, RUN, LOAD]

notebooks = {}

# ================================================================== 00 all-in-one
name = "00_run_all.ipynb"
notebooks[name] = [
    md(f"""
# 00. BTS — 전체 실험 한 번에 실행
{badge(name)}

**런타임 > 모두 실행 (Ctrl+F9)** 한 번이면 아래 6단계가 순서대로 진행됩니다. 모델은 한 번만 로드합니다.

| 단계 | 내용 | 논문 산출물 |
|---|---|---|
| 1. 진단 | BTS score 예시, 캡션 길이별 추이, POPE AUROC | Figure 2, Figure 3, Table 2 |
| 2. 디코딩 | TGSC 정성 비교, τ sweep (기본 모델) | Figure 4, Figure 5, Table 5 |
| 3. 평가 (base) | POPE 3 split × greedy / TGSC | – |
| 4. 학습 | 데이터 캐시 → blind 선호 쌍 → PAPO (LoRA) | Figure A1, Table A1 |
| 5. 평가 (PAPO) | POPE 3 split × greedy / TGSC | – |
| 6. 최종 표 | 본 결과·ablation 표, ablation 그림 | Table 3, Table 4, Figure 6 |

**권장 순서**
1. `QUICK_TEST = True`로 **모두 실행**해서 오류 없이 끝까지 가는지 확인합니다 (별도 폴더 `*_quick`).
2. 설정 셀에서 `QUICK_TEST = False`로 바꾸고 다시 **모두 실행**합니다 → 본 실험.

진행 상황은 각 셀 안의 📊 패널(현재 단계, 진행률, 시작 시각, 종료 예정 시각)로 볼 수 있습니다.
"""),
    *COMMON,
    md("## 1. 진단 — BTS score가 환각을 예측하는가"),
    code("pipe.diagnosis()"),
    md("## 2. 디코딩 — TGSC 정성 비교와 τ 선택"),
    code("pipe.decoding()"),
    md("## 3. 평가 — 기본 모델 (POPE)"),
    code("base_rows = pipe.evaluate('base')"),
    md("## 4. 학습 — PAPO (자동 체크포인트, 끊기면 이어서)"),
    code("pipe.train()"),
    md("## 5. 평가 — PAPO 모델 (POPE)"),
    code("papo_rows = pipe.evaluate('papo')"),
    md("## 6. 최종 표·그림 저장 → GitHub 업로드"),
    code("pipe.final_tables()"),
    md("""
### 🎉 완료
- 그림·표: GitHub `results/<run_name>/figures`, `tables` (논문 `paper/latex/main.tex`가 자동으로 불러옴)
- 로컬 PC에서 `git pull` 후 LaTeX을 다시 컴파일하면 논문에 반영됩니다.
"""),
    STATUS,
]

# ================================================================== 01-04 single stages
single = {
    "01_diagnosis_bts_score.ipynb": ("01. Diagnosis — BTS score",
        "BTS score 예시, 캡션 길이별 추이, POPE AUROC → Figure 2, Figure 3, Table 2",
        [code("pipe.diagnosis()")]),
    "02_training_papo.ipynb": ("02. Training — PAPO",
        "데이터 캐시 → blind 선호 쌍 → PAPO (LoRA, 자동 체크포인트) → Figure A1, Table A1",
        [code("pipe.train()")]),
    "03_decoding_tgsc.ipynb": ("03. Decoding — TGSC",
        "TGSC 정성 비교, τ sweep → Figure 4, Figure 5, Table 5",
        [code("pipe.decoding()")]),
    "04_evaluation_pope.ipynb": ("04. Evaluation — POPE ablation",
        "base / PAPO × greedy / TGSC → Table 3, Table 4, Figure 6 (03의 τ, 02의 adapter 사용)",
        [code("pipe.evaluate('base')"), code("pipe.evaluate('papo')"), code("pipe.final_tables()")]),
}
for fname, (title, desc, cells) in single.items():
    notebooks[fname] = [
        md(f"""
# {title}
{badge(fname)}

{desc}

> 전체를 한 번에 돌리려면 [`00_run_all.ipynb`](00_run_all.ipynb)를 쓰세요. 이 노트북은 같은 함수(`bts/pipeline.py`)로
> 한 단계만 실행하며, 설정 셀이 같으면 00과 같은 Drive 폴더를 공유합니다.
"""),
        *COMMON, *cells, STATUS,
    ]

OUT.mkdir(exist_ok=True)
for fname, cells in notebooks.items():
    cells = copy.deepcopy(cells)  # shared cells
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
