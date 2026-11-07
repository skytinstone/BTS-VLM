"""Generate notebooks/00_run_all.ipynb (the single entry point). Run: python scripts/build_notebooks.py

The notebook runs a *suite* of models with bts.pipeline.run_suite; every stage is resumable.
"""
import copy
import json
from pathlib import Path

REPO = "skytinstone/BTS-VLM"
OUT = Path(__file__).resolve().parent.parent / "notebooks"
NAME = "00_run_all.ipynb"


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n")}


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": src.strip("\n")}


BADGE = (f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
         f"(https://colab.research.google.com/github/{REPO}/blob/main/notebooks/{NAME})")

cells = [
    md(f"""
# BTS — 전체 실험 (여러 모델 연속 실행)
{BADGE}

**런타임 > 모두 실행 (Ctrl+F9)** 한 번으로, 아래 모델들을 차례로 실험합니다. 모델마다 별도 폴더에 저장되고,
세션이 끊겨도 다시 **모두 실행**하면 끊긴 지점부터 이어집니다.

| 모델 | 실험 범위 |
|---|---|
| LLaVA-1.5-7B (주 모델) | 진단 · τ/α/γ 선택 · POPE 6개 방법 · CHAIR · PAPO · λ=0 ablation |
| LLaVA-1.5-13B | 진단 · 선택 · POPE (Greedy/VCD/TGSC) · CHAIR · PAPO |
| LLaVA-NeXT-Mistral-7B | 진단 · 선택 · POPE (Greedy/VCD/TGSC) · CHAIR · PAPO |

- POPE: split당 **2,700 test 문항** (+300 val 문항은 τ/α/γ 선택에만 사용, 겹치지 않음)
- CHAIR: COCO val2014 **500장**, 최대 512 토큰
- PAPO: VQAv2 **5,000** 샘플
- 통계: 95% bootstrap CI, Greedy 대비 exact McNemar 검정

**권장 순서:** ① `QUICK_TEST = True`로 모두 실행 (모델당 수 분, 별도 폴더 `*_quick`) → ② 문제 없으면 `False`로 본 실험.
"""),
    md("""
> 🔁 **세션이 끊겼다면:** 런타임을 다시 연결하고 **런타임 > 모두 실행** 하세요. 완료된 단계·모델은 건너뜁니다.
> 결과(그림·표·지표·로그)는 단계가 끝날 때마다 GitHub `results/<run_name>/`에 자동 업로드됩니다.
"""),
    code(f'''
# ▶ 런타임 > 런타임 유형 변경 > A100 GPU + 높은 RAM
# 🔑 Secrets에 GITHUB_TOKEN 또는 GH_TOKEN 추가 (이 레포에 Contents: Read and write)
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
print("✅ setup done |", "자동 업로드 ON" if _tok else "⚠️ 토큰 없음 → 자동 업로드 OFF")
'''),
    code('''
# ⚙️ 실험 설정
QUICK_TEST = True   # ★ 처음엔 True (모델당 수 분, 별도 폴더 *_quick) → 문제 없으면 False로 본 실험

from bts.pipeline import Config, run_suite
SUITE = [
    # 주 모델: 모든 방법 + λ=0 ablation
    Config(run_name="llava15-7b_v3", model_id="llava-hf/llava-1.5-7b-hf", ablation_lams=(0.0,)),
    # 규모 확장 (13B)
    Config(run_name="llava15-13b_v3", model_id="llava-hf/llava-1.5-13b-hf",
           base_modes=("greedy", "vcd", "tgsc"), batch_size=16, chair_batch_size=8),
    # 다른 LLM·해상도 (LLaVA-NeXT, Mistral-7B, 고해상도 → 배치 축소)
    Config(run_name="llava16-mistral7b_v3", model_id="llava-hf/llava-v1.6-mistral-7b-hf",
           base_modes=("greedy", "vcd", "tgsc"), batch_size=8, chair_batch_size=4),
]
for c in SUITE:
    print(f"{c.run_name:24s} {c.model_id:40s} POPE {c.n_eval}/split · CHAIR {c.chair_n} · PAPO {c.n_train}")
'''),
    code('''
from google.colab import drive
drive.mount("/content/drive")

from bts.runtime import Run
from bts.monitor import show_status
from bts import plots
plots.paper_style()
for c in SUITE:   # 이전 세션의 진행 상태 (있다면)
    name = c.run_name + ("_quick" if QUICK_TEST else "")
    if (Run(name).dir / "status.json").exists():
        show_status(Run(name))
'''),
    md("## ▶ 실행 — 모델을 하나씩 순서대로 (📊 패널에 현재 단계·진행률·종료 예정 시각 표시)"),
    code('''
# 점검(QUICK_TEST=True) → 오류 없이 끝나면 곧바로 본 실험 → 끝나면 런타임 반납.
# 브라우저를 닫거나 컴퓨터를 꺼도 됩니다 (Colab Pro+ 백그라운드 실행).
QUICK_THEN_FULL = True   # True: 점검 통과 시 본 실험까지 자동 진행
AUTO_SHUTDOWN = True     # 끝나거나 오류로 멈추면 런타임 반납 → 컴퓨팅 단위 낭비 방지
                         # (결과·오류 내용은 Drive와 GitHub results/<run_name>/에 저장됨)
import traceback
ok = False
try:
    if QUICK_TEST:
        print("🧪 점검 실행 시작"); run_suite(SUITE, quick=True); print("✅ 점검 통과")
    if (not QUICK_TEST) or QUICK_THEN_FULL:
        print("🚀 본 실험 시작"); done = run_suite(SUITE, quick=False); print("✅ 본 실험 완료:", done)
    ok = True
except BaseException:
    traceback.print_exc()
    print("❌ 중단됨 — 진행분은 저장되어 있습니다. 오류 내용: GitHub results/<run_name>/logs/error.txt")
finally:
    if AUTO_SHUTDOWN and (ok or not QUICK_TEST or QUICK_THEN_FULL):
        print("🔌 런타임 반납")
        from google.colab import runtime
        runtime.unassign()
'''),
    md("## 결과 요약 (Drive에서 바로 읽기 — 언제든 실행 가능)"),
    code('''
from IPython.display import Markdown, display
for c in SUITE:
    run = Run(c.run_name + ("_quick" if QUICK_TEST else ""))
    display(Markdown(f"### {run.name}"))
    for t in ("main_pope", "chair", "diag_auroc"):
        p = run.dir / "tables" / f"{t}.md"
        if p.exists():
            display(Markdown(f"**{t}**\\n\\n" + p.read_text()))
'''),
]

OUT.mkdir(exist_ok=True)
for old in OUT.glob("0[1-4]_*.ipynb"):   # single entry point only
    old.unlink()
cells = copy.deepcopy(cells)
for c in cells:  # nbformat expects list-of-lines
    c["source"] = [l + "\n" for l in c["source"].split("\n")]
    c["source"][-1] = c["source"][-1].rstrip("\n")
nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 0,
      "metadata": {"accelerator": "GPU",
                   "colab": {"provenance": [], "gpuType": "A100", "machine_shape": "hm"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}}}
(OUT / NAME).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", NAME)
