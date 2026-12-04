# BTS: Blind Trust Syndrome in Vision-Language Models (VLMs) via Pointwise Mutual Information and Image-Free Contrastive Decoding

[English](README.md) | **한국어**

논문의 코드, 노트북, 샘플 단위 로그입니다.
논문의 모든 표와 그림 수치는 [`results/`](results/)의 로그에서 계산했습니다.

**신민석 (Minseok Shin)** · Horcrux Technologies, 서울

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/skytinstone/BTS-VLM/blob/main/notebooks/00_run_all.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## 개요

VLM은 이미지를 보지 않은 것처럼 답할 때가 있습니다. 이 현상을 *Blind Trust Syndrome(BTS)* 이라고 부릅니다. 이를 측정하기 위해 디코딩의 매 단계마다 같은 모델을 두 번 실행합니다. 한 번은 이미지를 넣고(visual stream), 한 번은 이미지를 빼고(blind stream) 실행합니다.

| 구성 요소 | 하는 일 | 코드 |
|---|---|---|
| **BTS score** | visual과 blind의 다음 토큰 분포 사이의 Jensen–Shannon divergence에, 선택된 토큰에 대한 blind 모델의 확신도를 결합한 점수 | [`bts/score.py`](bts/score.py) |
| **PMI** | log p(token \| image) − log p(token \| no image). 더 단순하지만 논문에서 더 강한 검출 신호로 나타남 | [`bts/decoding.py`](bts/decoding.py) |
| **TGSC** (Trust-Gated Self-Correction) | 이미지를 제거한 스트림과의 contrastive decoding. 게이트(PMI 또는 BTS)가 열린 내용어 토큰에만 적용 | [`bts/decoding.py`](bts/decoding.py) |
| **VCD baseline** | 노이즈를 넣은 이미지와의 contrastive decoding. 같은 greedy 기준선에서 실행 | [`bts/decoding.py`](bts/decoding.py) |
| **PAPO** (Prior-Aware Preference Optimization) | 모델 자신의 blind 답변을 dispreferred로 쓰고, 토큰별로 BTS 가중치를 준 DPO + LoRA | [`bts/papo.py`](bts/papo.py) |

주요 결과 요약:

- **검출.** LLaVA-1.5-7B에서 BTS는 틀린 POPE 답변을 AUROC 0.71–0.77로 검출합니다. PMI가 더 높습니다(0.78–0.81).
- **디코딩.** 이미지를 제거한 contrast는 정확히 PMI re-ranking입니다. LLaVA-1.5-7B에서 adversarial POPE 정확도를 83.58%에서 84.50%로 올립니다(exact McNemar p = 0.004). 반면 노이즈 이미지 contrast는 80.71%로 낮춥니다. PMI 게이트는 always-on 보정과 비교해 yes/no 답변을 하나도 바꾸지 않으면서, 수정하는 응답 수는 70–76% 적습니다.
- **한계.** 어느 방식의 contrast도 긴 캡션의 CHAIR 환각을 줄이지 못했고, PAPO도 POPE 정확도를 높이지 못했습니다.

## 저장소 구조

```
bts/                    라이브러리 코드
  model.py              모델 로딩(bf16 또는 4-bit), visual·blind 입력 생성
  score.py              BTS score (JSD 기반)
  decoding.py           두 스트림 디코딩: greedy, VCD, always-on contrast, TGSC
  papo.py               blind 선호 쌍, BTS 가중 DPO, 이어서 진행되는 LoRA 학습
  pope.py               POPE 로딩, 이어서 진행되는 평가, 지표
  chair.py              COCO val2014 CHAIR 평가
  stats.py              bootstrap 신뢰구간, exact McNemar 검정
  pipeline.py           Config, 단계별 Pipeline, run_suite(전체 모델 연속 실행)
  runtime.py            이어서 진행되는 실행 상태, JSONL 로그, 그림·표 저장
  monitor.py, plots.py  진행 패널, 실행별 그림
notebooks/
  00_run_all.ipynb      모든 실험을 실행하는 단일 진입점 (scripts/로 생성)
scripts/
  build_notebooks.py    노트북 생성 스크립트
results/                논문에 보고한 실행 결과 (아래 참고)
paper/                  원고 LaTeX 소스 (main.tex, references.bib, figures/)
```

## 논문에 사용한 결과

| 실행 폴더 | 모델 | 실험 |
|---|---|---|
| [`results/llava15-7b_v4/`](results/llava15-7b_v4/) | `llava-hf/llava-1.5-7b-hf` (주 모델) | 진단, 게이트 선택, POPE, CHAIR, PAPO (λ = 1, λ = 0) |
| [`results/llava15-13b_v4/`](results/llava15-13b_v4/) | `llava-hf/llava-1.5-13b-hf` | 진단, 게이트 선택, POPE |
| [`results/llava16-mistral7b_v4/`](results/llava16-mistral7b_v4/) | `llava-hf/llava-v1.6-mistral-7b-hf` | 진단, 게이트 선택, POPE |

각 실행 폴더의 구성:

- `logs/*.jsonl`: 질문·캡션마다 한 줄씩, 예측, 정답, 생성 텍스트, 점수, 지연 시간을 기록합니다. 논문의 모든 수치가 이 원자료에서 나옵니다.
- `metrics/*.json`: 각 로그의 집계 지표.
- `tables/*.{csv,md,tex}`: 로그로부터 계산한 표.
- `figures/*.{png,pdf}`: 실행별 진단 그림.
- `manifest.json`, `state.json`: 실행 설정과 완료된 단계.

논문의 각 결과가 있는 위치:

| 논문의 결과 | 파일 |
|---|---|
| 틀린 POPE 답변 검출, LLaVA-1.5-7B (BTS·PMI의 AUROC) | `llava15-7b_v4/tables/diag_auroc.*`, `logs/diag_pope_*.jsonl` |
| LLaVA-1.5-13B, LLaVA-NeXT에서의 검출 | 나머지 두 실행 폴더의 `diag_auroc.*` |
| 생성된 캡션을 따라 변하는 BTS | `llava15-7b_v4/logs/diag_captions.jsonl` |
| POPE 주요 결과, LLaVA-1.5-7B | `llava15-7b_v4/tables/main_pope.*`, `logs/eval_base_*.jsonl` |
| 쌍대 비교 (개선/악화, exact McNemar, bootstrap 구간) | 각 실행 폴더의 `tables/stats_pope.*` |
| LLaVA-1.5-13B, LLaVA-NeXT의 POPE | 나머지 두 실행 폴더의 `main_pope.*`, `stats_pope.*` |
| COCO val2014 이미지 500장의 CHAIR | `llava15-7b_v4/tables/chair.*`, `logs/chair_*.jsonl` |
| PAPO ablation | `llava15-7b_v4/tables/ablation_pope.*`, `logs/eval_papo_*.jsonl` |
| PAPO 학습 곡선 | `llava15-7b_v4/logs/papo_lam*_history.jsonl` |
| PAPO 선호 쌍 예시 | `llava15-7b_v4/tables/pairs_examples.*`, `logs/pairs.jsonl` |
| 게이트·임계값 선택 (검증 문항만 사용) | `tables/dec_tau_sweep.*`, `tables/dec_alpha_gamma.*`, `logs/dec_*.jsonl` |

게이트 임계값 τ와 contrast 강도 α, γ는 test 문항과 겹치지 않는 POPE 문항에서만 선택합니다. [`bts/pipeline.py`](bts/pipeline.py)에서 `n_eval + n_sweep ≤ 3000`을 assert로 확인합니다.

## 실험 재현

실험은 Google Colab의 A100 GPU 1장과 높은 RAM 환경에서, 모델을 양자화 없이 bf16으로 불러와 실행했습니다. 전체 실험은 약 10 A100 시간이 걸립니다.

1. 위의 배지로 [`notebooks/00_run_all.ipynb`](notebooks/00_run_all.ipynb)를 Colab에서 엽니다.
2. **런타임 → 런타임 유형 변경 → A100 GPU, 높은 RAM**을 선택합니다.
3. 모든 셀을 실행합니다. 먼저 `QUICK_TEST = True`로 점검합니다(모델당 수 분, 별도 `*_quick` 폴더에 저장). 문제가 없으면 `False`로 바꿔 본 실험을 실행합니다.

참고:

- **데이터**는 자동으로 내려받습니다. POPE(`lmms-lab/POPE`)와 VQAv2(`lmms-lab/VQAv2`, PAPO 학습 쌍)는 Hugging Face Hub에서, CHAIR용 COCO val2014 주석과 이미지는 cocodataset.org에서 받습니다.
- **실행 상태**는 Google Drive(`MyDrive/BTS-VLM/runs/<run_name>/`)에 저장됩니다. 세션이 끊기면 모든 셀을 다시 실행하세요. 완료된 단계는 건너뛰고, 평가는 샘플 단위로, 학습은 마지막 체크포인트부터 이어서 진행합니다.
- **실험 설정**은 모델별로 [`bts/pipeline.py`](bts/pipeline.py)의 `default_suite()`에 있습니다.
- **더 작은 GPU**에서는 `load_model(..., load_in_4bit=True, dtype=torch.float16)`을 쓰세요. 이 경우 결과가 논문과 조금 다를 수 있습니다.
- **GitHub 결과 업로드**는 Colab에 쓰기 권한이 있는 `GITHUB_TOKEN` secret을 등록한 경우에만 동작합니다. 없으면 결과는 Drive에만 저장되고, 나머지는 똑같이 실행됩니다.
- **언어:** 노트북 설명과 일부 진행 메시지는 한국어입니다. 코드, docstring, 출력물(표, 로그)은 영어입니다.

노트북을 고칠 때는 `scripts/build_notebooks.py`를 수정한 뒤 `python scripts/build_notebooks.py`를 실행하세요.

## 논문 빌드

```bash
cd paper
latexmk -pdf main.tex
```

## 인용

```bibtex
@misc{shin2026bts,
  title  = {{BTS}: Blind Trust Syndrome in Vision-Language Models ({VLMs}) via Pointwise Mutual Information and Image-Free Contrastive Decoding},
  author = {Shin, Minseok},
  year   = {2026},
  note   = {Manuscript under review},
  url    = {https://github.com/skytinstone/BTS-VLM}
}
```

## 라이선스

코드는 [MIT License](LICENSE)로 공개합니다. POPE, VQAv2, COCO와 LLaVA 모델 가중치에는 각각의 라이선스가 적용됩니다.
