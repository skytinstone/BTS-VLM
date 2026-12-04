![IEEE TMM submission: Blind Trust Syndrome](docs/figures/banner.svg)

[English](README.md) | **한국어**

# BTS: Blind Trust Syndrome in Vision-Language Models (VLMs) via Pointwise Mutual Information and Image-Free Contrastive Decoding

**IEEE Transactions on Multimedia 투고 논문의 코드와 샘플 단위 로그 (공개, 심사 중)**

> 프리프린트는 arXiv([2611.38980](https://arxiv.org/abs/2611.38980))에 공개되어 있습니다. 논문의 모든 표와 그림 수치는
> [`results/`](results/)의 로그에서 계산했습니다. 저자: **신민석 (Minseok Shin)**, Horcrux Technologies, 서울.

[![arXiv](https://img.shields.io/badge/arXiv-2611.38980-b31b1b.svg)](https://arxiv.org/abs/2611.38980)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/skytinstone/BTS-VLM/blob/main/notebooks/00_run_all.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Dashboard: IEEE TMM 심사 진행 현황

저널은 정해진 심사 일정을 공개하지 않으므로, 이후 단계는 진행되는 대로 날짜를 적습니다.
출처: IEEE 투고 포털 (2026-12-04 확인).

| 완료 | 항목 | 날짜 | 비고 |
|:---:|---|---|---|
| ✅ | **arXiv 프리프린트 공개** | **2026-11-28** | [arXiv:2611.38980](https://arxiv.org/abs/2611.38980) v1, cs.LG (교차 등록 cs.CV, cs.CL), DOI [10.48550/arXiv.2611.38980](https://doi.org/10.48550/arXiv.2611.38980) |
| ✅ | **IEEE TMM 제출** | **2026-11-29** | Regular Paper, Manuscript ID MM-033265 |
| ✅ | 심사용 저장소 정리 | 2026-12-04 | README, 라이선스, 논문에 쓰인 결과만 유지 |
| ⬜ | 편집부 1차 검토 | 미공지 | |
| ⬜ | 피어 리뷰 | 미공지 | |
| ⬜ | **1차 판정** | 미공지 | |
| ⬜ | 수정본 제출과 리뷰어 답변 | 미공지 | 요청 시 |
| ⬜ | **최종 판정** | 미공지 | |

✅ 완료 · ⬜ 남음 (진행되는 대로 갱신)

형식: 제출한 원고는 IEEE 저널 템플릿을 사용했습니다. [`paper/`](paper/)의 LaTeX 소스는 프리프린트 레이아웃의 arXiv 버전입니다.

## 연구 개요

VLM은 이미지를 보지 않은 것처럼 답할 때가 있습니다. 이 현상을 *Blind Trust Syndrome(BTS)* 이라고 부릅니다. 이를 측정하기 위해 디코딩의 매 단계마다 같은 모델을 두 번 실행합니다. 한 번은 이미지를 넣고(visual stream), 한 번은 이미지를 빼고(blind stream) 실행합니다.

| 구성 요소 | 하는 일 | 코드 |
|---|---|---|
| **BTS score** | visual과 blind의 다음 토큰 분포 사이의 Jensen–Shannon divergence에, 선택된 토큰에 대한 blind 모델의 확신도를 결합한 점수 | [`bts/score.py`](bts/score.py) |
| **PMI** | log p(token \| image) − log p(token \| no image). 더 단순하지만 논문에서 더 강한 검출 신호로 나타남 | [`bts/decoding.py`](bts/decoding.py) |
| **TGSC** (Trust-Gated Self-Correction) | 이미지를 제거한 스트림과의 contrastive decoding. 게이트(PMI 또는 BTS)가 열린 내용어 토큰에만 적용 | [`bts/decoding.py`](bts/decoding.py) |
| **VCD baseline** | 노이즈를 넣은 이미지와의 contrastive decoding. 같은 greedy 기준선에서 실행 | [`bts/decoding.py`](bts/decoding.py) |
| **PAPO** (Prior-Aware Preference Optimization) | 모델 자신의 blind 답변을 dispreferred로 쓰고, 토큰별로 BTS 가중치를 준 DPO + LoRA | [`bts/papo.py`](bts/papo.py) |

## 논문의 주장

| # | 주장 | 근거 |
|---|---|---|
| 1 | **맹신(blind trust)은 측정할 수 있고, 오답을 예측한다.** 이미지가 있을 때와 없을 때 모델의 다음 토큰 분포를 비교하면 틀린 답을 찾아낼 수 있다. | LLaVA-1.5-7B에서 BTS score는 틀린 POPE 답변을 AUROC 0.71–0.77로 검출한다. PMI는 모든 split에서 더 높은 0.78–0.81이다. |
| 2 | **이미지를 제거한 contrastive decoding은 정확히 PMI re-ranking이다.** | contrast가 토큰을 바꾸는 정확한 조건을 유도하고, 이미지 없는 분포가 두 답에 집중될 때 임계값 0의 PMI 게이트가 답변 변경을 하나도 잃지 않음을 증명한다. |
| 3 | **게이트를 쓰면 효과는 그대로이고, 수정하는 출력은 훨씬 적다.** | POPE test 7,200문항에서 게이트 디코더는 always-on 보정과 비교해 yes/no 답을 하나도 바꾸지 않으면서, 수정한 응답은 70–76% 적다. |
| 4 | **이미지에 노이즈를 넣기보다 이미지를 제거하는 contrast가 낫다.** | 같은 greedy 기준선에서 LLaVA-1.5-7B의 adversarial POPE 정확도는 이미지 제거 contrast로 83.58% → 84.50%로 오르지만(exact McNemar p = 0.004), 노이즈 이미지 contrast(VCD)로는 80.71%로 떨어진다. |
| 5 | **효과는 일관되지만 작고, 캡션으로는 이어지지 않는다.** | 이미지 제거 contrast는 9개 모델–split 쌍 모두에서 greedy 이상이며, Bonferroni 보정 후 4개에서 유의하게 높다. 긴 캡션의 CHAIR 환각은 줄이지 못했고, PAPO 학습도 도움이 되지 않았다. |

## 주요 그림

**오답 검출 (LLaVA-1.5-7B, POPE, split당 1,000문항).** 왼쪽 세 패널: 답변 토큰에서 PMI와 BTS의 ROC 곡선이며,
모든 split에서 PMI가 더 높습니다. 오른쪽: adversarial split에서 정답과 오답의 BTS 분포입니다.

![detection of wrong POPE answers](docs/figures/detection.png)

<table><tr>
<td width="50%" valign="top">

**어떤 답이 바뀌는가 (LLaVA-1.5-7B, split당 2,400문항).** greedy 디코딩과 비교해, 이미지 제거 contrast는
split당 28–54개의 답을 양방향으로 고르게 바꿉니다. 노이즈 이미지 contrast는 108–173개를 바꾸고 대부분이
"no"에서 "yes"로 바뀌어 false positive가 늘어납니다.

![answers flipped relative to greedy decoding](docs/figures/flips.png)

</td>
<td width="50%" valign="top">

**캡션이 길어질수록 커지는 맹신 (COCO 캡션 50개).** 내용어 토큰의 평균 BTS가 0.34(토큰 0–24)에서
0.46(25–49), 0.52(50 이후)로 오릅니다. 생성이 길어질수록 모델이 언어 사전지식을 더 따른다는 뜻입니다.
막대: 95% bootstrap 구간.

![mean BTS by position in a caption](docs/figures/caption_bts.png)

</td>
</tr></table>

모든 그림의 PDF는 [`paper/figures/`](paper/figures/)에 있고, [`results/`](results/)의 로그로부터 계산했습니다.

## 이 연구의 장점

| 장점 | 의미 |
|---|---|
| **학습 불필요, 추가 모델 불필요** | 같은 VLM을 이미지 없이 한 번 더 실행할 뿐이다. 보조 네트워크, 외부 검출기, 파인튜닝이 필요 없다. |
| **튜닝이 아닌 이론** | 답변 변경 조건과 무손실 게이트 증명으로, 하이퍼파라미터 탐색에만 기대지 않고 보정이 언제·왜 답을 바꾸는지 설명한다. |
| **정답으로 검증한 진단** | 진단 신호를 POPE 정답과 답변 단위로 비교하고, bootstrap 구간과 답변 극성별 분석까지 제시한다. |
| **통제된 쌍대 비교** | 모든 방법을 같은 문항과 같은 greedy 기준선에서 실행하고, 샘플 단위 exact McNemar 검정으로 비교한다. 세 모델(LLaVA-1.5-7B, LLaVA-1.5-13B, LLaVA-NeXT-Mistral-7B)에서 확인했다. |
| **선택적 보정** | PMI 게이트가 필요한 내용어 토큰에만 보정을 적용하므로, 수정되는 응답이 훨씬 적다. |
| **한계까지 정직하게 보고** | 캡션과 PAPO의 부정적 결과, 그리고 보고되는 성능 향상이 디코딩 기준선에 따라 달라진다는 점까지 보고한다. |
| **완전 공개** | 코드, 원클릭 Colab 노트북, 표와 그림의 근거가 되는 샘플 단위 로그를 모두 공개한다. |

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

## 라이선스

코드는 [MIT License](LICENSE)로 공개합니다. POPE, VQAv2, COCO와 LLaVA 모델 가중치에는 각각의 라이선스가 적용됩니다.
