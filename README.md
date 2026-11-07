# BTS: Treating Blind Trust Syndrome in Language Priors Towards Hallucination-Free Vision-Language Models

> VLM의 언어 사전지식 맹신 증후군(BTS) 진단 및 치료를 통한 시각적 환각 완화: 학습과 디코딩을 결합한 자가 교정 프레임워크

**Status:** 🚧 research in progress (paper draft v0.1)

## Idea

VLM은 생성이 진행될수록 이미지를 덜 보고 **언어 사전지식(language prior)을 맹신**합니다. 이 현상을 *Blind Trust Syndrome (BTS)*이라고 부르고, **진단 → 학습 치료 → 디코딩 치료**를 하나의 신호로 연결합니다.

| 단계 | 구성 요소 | 핵심 |
|---|---|---|
| 진단 | **BTS score** | 이미지가 있을 때와 없을 때(blind)의 다음 토큰 분포 비교 |
| 학습 | **PAPO** (Prior-Aware Preference Optimization) | blind response를 dispreferred로 쓰고, BTS로 토큰별 가중치를 준 DPO + LoRA (bf16) |
| 디코딩 | **TGSC** (Trust-Gated Self-Correction) | BTS > τ일 때만 contrastive 보정 |

## Notebooks (Google Colab)

**실행 환경:** Colab **A100 + 높은 RAM**, 모델은 bf16(양자화 없음)으로 로드합니다. 더 작은 GPU에서는 `load_model(..., load_in_4bit=True, dtype=torch.float16)`을 쓰세요.

| # | Notebook | 내용 | GPU |
|---|---|---|---|
| 01 | [Diagnosis](notebooks/01_diagnosis_bts_score.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/skytinstone/BTS-VLM/blob/main/notebooks/01_diagnosis_bts_score.ipynb) | 토큰별 BTS 시각화, POPE AUROC | A100 |
| 02 | [Training (PAPO)](notebooks/02_training_papo.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/skytinstone/BTS-VLM/blob/main/notebooks/02_training_papo.ipynb) | blind 선호 쌍 생성, LoRA(bf16) 학습 | A100 |
| 03 | [Decoding (TGSC)](notebooks/03_decoding_tgsc.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/skytinstone/BTS-VLM/blob/main/notebooks/03_decoding_tgsc.ipynb) | greedy / always / tgsc 비교, τ 민감도 | A100 |
| 04 | [Evaluation](notebooks/04_evaluation_pope.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/skytinstone/BTS-VLM/blob/main/notebooks/04_evaluation_pope.ipynb) | 학습 × 디코딩 ablation (POPE 3 split) | A100 |

**비공개 레포에서 Colab 실행하기:** Colab 왼쪽의 🔑 Secrets에 `GITHUB_TOKEN`(repo 읽기 권한이 있는 fine-grained PAT)을 추가하세요. 첫 셀이 이 토큰으로 레포를 clone합니다. 학습 결과(LoRA adapter)는 Google Drive의 `MyDrive/BTS-VLM/`에 저장됩니다.

## Repository layout

```
bts/
  model.py      # LLaVA-1.5 로딩(bf16 / 4-bit 선택), 시각/blind 입력 생성
  score.py      # BTS score (JSD 기반)
  decoding.py   # 시각+blind 두 스트림 디코딩, TGSC
  papo.py       # blind 선호 쌍 생성, BTS 가중 DPO 손실, LoRA 학습
  pope.py       # POPE 로딩, 평가 지표
notebooks/      # Colab 노트북 (scripts/build_notebooks.py로 생성)
paper/          # 초록, 기여점, 관련 연구 비교표 초안
```

노트북을 고칠 때는 `scripts/build_notebooks.py`를 수정한 뒤 `python scripts/build_notebooks.py`를 실행하거나, Colab에서 직접 수정해 커밋하세요.

## Paper drafts
- [Abstract](paper/01_abstract.md)
- [Contributions](paper/02_contributions.md)
- [Related work comparison](paper/03_related_work_table.md)
