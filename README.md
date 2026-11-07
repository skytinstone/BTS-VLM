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
| **00** | **[전체 실행 (추천)](notebooks/00_run_all.ipynb)** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/skytinstone/BTS-VLM/blob/main/notebooks/00_run_all.ipynb) | **진단 → 디코딩 → 평가 → 학습 → 평가 → 최종 표, 노트북 하나로** | A100 |
| 01 | [Diagnosis](notebooks/01_diagnosis_bts_score.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/skytinstone/BTS-VLM/blob/main/notebooks/01_diagnosis_bts_score.ipynb) | 토큰별 BTS 시각화, POPE AUROC | A100 |
| 02 | [Training (PAPO)](notebooks/02_training_papo.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/skytinstone/BTS-VLM/blob/main/notebooks/02_training_papo.ipynb) | blind 선호 쌍 생성, LoRA(bf16) 학습 | A100 |
| 03 | [Decoding (TGSC)](notebooks/03_decoding_tgsc.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/skytinstone/BTS-VLM/blob/main/notebooks/03_decoding_tgsc.ipynb) | greedy / always / tgsc 비교, τ 민감도 | A100 |
| 04 | [Evaluation](notebooks/04_evaluation_pope.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/skytinstone/BTS-VLM/blob/main/notebooks/04_evaluation_pope.ipynb) | 학습 × 디코딩 ablation (POPE 3 split) | A100 |

**준비:** Colab 왼쪽 🔑 Secrets에 `GITHUB_TOKEN`을 추가하세요. 이 레포에 대해 **Contents: Read and write** 권한이 있는 fine-grained PAT여야 합니다. 비공개 레포 clone과 결과 자동 업로드에 모두 쓰입니다.

## 실행 중 모니터링 · 이어서 진행 · 자동 업로드

| 기능 | 동작 |
|---|---|
| 📊 **모니터링** | 실행 중인 셀 안에 전체 단계(✅/⏳/⬜), 현재 단계, 진행률 바, 시작 시각, 경과/남은 시간, **종료 예정 시각(KST)**, 처리 속도, loss 같은 최근 지표, GPU 메모리, 최근 이벤트가 실시간으로 표시됩니다. |
| 🔁 **이어서 진행** | 모든 상태는 Drive `MyDrive/BTS-VLM/runs/<RUN_NAME>/`에 저장됩니다. 세션이 끊기면 같은 `RUN_NAME`으로 **모두 실행**하면 됩니다. 완료된 단계는 건너뛰고, 평가는 샘플 단위로, 학습은 마지막 체크포인트(기본 25 optimizer step마다)부터 이어서 진행합니다. |
| ☁️ **자동 업로드** | 단계가 끝날 때마다, 그리고 긴 단계는 30분마다 그림·표·지표·로그를 GitHub `results/<RUN_NAME>/`에 커밋·푸시합니다. 체크포인트와 adapter처럼 큰 파일은 Drive에만 둡니다. |
| 🖼 **논문용 산출물** | 그림은 PNG(300dpi)와 PDF, 표는 CSV/LaTeX/Markdown으로 저장됩니다. 논문 위치는 [paper/04_experiments_tbd.md](paper/04_experiments_tbd.md)와 `manifest.json`에 매핑되어 있습니다. |

```
Drive: MyDrive/BTS-VLM/runs/<RUN_NAME>/          GitHub: results/<RUN_NAME>/
  state.json  status.json  manifest.json   ──▶    (같음)
  figures/ tables/ metrics/ logs/          ──▶    (같음)
  ckpt/ cache/ adapter_*/                         ✗ (Drive 전용)
```

## Repository layout

```
bts/
  model.py      # LLaVA-1.5 로딩(bf16 / 4-bit 선택), 시각/blind 입력 생성
  score.py      # BTS score (JSD 기반)
  decoding.py   # 시각+blind 두 스트림 디코딩, TGSC
  papo.py       # 데이터 캐시, blind 선호 쌍, BTS 가중 DPO, 체크포인트·이어서 학습
  pipeline.py   # 전체 실험 단계(Config, Pipeline.run_all) — 모든 노트북이 공유
  pope.py       # POPE 로딩, 이어서 진행되는 평가, 지표
  runtime.py    # Run(Drive 상태), JsonlLog, resumable_map, 그림·표 저장, Git 자동 동기화
  monitor.py    # 실시간 진행 패널, show_status
  plots.py      # 논문용 그림
notebooks/      # Colab 노트북 (scripts/build_notebooks.py로 생성)
paper/          # 초록, 기여점, 관련 연구 비교표, 실험·그림 TBD 슬롯
results/        # 노트북이 자동 업로드하는 결과
```

노트북을 고칠 때는 `scripts/build_notebooks.py`를 수정한 뒤 `python scripts/build_notebooks.py`를 실행하세요.

## Paper (LaTeX)

[paper/latex/main.tex](paper/latex/main.tex)는 NeurIPS 스타일("Attention Is All You Need"와 같은 Times 글꼴, 제목 위아래 굵은/얇은 선, 들여쓴 초록)의 논문 초안입니다.

- 기본은 2단 레이아웃이고, `main.tex`의 `\onecolfalse`를 `\onecoltrue`로 바꾸면 1단 NeurIPS 레이아웃이 됩니다.
- 그림과 표는 `results/<RUN_NAME>/`에서 자동으로 불러옵니다(`
esfig`, `
estab`). 아직 결과가 없으면 빨간 [TBD] 상자가 표시됩니다.
- 빨간 `[TBD: ...]`는 실험 후 채울 부분입니다. `tsdraftfalse`로 한 번에 숨길 수 있습니다.
- 빌드: `cd paper/latex && latexmk -pdf main.tex`, 또는 Overleaf에 업로드합니다.
- `references.bib`는 기억에 의존해 작성했으므로, 투고 전에 저자·학회·연도를 검증해야 합니다.

## Paper drafts (Markdown)
- [Abstract](paper/01_abstract.md)
- [Contributions](paper/02_contributions.md)
- [Related work comparison](paper/03_related_work_table.md)
- [Experiments & figures (TBD slots)](paper/04_experiments_tbd.md)
