# Experiments & Figures — TBD Slots (Draft v0.1)

> 노트북을 실행하면 그림·표가 `results/llava15-7b_v2/` 아래에 **자동으로 저장되고 GitHub에 업로드**됩니다.
> 아래 이미지 링크는 업로드 전에는 깨져 보이고, 업로드 후 GitHub에서 바로 보입니다.
> `[TBD]` 표시는 결과를 보고 작성자가 채울 부분입니다. 각 그림의 PDF 버전(`.pdf`)은 LaTeX에 바로 넣을 수 있고, 표는 `.tex`/`.csv`/`.md`로 저장됩니다.

## 그림·표 인벤토리

| 논문 위치 | 파일 (`results/<run>/…`) | 생성 노트북 | 상태 |
|---|---|---|---|
| Figure 1 (Teaser / Overview) | 직접 제작 (Figma 등) | – | **[TBD]** |
| Figure 2 | `figures/diag_token_bts.{png,pdf}` | 01 | [TBD] |
| Figure 3(a) | `figures/diag_bts_hist.{png,pdf}` | 01 | [TBD] |
| Figure 3(b) | `figures/diag_bts_over_length.{png,pdf}` | 01 | [TBD] |
| Figure 3(c) | `figures/diag_bts_roc.{png,pdf}` | 01 | [TBD] |
| Figure 4 | `figures/dec_tau_sensitivity.{png,pdf}` | 03 | [TBD] |
| Figure 5 | `figures/dec_qualitative_{0,1,2}.{png,pdf}` | 03 | [TBD] |
| Figure 6 | `figures/ablation_bars.{png,pdf}` | 04 | [TBD] |
| Figure A1 | `figures/train_curves_papo_lam1p0.{png,pdf}` | 02 | [TBD] |
| Table 1 | `paper/03_related_work_table.md` | – | 초안 완료 |
| Table 2 | `tables/diag_auroc.{csv,tex,md}` | 01 | [TBD] |
| Table 3 | `tables/main_pope.{csv,tex,md}` | 04 | [TBD] |
| Table 4 | `tables/ablation_pope.{csv,tex,md}` | 04 | [TBD] |
| Table 5 | `tables/dec_tau_sweep.{csv,tex,md}` | 03 | [TBD] |
| Table A1 | `tables/pairs_examples.{csv,tex,md}` | 02 | [TBD] |

전체 목록과 캡션 초안은 실행 후 `results/<run>/manifest.json`에도 기록됩니다.

---

## 1. Introduction

**Figure 1 (Teaser).** **[TBD]** 같은 이미지에서 baseline이 이미지에 없는 객체를 말하는 예시와, BTS score가 그 토큰에서 치솟고 TGSC가 이를 교정하는 모습을 한 장에 담기. → Figure 5의 정성 예시 중 가장 극적인 것을 골라 재구성.

---

## 3. Diagnosing Blind Trust Syndrome

### 3.1 BTS score

![Figure 2](../results/llava15-7b_v2/figures/diag_token_bts.png)

**Figure 2.** Per-token BTS score on a COCO caption. **[TBD]** 환각 토큰 위치에 표시를 추가할지 결정.

> **[TBD] 서술:** 환각된 객체 토큰(예: "____")에서 BTS score가 ___로 높게 나타나고, 실제 존재하는 객체 토큰은 ___ 수준이다.

### 3.2 BTS predicts hallucination

| ![](../results/llava15-7b_v2/figures/diag_bts_hist.png) | ![](../results/llava15-7b_v2/figures/diag_bts_over_length.png) | ![](../results/llava15-7b_v2/figures/diag_bts_roc.png) |
|:-:|:-:|:-:|
| (a) BTS distribution | (b) BTS vs. length | (c) ROC |

**Figure 3.** **[TBD]**

**Table 2.** AUROC of BTS-based hallucination detection → `results/llava15-7b_v2/tables/diag_auroc.md`

> **[TBD] 서술:** BTS score는 POPE adversarial에서 AUROC ___로 환각 답변을 구분하며, 생성 길이가 길어질수록 평균 BTS가 ___ 증가한다 (blind trust의 누적).

---

## 5. Experiments

### 5.1 Setup
- **Model:** LLaVA-1.5-7B (bf16) **[TBD: 13B 추가 여부]**
- **Training data:** **[TBD]** (VQAv2 subset, N = ___), LoRA r=16, α=32, lr 5e-5, β=0.1, λ=1.0, 1 epoch
- **Decoding:** α=1.0, β_plaus=0.1, τ = **[TBD: 03에서 선택된 값]**
- **Benchmarks:** POPE (random / popular / adversarial, N = ___ per split) **[TBD: CHAIR, AMBER, HallusionBench]**
- **Hardware:** Google Colab A100

### 5.2 Main results

**Table 3.** POPE results → `results/llava15-7b_v2/tables/main_pope.md`

> **[TBD] 서술:** BTS (full)는 baseline 대비 adversarial F1을 ___p 향상시키며, 이는 VCD / OPERA 대비 ___.
> **[TBD] 베이스라인 수치:** VCD, OPERA, POVID, RLHF-V는 원 논문 수치를 인용할지 재현할지 결정.

### 5.3 Ablation: training × decoding

![Figure 6](../results/llava15-7b_v2/figures/ablation_bars.png)

**Figure 6.** Complementarity of PAPO and TGSC. **[TBD]**

**Table 4.** → `results/llava15-7b_v2/tables/ablation_pope.md`

> **[TBD] 서술:** PAPO만 / TGSC만 적용 시 각각 ___ / ___ 향상, 둘을 함께 쓰면 ___로 가장 높다. → 두 단계가 보완적.
> **[TBD] 추가 ablation:** λ=0 (BTS 가중치 없음) vs λ=1.0

### 5.4 Gate threshold and efficiency

![Figure 4](../results/llava15-7b_v2/figures/dec_tau_sensitivity.png)

**Figure 4.** Sensitivity to τ. **[TBD]**

**Table 5.** → `results/llava15-7b_v2/tables/dec_tau_sweep.md`

> **[TBD] 서술:** τ=___에서 전체 토큰의 ___%만 보정하면서도 always-on 보정과 같거나 더 높은 F1을 얻고, 지연 시간은 ___ms → ___ms.

### 5.5 Qualitative results

![Figure 5](../results/llava15-7b_v2/figures/dec_qualitative_0.png)

**Figure 5.** **[TBD]** 3개 예시 중 1~2개 선택.

---

## Appendix

**Figure A1.** PAPO training curves → `results/llava15-7b_v2/figures/train_curves_papo_lam1p0.png` **[TBD]**

**Table A1.** Preference pair examples → `results/llava15-7b_v2/tables/pairs_examples.md` **[TBD]**
