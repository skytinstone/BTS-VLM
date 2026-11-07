# Contributions (Draft v0.1)

In summary, our contributions are as follows:

1. **Diagnosis: Blind Trust Syndrome.**
   We formalize *Blind Trust Syndrome (BTS)*, the tendency of VLMs to over-trust language priors at the expense of visual evidence during generation, and propose the **BTS score**, a training-free, token-level measure that contrasts image-conditioned and image-ablated predictions. We empirically show that the BTS score is a strong predictor of hallucinated tokens and that blind trust *accumulates* as the generated sequence grows.

2. **Training treatment: Prior-Aware Preference Optimization (PAPO).**
   We propose a preference-optimization scheme that uses the model's own *blind* responses as dispreferred samples and re-weights the token-level objective by the BTS score. This targets the root cause, the over-reliance on priors, without human annotation or an external teacher model.

3. **Decoding treatment: Trust-Gated Self-Correction (TGSC).**
   We introduce a decoding strategy that applies a contrastive correction **only when** the BTS score signals blind trust. Unlike always-on contrastive decoding, TGSC leaves grounded tokens untouched, which reduces side effects on fluency and general capability and lowers the extra compute.

4. **Unified diagnosis–treatment framework and comprehensive evaluation.**
   The same BTS signal drives diagnosis, training, and decoding. Experiments on [POPE, CHAIR, AMBER, HallusionBench, MMHal-Bench] and general benchmarks [MME, MMBench] show that the two stages are complementary and that BTS outperforms both training-only and decoding-only baselines. Code and notebooks runnable on Google Colab will be released.

---

## 작성자 메모: 각 기여를 뒷받침할 실험

| 기여 | 반드시 필요한 실험 | 노트북 |
|---|---|---|
| C1 진단 | 환각 토큰 vs 정상 토큰의 BTS score 분포, AUROC, 생성 길이에 따른 BTS 추이 | `01_diagnosis_bts_score.ipynb` |
| C2 학습 | PAPO vs 일반 DPO vs POVID식 negative, BTS 가중치 유무 ablation | `02_training_papo.ipynb` |
| C3 디코딩 | TGSC vs VCD(항상 적용), 게이트 임계값 τ 민감도, 지연 시간 | `03_decoding_tgsc.ipynb` |
| C4 통합 | 학습만 / 디코딩만 / 둘 다 ablation, 일반 벤치마크 성능 유지 | `04_evaluation_pope.ipynb` |

**리뷰어 예상 질문 대비**
- *"OPERA의 over-trust와 무엇이 다른가?"* OPERA는 attention 패턴(summary token에 대한 과신)을 beam search 단계에서 벌점으로 처리하고, BTS는 **언어 사전지식에 대한 의존**을 이미지 제거 분포와의 대비로 측정하며 학습에도 사용합니다.
- *"POVID / VCD와 무엇이 다른가?"* 둘 다 '이미지를 망가뜨린' 신호를 쓰지만 POVID는 학습만, VCD는 디코딩만, 그리고 VCD는 항상 적용합니다. BTS는 **하나의 진단 신호로 학습과 디코딩을 통합**하고, 디코딩에서는 **게이트로 필요할 때만** 개입합니다.
