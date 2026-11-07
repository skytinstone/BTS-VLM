# Title

**BTS: Treating Blind Trust Syndrome in Language Priors Towards Hallucination-Free Vision-Language Models**

(국문) VLM의 언어 사전지식 맹신 증후군(BTS) 진단 및 치료를 통한 시각적 환각 완화: 학습과 디코딩을 결합한 자가 교정 프레임워크

---

# Abstract (Draft v0.1)

> `[ ]` 안의 수치·모델명은 실험 후 채워 넣을 자리입니다. 실험 전에는 절대 임의의 숫자를 넣지 마세요.

Vision-Language Models (VLMs) frequently describe objects, attributes, and relations that are absent from the input image. We argue that a central cause of this behavior is what we term **Blind Trust Syndrome (BTS)**: during generation, the model progressively over-trusts its language priors and under-uses the visual evidence, so that its predictions become nearly indistinguishable from those it would make *without seeing the image at all*. We first show that BTS is measurable. We introduce the **BTS score**, a token-level diagnostic that contrasts the image-conditioned next-token distribution with an image-ablated ("blind") distribution, and we find that hallucinated tokens exhibit significantly higher BTS scores than grounded ones [AUROC = X on Y].

Building on this diagnosis, we propose a two-stage treatment. (1) **Training — Prior-Aware Preference Optimization (PAPO):** we construct preference pairs whose dispreferred responses are the model's own blind generations, and weight the DPO objective at the token level by the BTS score, teaching the model to move away from what it would say without looking. (2) **Decoding — Trust-Gated Self-Correction (TGSC):** at inference time, the BTS score acts as a gate; only when blind trust is detected does the decoder apply a contrastive correction against the blind distribution, leaving well-grounded tokens untouched and keeping the overhead low.

On [LLaVA-1.5-7B / ...], BTS reduces hallucination on POPE, CHAIR, AMBER, and HallusionBench [by X / Y / Z], outperforms training-only (e.g., RLHF-V, POVID) and decoding-only (e.g., VCD, OPERA) baselines, and preserves general capability on MME and MMBench, with only [X%] additional latency. Ablations show that the two stages are complementary: training lowers the base rate of blind trust, while gated decoding corrects the residual cases.

---

## 초록 구성 메모 (작성자용)

| 문장 블록 | 역할 | 체크 |
|---|---|---|
| 1~2문장 | 문제 정의 + BTS 개념 명명 | "language prior over-reliance" 선행 연구 인용 필요 |
| 3문장 | BTS가 **측정 가능**하다는 근거 (진단) | 실험 1 결과로 수치 채우기 |
| 4~5문장 | 학습(PAPO) + 디코딩(TGSC) | 방법 이름은 확정 전 변경 가능 |
| 6~7문장 | 결과 + 일반 성능 유지 + 비용 | "Hallucination-Free"는 제목의 *Towards*로 방어, 본문은 "reduces" 사용 |
