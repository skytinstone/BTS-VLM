# Related Work Comparison (Draft v0.1)

> ⚠️ 아래 내용은 2026년 6월까지 알려진 정보를 기준으로 정리한 초안입니다. **투고 전 반드시 원문으로 서지 정보(학회·연도)와 방법 설명을 검증**하고, 2025~2026년 최신 연구를 추가로 조사하세요.

## Table 1. Comparison with existing hallucination mitigation methods

| Method | Venue | Training | Decoding | Post-hoc | Detection signal | Uses language-prior contrast | Adaptive (gated) | External model |
|---|---|:-:|:-:|:-:|---|:-:|:-:|:-:|
| LRV-Instruction (Liu et al.) | ICLR 2024 | ✓ | | | – (robust instruction data incl. negatives) | | | ✓ (GPT-4 data) |
| LLaVA-RLHF (Sun et al.) | Findings ACL 2024 | ✓ | | | Reward model | | | ✓ |
| RLHF-V (Yu et al.) | CVPR 2024 | ✓ | | | Human segment-level correction | | | (human) |
| HA-DPO (Zhao et al.) | arXiv 2023 | ✓ | | | GPT-4-rewritten pairs | | | ✓ |
| POVID (Zhou et al.) | arXiv 2024 | ✓ | | | Distorted image → dispreferred | △ | | ✓ (GPT-4V) |
| VCD (Leng et al.) | CVPR 2024 | | ✓ | | Distorted-image contrast | △ | | |
| ICD (Wang et al.) | Findings ACL 2024 | | ✓ | | Disturbed-instruction contrast | △ | | |
| M3ID (Favero et al.) | CVPR 2024 | | ✓ | | Mutual information w/ visual prompt | ✓ | △ | |
| OPERA (Huang et al.) | CVPR 2024 | | ✓ | | Attention over-trust pattern | | ✓ | |
| HALC (Chen et al.) | ICML 2024 | | ✓ | | Visual grounding / FOV contrast | | | ✓ (detector) |
| PAI (Liu et al.) | ECCV 2024 | | ✓ | | Image attention amplification | ✓ | | |
| Woodpecker (Yin et al.) | arXiv 2023 / SCIS | | | ✓ | Expert models + LLM verification | | | ✓ |
| LURE (Zhou et al.) | ICLR 2024 | | | ✓ | Statistical hallucination factors → revisor | | | ✓ (revisor) |
| Volcano (Lee et al.) | NAACL 2024 | ✓ | | ✓ | Self-feedback | | | |
| **BTS (Ours)** | – | **✓** | **✓** | | **BTS score (image vs. blind)** | **✓** | **✓** | **✗** |

✓: 해당함 △: 부분적으로 해당 (이미지를 *왜곡*할 뿐, 이미지를 *제거한* 언어 사전지식 분포를 명시적으로 쓰지는 않음)

## 핵심 차별점 (Related Work 마지막 단락용 문장)

> Existing methods treat hallucination either at training time or at decoding time, and decoding-time methods typically apply their correction uniformly to every token. In contrast, BTS uses a **single diagnostic signal**, the divergence between image-conditioned and image-ablated predictions, to **both** shape training (PAPO) and **gate** decoding-time correction (TGSC), so that intervention happens only where blind trust is detected.

## Table 2. Benchmarks to report

| Benchmark | 측정 대상 | 지표 | 비고 |
|---|---|---|---|
| POPE (Li et al., EMNLP 2023) | 객체 존재 여부 (yes/no) | Acc, F1, Yes-ratio | random / popular / adversarial 3개 split |
| CHAIR (Rohrbach et al., EMNLP 2018) | 캡션 내 객체 환각 | CHAIR_S, CHAIR_I | COCO val 500장, max_new_tokens 고정 |
| AMBER (Wang et al., 2023) | 생성형 + 판별형, 속성·관계 | CHAIR, Cover, Hal, Cog | LLM 판정 불필요 |
| HallusionBench (Guan et al., CVPR 2024) | 언어 착각 + 시각 착각 | aAcc, fAcc, qAcc | **BTS 개념과 가장 직접적으로 연결됨** |
| MMHal-Bench (Sun et al.) | 개방형 응답 환각 | Score, Hal. rate | GPT-4 판정 필요 (비용 주의) |
| MME / MMBench | 일반 성능 유지 | Perception / Acc | 성능 저하 없음을 보이는 용도 |
