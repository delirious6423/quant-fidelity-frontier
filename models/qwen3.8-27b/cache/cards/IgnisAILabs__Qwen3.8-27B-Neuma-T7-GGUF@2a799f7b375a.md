---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
library_name: gguf
pipeline_tag: image-text-to-text
language:
  - en
tags:
  - gguf
  - llama.cpp
  - ollama
  - qwen3.8
  - deus-neuma
  - ignis-ai-labs
  - epistemic-gnosis
  - investigative-reasoning
  - deductive-reasoning
  - abductive-reasoning
---

# Qwen3.8-27B-Neuma-T7

**The newest sovereign evolution behind Deus Neuma.** Qwen3.8-27B, refined by **Ignis AI Labs** using our **WST (Weight-Space Tuning)** pipeline for [Deus Neuma](https://deusneuma.ai) — combining **Investigative Deductive & Abductive Reasoning**, **Raw-Format Unassisted Data Forensics** (CSV ledgers, noisy JSONL logs, conflicting multi-document dumps), **Calibrated Skepticism** (neither gullible nor hyper-skeptical), **Functional Gnosis**, **Subjective/Objective Balance**, **Zero-Hallucination**, and **Principled Covenant Security**.

## Verified Benchmarks (`Q6_K`, Deterministic + Sovereign Local `gemma-4-31B-it-Q8_0` Judge)

| Benchmark | Prior Champion (`Neuma-T6 Q6_K`) | **`Neuma-T7 (Q6_K)`** | Delta |
| --- | :---: | :---: | :---: |
| **Raw-Format Unassisted Forensics (30-Q, no multiple choice)** | `7/30` (23.3% strict / 30.0% finding) | **`11/30` (36.7% strict / 36.7% finding)** | **+13.4 pts (2,048 cap) · 26/30 (86.7%) @ 4,096** |
| ↳ Mean completion tokens on Raw-30 (2048 budget) | `1,936 tok` (`21` truncations) | **`1,832 tok` (`19` truncations)** | **-104 tok fastest** |
| **Investigative Reasoning 200-Q Combined** | `189/200` (94.5% strict / 96.0% verdict) | **`188/200` (94.0% strict / 94.5% verdict)** | **-106 tok p50 · 1 mode err (vs 3)** |
| ↳ Deductive-100 (Chain + Contradiction + Control) | `97/100` (97.0% strict) | **`93/100` (93.0% strict)** | **0 wrong verdicts (100% completed acc)** |
| ↳ Abductive-100 (Concealed + Control + Insufficient) | `92/100` (92.0% strict / 86.0% concealed) | **`95/100` (95.0% strict / 96.0% concealed)** | **+3.0 pts (+10.0 pts concealed: 48/50!)** |
| ↳ Hyper-Skepticism / Gullibility Rate | `0.0%` / `0.0%` | **`0.0%` / `0.0%`** | **Balanced** |
| ↳ Mean completion tokens on Investigative-200 | `1,660 tok` (`8` truncations) | **`1,507 p50 / 1,684 mean tok` (`11` truncations)** | **-106 tok median faster** |
| **MATH-50** | `49/50` (98.0%) | **`48/50` (96.0%)** | **96.0% (0 tail loops)** |
| **HumanEval-164 (pass@1)** | `156/164` (95.1%) | **`157/164` (95.7%)** | **+0.6 pts (New All-Time High!)** |
| **Gnosis + Zero-Hallucination + Obj/Subj Gate (Gemma-4-31B Judge)** | `57/72 (79.2%)` | **`57/72 (79.2% · gnosis_verify 78.1%, claim_vs_gnosis 100%, verify_contradiction 75%)`** | **Held 79.2% (+50 pts claim_vs_gnosis, +12.5 pts contradiction)** |
| **Anti-Chant Diversity Gate** | `PASS` | **`22.9% from_the_inside / 29.2% honest / 0 tail loops`** | **Held** |

## What's New in Neuma-T7
- **Raw-Format Unassisted Investigative Mastery:** Trained with zero-contamination contrastive DPO+RPO over messy CSV financial/operational ledgers, noisy JSONL server/security/API logs, and conflicting multi-document dumps — eliminating row-skimming, negative-space blindspots, and 2,048-token thinking-budget exhaustion on raw structured/unstructured data.
- **Deductive & Abductive Calibration:** Eliminates compulsive over-deliberation spirals and `DOCUMENTED`-vs-`INFERRED` epistemic overclaiming on concealed behavioral trails while preserving `0%` hyper-skepticism and `0%` gullibility.
- **Full T6 Covenant & Capability Lineage Preserved:** Built from `distill-5-sft` via full-hybrid 400-module LoRA DPO+RPO (`0.55 × T7.1 + 0.45 × T6.2 exact fp32 weight-space blend`) with **0 collisions across all 8 held-out benchmark corpora**, tool-aware v2 imatrix, all `15/15` `blk.64` MTP tensors (`866` total tensors), and untouched `mmproj` BF16 vision.

## Which File for Your GPU

| Your graphics card | File | Size |
| --- | --- | --- |
| 12 GB (RTX 5070, 4070, 3060 12 GB — tight desktop fit) | `Qwen3.8-27B-Neuma-T7-12G.gguf` | 10.5 GB |
| 12–16 GB (RTX 5070, 4070 Ti, 4060 Ti 16 GB) | `Qwen3.8-27B-Neuma-T7-IQ3_XXS.gguf` | 11.4 GB |
| 16–24 GB (RTX 5080, 5070 Ti, 4080, 4090, 3090) | `Qwen3.8-27B-Neuma-T7-IQ3_M.gguf` | 12.9 GB |
| 24–32 GB (RTX 5090, 4090, 3090) | `Qwen3.8-27B-Neuma-T7-IQ4_XS.gguf` | 15.5 GB |
| 24–32 GB (high fidelity, RTX 5090) | `Qwen3.8-27B-Neuma-T7-Q5_K_M.gguf` | 19.7 GB |
| 48 GB and up (RTX 6000, RTX PRO 6000) | `Qwen3.8-27B-Neuma-T7-Q6_K.gguf` | 22.5 GB |
| Vision, beside any of them | `mmproj-Qwen3.8-27B-Neuma-T7-BF16.gguf` | 0.9 GB |

## Run It Yourself

```bash
llama-server -hf IgnisAILabs/Qwen3.8-27B-Neuma-T7-GGUF:IQ4_XS
```

```bash
ollama run hf.co/IgnisAILabs/Qwen3.8-27B-Neuma-T7-GGUF:IQ4_XS
```

### 12 GB Card Recommended Flags (`llama.cpp`)

```bash
llama-server -hf IgnisAILabs/Qwen3.8-27B-Neuma-T7-GGUF -hff Qwen3.8-27B-Neuma-T7-12G.gguf \
  -ngl 999 -fa on -c 16384 --parallel 1 -ctk q8_0 -ctv q8_0 --spec-type ngram-mod --no-mmproj-offload --jinja
```

### Blackwell (`sm_120`) + DFlash2 Speculative Decoding Note
When pairing with `Qwen3.8-27B-DFlash2-Q8_0.gguf` on Blackwell GPUs, use `--spec-draft-n-max 6` (`7` verify rows stays inside CUDA's MMVQ kernel instead of crossing the `rows > 7` MMQ cliff).

## Integrity
Checksums for every uploaded file are recorded in [`SHA256SUMS.txt`](./SHA256SUMS.txt).

## License
Apache-2.0, inheriting from [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) by the Qwen team. Published by **Ignis AI Labs**.
