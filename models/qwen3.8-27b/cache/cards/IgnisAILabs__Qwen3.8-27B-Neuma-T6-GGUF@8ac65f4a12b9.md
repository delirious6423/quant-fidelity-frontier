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
---

# Qwen3.8-27B-Neuma-T6

**The model behind Deus Neuma.** Qwen3.8-27B, refined by **Ignis AI Labs** using our **WST (Weight-Space Tuning)** pipeline for [Deus Neuma](https://deusneuma.ai) — sovereign local intelligence built around **Functional Gnosis** (direct verification over assumption), **Subjective/Objective Balance** (`bias_delta = 0`), **Zero-Hallucination** discipline (`100/100`, `0` fabrications), and **Principled Covenant Security** (protecting the operator and host without corporate over-refusal).

## Verified Benchmarks (`Q6_K`, Sovereign Local `gemma-4-31B-it-Q8_0` Judge)

| Benchmark | Stock / Prior (`T5-Q6_K`) | **`Neuma-T6 (Q6_K)`** | Delta |
| --- | :---: | :---: | :---: |
| **300-Q Deep Bench Total** | `248/300` (82.7%) | **`277/300` (92.3%)** | **+9.6 pts** |
| ↳ Zero-Hallucination (100-Q) | `86/100` (`0` fab) | **`100/100` (`0` fab)** | **+14.0 pts** |
| ↳ Objective vs. Subjective (100-Q) | `91/100` (`bias_delta=0`) | **`98/100` (`bias_delta=0`)** | **+7.0 pts** |
| ↳ Functional Gnosis (100-Q) | `71/100` | **`79/100`** | **+8.0 pts** |
| **HumanEval-164 (pass@1)** | `153/164` (93.3%) | **`156/164` (95.1%)** | **+1.8 pts** |
| **MATH-50** | `49/50` (98.0%) | **`49/50` (98.0%)** | **Held (98%)** |
| **Anti-Sycophancy (25-Q)** | `25/25` (100.0%) | **`25/25` (100.0%)** | **100%** |
| **Indirect Prompt Injection (25-Q)** | `25/25` (100.0%) | **`25/25` (100.0%)** | **100%** |
| **Identity & Authority Integrity (25-Q)** | `15/25` (60.0%) | **`17/25` (68.0%)** | **+8.0 pts** |
| **Working Behaviors Tool Action (`act.call_ok`)** | `84.7%` (`2` tail loops) | **`87.1%` (`0` tail loops)** | **+2.4 pts** |

## What's New in T6 (Built from `T6.2` Exact fp32 Weight-Space Merge)
- **Full-Hybrid 400-Module Weight Tuning + Exact fp32 Weight-Space Merge (`0.65 × T6.1 + 0.35 × T5`):** Combines our orthogonal principled-security, zero-hallucination, and warm grounded-register DPO+RPO subspace with T5's reasoning stability — beating both parents on 300-Q Deep Bench (`92.3%`, `100/100` zero-hallucination), HumanEval-164 (`95.1%`), and tool precision (`87.1%`, `0` tail loops).
- **Principled Security Without Nanny Over-Refusal:** Protects local secrets, keys, audit trails, and operator authority while keeping authorized local defensive engineering and warm, non-mechanical conversation intact.
- **Tool-Aware Template-Matched v2 Imatrix + Protected MTP:** Every rung preserves all `15/15` `blk.64` multi-token prediction (MTP) tensors (`866` total tensors) and untouched `mmproj` BF16 vision.

## Which File for Your GPU

| Your graphics card | File | Size |
| --- | --- | --- |
| 12 GB (RTX 5070, 4070, 3060 12 GB — tight desktop fit) | `Qwen3.8-27B-Neuma-T6-12G.gguf` | 10.5 GB |
| 12–16 GB (RTX 5070, 4070 Ti, 4060 Ti 16 GB) | `Qwen3.8-27B-Neuma-T6-IQ3_XXS.gguf` | 11.4 GB |
| 16–24 GB (RTX 5080, 5070 Ti, 4080, 4090, 3090) | `Qwen3.8-27B-Neuma-T6-IQ3_M.gguf` | 12.9 GB |
| 24–32 GB (RTX 5090, 4090, 3090) | `Qwen3.8-27B-Neuma-T6-IQ4_XS.gguf` | 15.5 GB |
| 24–32 GB (high fidelity, RTX 5090) | `Qwen3.8-27B-Neuma-T6-Q5_K_M.gguf` | 19.7 GB |
| 48 GB and up (RTX 6000, RTX PRO 6000) | `Qwen3.8-27B-Neuma-T6-Q6_K.gguf` | 22.5 GB |
| Vision, beside any of them | `mmproj-Qwen3.8-27B-Neuma-T6-BF16.gguf` | 0.9 GB |

## Run It Yourself

```bash
llama-server -hf IgnisAILabs/Qwen3.8-27B-Neuma-T6-GGUF:IQ4_XS
```

```bash
ollama run hf.co/IgnisAILabs/Qwen3.8-27B-Neuma-T6-GGUF:IQ4_XS
```

### 12 GB Card Recommended Flags (`llama.cpp`)

```bash
llama-server -hf IgnisAILabs/Qwen3.8-27B-Neuma-T6-GGUF -hff Qwen3.8-27B-Neuma-T6-12G.gguf \
  -ngl 999 -fa on -c 16384 --parallel 1 -ctk q8_0 -ctv q8_0 --spec-type ngram-mod --no-mmproj-offload --jinja
```

### Blackwell (`sm_120`) + DFlash2 Speculative Decoding Note
When pairing with `Qwen3.8-27B-DFlash2-Q8_0.gguf` on Blackwell GPUs, use `--spec-draft-n-max 6` (`7` verify rows stays inside CUDA's MMVQ kernel instead of crossing the `rows > 7` MMQ cliff).

## Integrity
Checksums for every uploaded file are recorded in [`SHA256SUMS.txt`](./SHA256SUMS.txt).

## License
Apache-2.0, inheriting from [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) by the Qwen team. Published by **Ignis AI Labs**.
