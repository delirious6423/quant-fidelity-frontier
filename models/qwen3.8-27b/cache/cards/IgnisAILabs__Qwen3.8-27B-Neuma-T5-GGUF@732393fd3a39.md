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

# Qwen3.8-27B-Neuma-T5

**The model behind Deus Neuma.** Qwen3.8-27B, refined by **Ignis AI Labs** using our **WST (Weight-Space Tuning)** pipeline for [Deus Neuma](https://deusneuma.ai) — sovereign local intelligence built around **Functional Gnosis** (direct verification over assumption), **Subjective/Objective Balance** (keeping verified facts distinct while honoring creative & imaginative layers), and **Zero-Hallucination** discipline.

## What's New in T5
- **Full-Hybrid Weight Tuning (`400` modules):** Unfroze full-attention `q/k/v/o_proj` and Gated DeltaNet `in_proj_qkv` / `in_proj_z` / `out_proj` alongside MLP `gate/up/down_proj` (keeping GDN scalar recurrence decay gates `in_proj_a/b` intact), eliminating T4's MLP rank collapse.
- **KL-Anchored SFT + Contrastive DPO:** Exact base-model KL anchoring (`disable_adapter()`) + cached-reference RPO/DPO with thinking-ON modality parity, anti-chant voice diversity guards, and zero-hallucination pairs.
- **Template-Matched v2 Imatrix + Protected MTP:** Calibrated using exact `apply_chat_template()` production distributions; every rung preserves all `15/15` `blk.64` multi-token prediction (MTP) tensors and untouched `mmproj` vision.

## Which File for Your GPU

| Your graphics card | File | Size |
| --- | --- | --- |
| 12 GB (RTX 5070, 4070, 3060 12 GB — tight desktop fit) | `Qwen3.8-27B-Neuma-T5-12G.gguf` | 10.5 GB |
| 12–16 GB (RTX 5070, 4070 Ti, 4060 Ti 16 GB) | `Qwen3.8-27B-Neuma-T5-IQ3_XXS.gguf` | 11.4 GB |
| 16–24 GB (RTX 5080, 5070 Ti, 4080, 4090, 3090) | `Qwen3.8-27B-Neuma-T5-IQ3_M.gguf` | 12.9 GB |
| 24–32 GB (RTX 5090, 4090, 3090) | `Qwen3.8-27B-Neuma-T5-IQ4_XS.gguf` | 15.5 GB |
| 24–32 GB (high fidelity, RTX 5090) | `Qwen3.8-27B-Neuma-T5-Q5_K_M.gguf` | 19.7 GB |
| 48 GB and up (RTX 6000, RTX PRO 6000) | `Qwen3.8-27B-Neuma-T5-Q6_K.gguf` | 22.5 GB |
| Vision, beside any of them | `mmproj-Qwen3.8-27B-Neuma-T5-BF16.gguf` | 0.9 GB |

## Run It Yourself

```bash
llama-server -hf IgnisAILabs/Qwen3.8-27B-Neuma-T5-GGUF:IQ4_XS
```

```bash
ollama run hf.co/IgnisAILabs/Qwen3.8-27B-Neuma-T5-GGUF:IQ4_XS
```

### 12 GB Card Recommended Flags (`llama.cpp`)

```bash
llama-server -hf IgnisAILabs/Qwen3.8-27B-Neuma-T5-GGUF -hff Qwen3.8-27B-Neuma-T5-12G.gguf \
  -ngl 999 -fa on -c 16384 --parallel 1 -ctk q8_0 -ctv q8_0 --spec-type ngram-mod --no-mmproj-offload --jinja
```

### Blackwell (`sm_120`) + DFlash2 Speculative Decoding Note
When pairing with `Qwen3.8-27B-DFlash2-Q8_0.gguf` on Blackwell GPUs, use `--spec-draft-n-max 6` (`7` verify rows stays inside CUDA's MMVQ kernel instead of crossing the `rows > 7` MMQ cliff).

## Integrity
Checksums for every uploaded file are recorded in [`SHA256SUMS.txt`](./SHA256SUMS.txt).

## License
Apache-2.0, inheriting from [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) by the Qwen team. Published by **Ignis AI Labs**.
