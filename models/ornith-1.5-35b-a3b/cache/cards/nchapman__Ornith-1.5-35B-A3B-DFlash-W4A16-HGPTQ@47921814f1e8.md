---
base_model:
- ornith-ai/Ornith-1.5-35B-A3B-DFlash
- ornith-ai/Ornith-1.5-35B-A3B
base_model_relation: quantized
license: apache-2.0
library_name: compressed-tensors
pipeline_tag: text-generation
inference: false
quantized_by: nchapman
tags:
- dflash
- speculative-decoding
- block-diffusion
- draft-model
- compressed-tensors
- w4a16
- gptq
- hadamard
- ornith
- warp34
---

# Ornith-1.5-35B-A3B-DFlash-W4A16-HGPTQ

A 4-bit quantized version of [ornith-ai/Ornith-1.5-35B-A3B-DFlash](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-DFlash), a 6-layer parallel block-diffusion speculative drafter (`block_size=16`) for `Ornith-1.5-35B-A3B`. Instead of drafting one token at a time, it proposes 15 upcoming tokens in parallel to significantly speed up generation.

## Quickstart

Built and optimized for [**warp34**](https://github.com/nchapman/warp34) (used alongside `Ornith-1.5-35B-A3B` via `--draft-model`):

```bash
warp34 serve nchapman/Ornith-1.5-35B-A3B-W4A16-HGPTQ \
  --draft-model nchapman/Ornith-1.5-35B-A3B-DFlash-W4A16-HGPTQ
```

## About this quant

- **`3.48×` smaller in VRAM** (**`0.21 GiB`** / `222 MB` vs. `0.72 GiB` in BF16), saving `~525 MiB` on tight 16 GB GPUs alongside `Ornith-1.5-35B-A3B-W2.6`.
- **Cuts draft memory bandwidth `~3.5×`:** All `42` transformer projections use `W4_g64 + H_64` Hadamard-rotated Cholesky GPTQ (`actorder="static"`), with `fc` in unrotated `W8_g64`.
- **High draft fidelity:** Preserves **`0.9814`** hidden cosine similarity, **`0.0341`** draft logit KL, **`82.71%`** top-1 agreement, and **`89.86%`** top-16 candidate recall across `960` held-out draft positions vs. the 16-bit drafter.
- **Optimized for [`warp34`](https://github.com/nchapman/warp34):** Plugs straight into `--draft-model` with any `Ornith-1.5-35B-A3B` checkpoint.

**Pairs with:** [Ornith-1.5-35B-A3B-W4A16-HGPTQ](https://huggingface.co/nchapman/Ornith-1.5-35B-A3B-W4A16-HGPTQ) or [Ornith-1.5-35B-A3B-W2.6A16-HGPTQ-RCO](https://huggingface.co/nchapman/Ornith-1.5-35B-A3B-W2.6A16-HGPTQ-RCO).

*Benchmarks, evaluation receipts, and quantization details: [Technical Report](TECHNICAL.md) · [`warp34-quant-lab`](https://github.com/nchapman/warp34-quant-lab).*
