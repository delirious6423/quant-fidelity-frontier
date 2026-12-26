---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash
tags:
  - moe
  - quantization
  - vector-quantization
  - tiervq-moe
  - deepseek
  - static-4tier
  - 4d-vq
  - safetensors
---

# DeepSeek-V4.1-Flash — TierVQ-MoE v3 (114.4 GiB Pure Static 4-Tier)

**TierVQ-MoE v3** compresses the **552B-parameter DeepSeek-V4.1-Flash MoE** (`279.15 GiB` native MXFP4) into **`114.43 GiB`** (`2.44x` compression, fitting a single 128 GB unified-memory workstation or 2×H20 GPUs) using a **100% pure static 4-tier pyramid** with **zero dynamic LRU cache, zero NVMe swapping, and zero extra deployment bytes**.

## Headline Results

| Static Model (Zero LRU / Zero NVMe) | Size | 4-Dom Avg KL ↓ | 4-Dom Top-1 ↑ | WikiText-4K PPL ↓ | Code KL ↓ | Instruct KL ↓ | Math KL ↓ | MMLU-500 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Exact 552B MXFP4 (Teacher)** | 279.15 GiB | `0.0000` | `100.00%` | `2.9657` | `0.0000` | `0.0000` | `0.0000` | `83.60%` |
| v1 Static 2-Tier (`K=64`) | 111.10 GiB | `0.2705` | `81.94%` | `3.2860` | `0.2382` | `0.3573` | — | `76.80%` |
| v2 Static 3-Tier (`164K` Distill) | 114.89 GiB | `0.2064` | `84.57%` | `3.1736` | `0.1153` | `0.2004` | `0.1609` | `75.00%` |
| **v3 Static 4-Tier (`615K` Distill)** | **114.43 GiB** | **`0.1745`** | **`85.99%`** | **`3.0708`** | **`0.0959`** | **`0.1654`** | **`0.1371`** | **`77.80%`** |

Compared to v2 (`114.89 GiB`), v3 uses `0.46 GiB` less memory while cutting 4-domain KL by **15.5%**, halving the remaining WikiText-4K PPL gap to Exact 552B (`+0.208 → +0.105`), and lifting MMLU-500 by **+2.80%** to **`77.80%`** (**93.1%** of Exact 552B at **41.0%** of the size). On the full `33–279 GiB` static Pareto frontier, `0.1745` KL matches a `~178 GiB` zero-training model (`+64 GiB` effective shift).

## Architecture (Uniform 40-Layer 4-Tier Pyramid)

Every one of the 40 MoE layers uses an identical hardware-friendly 4-tier layout (no per-layer ragged shapes) ranked by **within-layer second-order Fisher output distortion** ($T_{l,e} \cdot d_{l,e}$):

| Tier | Experts / Layer | Format | Pack / Codebook | Extra Deploy Bytes |
|---|---:|---|---|---:|
| **Hot** (`tiervq_hot`) | `24` | Native `4.25b` MXFP4 | Standard `experts.{eid}` | `0 B` |
| **Warm-2.0b** (`tiervq_warm20`) | `80` | `2.00b` Hadamard 4D-VQ | Pure `uint8` + **2 KB** `4d_256` L1 LUT | `0 B` |
| **Warm-1.5b** (`tiervq_warm15`) | `136` | `1.50b` Hadamard 8D-VQ | 12-bit packed + `8d_4096` LUT | `0 B` |
| **Cold-1.0b** (`tiervq_cold10`) | `144` | `1.00b` Hadamard 8D-VQ | Pure `uint8` + **2 KB** `8d_256` L1 LUT | `0 B` |

- **Zero-Byte Offline-Folded Distillation (`615K` unique Exact-552B tokens, 24-gram filtered against all benchmarks)**: Shared experts (`W1/W2/W3`), MLA (`wo_b`, `wq_a`), router gate, Hyper-Connections, RMSNorm, and per-expert scales (`gammas` folded into `w2_s`) are merged directly back into native MXFP8 / BF16 / F32 checkpoint tensors.
- **Note on Engram Tables**: The 4 optional host-mmap `engram.embed.{weight,scale}` tables (~203 GB) are excluded from this compact checkpoint, matching v1 and v2.

## Checkpoint Layout

- Universal codebooks: `tiervq.codebook_warm20` (`[256, 4]` F32), `tiervq.codebook_warm15` (`[4096, 8]` F32), `tiervq.codebook_cold10` (`[256, 8]` F32).
- Per-layer tier ordering: `layers.{l}.ffn.tiervq_tier_order` (`[384]` I32: first `24` = Hot, next `80` = Warm-2.0b, next `136` = Warm-1.5b, last `144` = Cold-1.0b).
- Per-layer quantized banks: `layers.{l}.ffn.{tiervq_warm20, tiervq_warm15, tiervq_cold10}.{w1_q,w1_s,w2_q,w2_s,w3_q,w3_s}` (with distilled `gammas` pre-folded into `w2_s`).

## Code & Attribution Report

- GitHub Repository & Full Attribution Study: https://github.com/cklxx/tiervq-moe
- C++/CUDA SM90 Engine Integration (`ummInfer` PR #9): https://github.com/thinkseek/ummInfer/pull/9
