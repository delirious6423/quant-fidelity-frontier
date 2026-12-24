---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash
tags:
  - deepseek
  - moe
  - vector-quantization
  - tiervq-moe
  - 3-tier-quantization
  - mxfp4
  - self-distillation
  - local-ai
library_name: transformers
---

# DeepSeek-V4.1-Flash-TierVQ-MoE-v2-3Tier (114.9 GiB Pure Static 3-Tier)

A **100% static, zero-LRU, zero-NVMe** 3-tier vector-quantized release of **DeepSeek-V4.1-Flash (552B MoE, 279.1 GiB native MXFP4)** compressed to **114.9 GiB** (standard sharded `.safetensors`, fitting comfortably on a 128 GB unified-memory workstation or 2×H20).

Compared to [v1 (2-Tier K=64, 111.1 GiB)](https://huggingface.co/cklxx/DeepSeek-V4.1-Flash-TierVQ-MoE), **v2** introduces three Pareto-proven upgrades from our full-spectrum `33 → 279 GiB` scaling study:

1. **Static 3-Tier Expert Pyramid (`44` Hot MXFP4 + `174` Warm 1.50-bit 8D-VQ + `166` Cold 1.00-bit 8D-VQ per layer)**: Replaces the abrupt 4-bit → 1.00-bit cliff with a 1.50-bit Hadamard 8D-VQ Warm tier (`2.27 Δcos/GiB` rate-distortion efficiency), lifting `≥ 1.50b` coverage to **93.3%** across all 4 domains.
2. **4-Domain Balanced Routing Priority (`tiervq_tier_order`)**: Eliminates the Wiki/Math calibration bias discovered in our Pareto CDF audit (where Code Hot-hit fell to `12.7%`, below uniform random `16.7%`), lifting Code Hot-hit **3.5×** (`13.4% → 47.1%`) and Instruct Hot-hit **3.0×** (`17.5% → 51.8%`) at **0 extra bytes**.
3. **Zero-Byte Foldable 164K Self-Distillation**: Jointly distills `Shared Expert`, `MLA wo_b`, `MLA wq_a`, `Router Gate`, `Hyper-Connections`, and per-expert VQ scales against the exact 552B teacher (`163,840` tokens across Wiki, Instruct, Math, Code) and folds all updates back into native MXFP8 (`F8_E4M3` + `F8_E8M0`), BF16, and VQ scale tensors (**0 extra runtime FLOPs / 0 extra deploy bytes**).

## Benchmark Summary (100% Static, Zero Dynamic LRU, Zero NVMe)

| Model | Size | `avg4_KL` ↓ | `avg4 Top-1` ↑ | Wiki PPL ↓ | Wiki KL ↓ | Code KL ↓ | Code Top-1 ↑ | Instruct KL ↓ | MMLU-500 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Exact 552B MXFP4 (Teacher)** | 279.1 GiB | `0.0000` | `100.0%` | `2.9657` | `0.0000` | `0.0000` | `100.0%` | `0.0000` | `83.60%` |
| **v2 Static 3-Tier (this repo)** | **114.9 GiB** | **`0.2064`** | **`84.57%`** | **`3.1736`** | **`0.3041`** | **`0.1153`** | **`90.37%`** | **`0.2004`** | `75.00%` |
| v1 Static 2-Tier (`K=64`) | 111.1 GiB | `0.2705` | `82.71%` | `3.2864` | `0.3308` | `0.2382` | `86.47%` | `0.3573` | **`76.80%`** |
| Zero-Train 3-Tier (`H44+W174`, balanced) | 114.9 GiB | `0.2963` | `82.63%` | `3.6869` | `0.3790` | `0.1448` | `88.97%` | `0.2908` | — |
| Zero-Train 2-Tier (`K=64`) | 111.1 GiB | `0.4403` | `78.60%` | `3.7555` | `0.4303` | `0.4359` | — | — | — |

> **Honest Trade-Off Note**: On our zero-training `33 → 279 GiB` Pareto frontier, `avg4_KL = 0.2064` matches an un-distilled **~162 GiB** `4b+1.5b` model (**~47 GiB effective Pareto shift**), cutting Code KL by **-51.6%** (`90.37%` Top-1) and Instruct KL by **-43.9%**. Because v2 reallocates Hot MXFP4 slots equally across Code/Instruct/Wiki/Math (`44` Hot vs `64` Wiki-skewed Hot in v1), factual multiple-choice MMLU-500 trades `-1.8%` (`76.8% → 75.0%`) in exchange for dramatically stronger general coding, instruction following, and perplexity.

## Tensor Layout & Quantization Schema

All tensors follow standard Hugging Face sharded `.safetensors` + `model.safetensors.index.json`, with `quantization_config.tiervq_moe` in `config.json`:

- **Core Backbone, Vision, DSpark MTP (`mtp.0..2`)**: Native FP8/BF16 with all distilled updates pre-folded (`0` extra tensors).
- **Universal Codebooks**: `tiervq.codebook_warm` (`[4096, 8]` F32) and `tiervq.codebook_cold` (`[256, 8]` F32).
- **Per Layer (`layers.0..39`)**:
  - `layers.{l}.ffn.tiervq_tier_order` (`[384]` I32): `[:44]` = Hot MXFP4, `[44:218]` = Warm 1.50-bit, `[218:]` = Cold 1.00-bit.
  - Hot experts: Native `layers.{l}.ffn.experts.{eid}.{w1,w2,w3}.{weight,scale}` (MXFP4).
  - Warm experts: `layers.{l}.ffn.tiervq_warm.{w1_q,w1_s,w2_q,w2_s,w3_q,w3_s}` (12-bit packed Hadamard 8D-VQ, `group_size=256`, RMS variance-preserving scales with distilled `gamma` folded into `w2_s`).
  - Cold experts: `layers.{l}.ffn.tiervq_cold.{w1_q,w1_s,w2_q,w2_s,w3_q,w3_s}` (`uint8` Hadamard 8D-VQ, `group_size=256`, RMS scales with `gamma` folded into `w2_s`).
- **Excluded**: Optional 203 GB host-mmap `layers.{1,14}.engram.embed.{weight,scale}` tables.

## Code, Paper & Pareto Study

- Full code, Pareto scaling study (`33 → 279 GiB`), and reproduction scripts: [github.com/cklxx/tiervq-moe](https://github.com/cklxx/tiervq-moe)
- C++/CUDA inference backend PR: [thinkseek/ummInfer#9](https://github.com/thinkseek/ummInfer/pull/9)
