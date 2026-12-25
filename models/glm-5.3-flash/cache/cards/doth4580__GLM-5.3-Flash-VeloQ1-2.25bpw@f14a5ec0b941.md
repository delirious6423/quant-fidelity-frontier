---
base_model:
  - zai-org/GLM-5.3-Flash
base_model_relation: quantized
license: mit
license_link: LICENSE
pipeline_tag: text-generation
library_name: custom
language:
  - en
  - zh
  - code
tags:
  - glm-5.3
  - glm-5.3-flash
  - moe
  - mla
  - dsa
  - kda
  - quantization
  - veloq
  - veloq1
  - tfq5
  - tfp5
  - blackwell
  - gb10
  - veloengine
---

# GLM-5.3-Flash-VeloQ1-2.25bpw

> **Provenance:** Self-contained `VeloQ1` (`2.25 bpw` variable-rate Hessian-calibrated `Asym-TFQ5` / `TFP5` MoE + Gold `BF16` dense attention, KDA, MLA/DSA indexer, norms, embeddings, and `lm_head`) quantization pack of [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) (MIT License, see `LICENSE`). This artifact contains **modified weights**; the original model is copyright its authors.

## What It Is

**`doth4580/GLM-5.3-Flash-VeloQ1-2.25bpw`** exists first and foremost to run with the **[VeloEngine](https://github.com/sf-stav/VeloEngine)** inference engine (`velo_inference v0.9.0+`) on NVIDIA GB10 (DGX Spark, `TP=1..8`) and discrete NVIDIA RTX Blackwell GPUs (including tiered MoE expert streaming `L1 VRAM + L2 DDR5`).

It compresses the `305.8 GiB` upstream checkpoint down to **`97.64 GiB` (`104.84 GB`) on disk** (**`3.13x` smaller**), enabling **single-box `TP=1` serving on one 128 GB NVIDIA GB10** with `262K` context, `64K` max output, lazy VMM KV paging, and lossless `DFlash2 + LiteTree` speculative decoding — while scaling cleanly across `TP = 2, 4, 8` over Velo-Fabric RoCEv2.

- **Companion Speculative Drafter (Recommended):** [`doth4580/GLM-5.3-Flash-DFlash2-LiteTree`](https://huggingface.co/doth4580/GLM-5.3-Flash-DFlash2-LiteTree) (or upstream [`incoai/GLM-5.3-Flash-DFlash2`](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2)).

## Specifications

| Field | Value |
| :--- | :--- |
| **Base Model** | [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) |
| **Architecture** | Hybrid Compressed MLA + Sparse `DSA` (`kpool=4`) + 34-layer `KDA` recurrent linear attention + 288-expert MoE (`L03..L45`) |
| **Quantization Recipe** | `VeloQ1` (`2.25 bpw` RTAQ + CMPQ + GHA `TFP5` routed MoE shards `moe_L03..L45.tffp5` + 12 Gold `BF16` `nonmoe` shards auto-packed to lossless `bf12` at boot) |
| **Supported KV Formats** | `bf12` (lossless default), `fp8` (256K FlashMLA), `nvfp4` |
| **Context & Concurrency** | `262,144` (`256K`) context, `65,536` (`64K`) max output, up to `32` concurrent lanes (`--max-batch 32`) |
| **On-Disk Size** | `97.64 GiB` (`67` files, self-contained with tokenizer & chat template) |

## Measured Performance (`VeloEngine v0.9.0`, DGX Spark GB10 + `DFlash2-LiteTree`)

| Topology | `T = 1.0, top_p = 0.95` | `T = 0.6, top_p = 0.95` | `5.3K` Sparse `Tree-DSA` NIAH | `T = 0.0` Greedy | Warm Boot |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`TP = 1` (1x GB10)** | `27.3–28.6 tok/s` | **`41.8 tok/s`** | **`39.2 tok/s`** | `38.2 tok/s` | `17.2 s` |
| **`TP = 2` (2x GB10)** | **`47.5–51.3 tok/s`** | **`71.6 tok/s`** | **`60.0 tok/s`** | **`65.5 tok/s`** | `13.9 s` |
| **`TP = 4` (4x GB10)** | **`74.9–87.3 tok/s`** | **`107.2 tok/s`** | **`94.8 tok/s`** | `94.6 tok/s` | `9.5 s` |
| **`TP = 8` (8x GB10)** | **`99.3–117.5 tok/s`** | **`150.7 tok/s`** | **`132.0 tok/s`** | **`155.0 tok/s`** | `8.4 s` |

## Running with VeloEngine

```bash
# 1. Install VeloEngine
curl -fsSL https://raw.githubusercontent.com/sf-stav/VeloEngine/main/install.sh | sh

# 2. Download model + companion DFlash2-LiteTree drafter
hf download doth4580/GLM-5.3-Flash-VeloQ1-2.25bpw
hf download doth4580/GLM-5.3-Flash-DFlash2-LiteTree

# 3A. Single DGX Spark / GB10 (TP=1, 256K context, 64K max output)
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir doth4580/GLM-5.3-Flash-VeloQ1-2.25bpw \
  --draft-dir doth4580/GLM-5.3-Flash-DFlash2-LiteTree \
  --glm53-litetree auto --kv-cache fp8 --kv-pool lazy --prefix-cache on \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536

# 3B. Multi-node GB10 Cluster (TP=2, TP=4, or TP=8; run `velo_inference --node --port 29500` on peers)
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir doth4580/GLM-5.3-Flash-VeloQ1-2.25bpw \
  --draft-dir doth4580/GLM-5.3-Flash-DFlash2-LiteTree \
  --tp 4 --nodes <PEER1>:29500,<PEER2>:29500,<PEER3>:29500 \
  --glm53-litetree auto --kv-cache bf12 --kv-pool lazy --prefix-cache on \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536
```

## License & Credits

- **Upstream Model:** [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) (MIT License).
- **VeloQ1 Quantization & Runtime:** Stav Katsoulis ([VeloEngine](https://github.com/sf-stav/VeloEngine)).

---
