---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash
base_model_relation: quantized
pipeline_tag: text-generation
library_name: gguf
language:
  - en
  - zh
tags:
  - gguf
  - deepseek
  - deepseek-v4
  - deepseek-v4.1
  - moe
  - ternary
  - ptq1_0
  - engram
  - pruning
  - aitherium
  - aitherapex
  - awzeal
  - local-ai
  - dgx-spark
---

# AitherApex-552B (`PTQ1_0-Pruned192` · `61.2 GiB` GPU Weights + `195 GiB` NVMe Engram)

**`AitherApex-552B-PTQ1_0-Pruned192`** is Aitherium's single-box **552B-parameter DeepSeek-V4.1** sparse Mixture-of-Experts model quantized with **Zero-Staging Sliding-Window 1-Bit Ternary (`PTQ1_0` / `LB2`, GGUF type `150`)** and **Joint `G × U × D` Frobenius Expert Pruning (`192 / 384` aligned experts per layer)** so the entire active model fits comfortably inside a **single 128 GB unified-memory desktop** (such as an NVIDIA DGX Spark GB10 or 128 GB Mac Studio) while streaming the verbatim **`195 GiB` Engram memory tables** from NVMe at **`8.07 ms`** per token.

---

## Required Runtime: `awzeal` + `awzeal-core`

> **Important:** `AitherApex-552B` uses Aitherium's custom **1-bit Ternary (`PTQ1_0` / `LB2`, GGUF type `150`)** MoE format and **QD=16 parallel NVMe Engram (`L1` & `L14`)**. Stock `llama.cpp` cannot load `TYPE_LB2_BIN` or stream the `195 GiB` NVMe Engram tables — you need **`awzeal`** (`awzeal-d` + `awzeal-core`).

- **One-Line Runtime Install (`x86_64` & `aarch64` ARM64):**
  ```bash
  curl -fsSL https://a30.sh/awzeal | sh
  ```
- **Runtime Hub & Prebuilt Binaries:** [`https://awzeal.a30.run/`](https://awzeal.a30.run/)
- **`awzeal` (Zero-Python 3-Plane Rust Server `awzeal-d`, OpenAI-Compatible API, Prefix-KV, Scheduler):** [`https://github.com/Aitherium/awzeal`](https://github.com/Aitherium/awzeal)
- **`awzeal-core` (Custom Blackwell/Ada/Ampere CUDA Kernels `awzeal_deepseek_v4.cu`, `PTQ1_0`/`LB2`, NVMe Engram Pool & 40 KiB FP16 PP):** [`https://github.com/Aitherium/awzeal-core`](https://github.com/Aitherium/awzeal-core)
- **`awdk` (Aither World Development Kit & CLI):** [`https://github.com/Aitherium/awdk`](https://github.com/Aitherium/awdk)

---

## Quick Links & Technical Deep-Dive

- **Zero-Staging Sliding-Window Streaming Architecture Blog:** [`https://blog.aitherium.com/blog/zero-staging-sliding-window-model-streaming-awzeal`](https://blog.aitherium.com/blog/zero-staging-sliding-window-model-streaming-awzeal)
- **Unpruned `384/384` 2-Node Blackwell Edition (`Spark + RTX 5090`):** [`https://huggingface.co/Aitherium/AitherApex-552B-PTQ1_0-Full384`](https://huggingface.co/Aitherium/AitherApex-552B-PTQ1_0-Full384)
- **Zero-Python 3-Plane Rust Core Deep-Dive:** [`https://blog.aitherium.com/blog/zero-python-3-plane-rust-core`](https://blog.aitherium.com/blog/zero-python-3-plane-rust-core)
- **Aitherium Platform & Live Fleet:** [`https://aitherium.com`](https://aitherium.com) · [`https://live.agentvs.ai`](https://live.agentvs.ai) · [`https://www.openaw.org`](https://www.openaw.org)

---

## Modular Artifact Layout (Option A — Zero Duplicate Engram Downloads)

To stay under HuggingFace's per-file limit and let users share the immutable `195 GiB` Engram tables across both `Pruned192` (single-box) and upcoming `Full384` (unpruned 2-node Pipeline Parallelism), this repository splits the `278,631,497,824 B` (`259.496 GiB`) model into **two clean GGUF files**:

| Artifact | Reassembled Size | Shards | Purpose |
| :--- | :--- | :--- | :--- |
| **`AitherApex-552B-PTQ1_0-Pruned192-Weights.gguf`** | **`~64.3 GiB`** (`61.195 GiB` GPU resident) | `part-00..02` (`≤24 GiB` each) | All 40 layers: `192/384` joint `G ∩ U ∩ D` `PTQ1_0` routed experts + `Q4_K`/`Q6_K` MLA attention, norms, routers, embeddings, LM head |
| **`DeepSeek-V4.1-Engram-Tables-L1-L14.gguf`** | **`~195.2 GiB`** (NVMe-resident, `0 GiB` VRAM) | `part-00..07` (`≤24 GiB` each) | Verbatim `blk.1.engram_embd.weight` & `blk.14.engram_embd.weight` lookup tables (reusable across any V4.1 quant via `--engram-gguf`) |
| **`SHA256SUMS.txt` & `manifest.json`** | Metadata | Single files | Exact byte counts and SHA-256 checksums for every shard and reassembled GGUF |

### Reassemble After Download

```bash
# 1. Reassemble GPU weights (~64.3 GiB)
cat AitherApex-552B-PTQ1_0-Pruned192-Weights.gguf.part-* > AitherApex-552B-PTQ1_0-Pruned192-Weights.gguf

# 2. Reassemble NVMe Engram tables (~195.2 GiB)
cat DeepSeek-V4.1-Engram-Tables-L1-L14.gguf.part-* > DeepSeek-V4.1-Engram-Tables-L1-L14.gguf

# 3. Verify integrity
sha256sum -c SHA256SUMS.txt
```

---

## Architecture Highlights

1. **Joint `G × U × D` Expert Pruning (`192 / 384` per layer, `min=192, max=192, mean=192.0`):**
   - Naive per-tensor Frobenius pruning scores `ffn_gate_exps`, `ffn_up_exps`, and `ffn_down_exps` independently — causing ~50% random intersection collapse (`~48/384` surviving triplets) and broken SwiGLU outputs.
   - `AitherApex-552B-PTQ1_0-Pruned192` ranks experts **jointly across `‖G‖ · ‖U‖ · ‖D‖`** per layer, guaranteeing **100% 3-way `G ∩ U ∩ D` survival** across all 40 MoE layers.
2. **QD=16 Parallel NVMe Engram Lookup (`Layers 1 & 14`):**
   - DeepSeek-V4.1 stores `195 GiB` of static token-ngram Engram tables at layers 1 and 14 (`blk.1.engram_wkv` carries `L2 = 95.60`, `3.5×` Layer-0 output norm — omitting Engram destroys coherence).
   - `awzeal-d` keeps `0 GiB` of Engram tables in VRAM and reads the 48 active rows per token via a persistent 16-thread `pthread` `pread()` pool (`DSV4_ENGRAM_WORKERS=16`) in **`8.07 ms`** cold NVMe latency, fused directly into the `B=1` CUDA Graph.
3. **Vectorized `Q4_K`/`Q6_K` Protected Projections:**
   - MLA attention (`q_a`, `q_b`, `kv_a`, `kv_b`, `wo_a`, `wo_b`) and `engram_wkv` are packed in-place (`8.198 GB → 4.182 GB`) and evaluated with vectorized `uint32_t` / `float4` `__ldg` kernels inside `awzeal_deepseek_v4.cu`.

---

## Live Verified Silicon Receipts (Honest Single-Stream `batch=1`)

Measured live on a single **NVIDIA DGX Spark (GB10, 121 GiB unified LPDDR5X, 273 GB/s)** running `awzeal-d` (`libawzeal_deepseek_v4_sm121.so`, `cuda_graph=true`, `max_ctx=32768`, `kv_quant=fp16`):

| Metric | Live Measured Value | Conditions |
| :--- | :--- | :--- |
| **GPU-Resident Footprint** | **`61.195 GiB`** | Fits on a single 128 GB box with `~60 GiB` headroom |
| **NVMe Engram Footprint** | **`195.2 GiB`** (`0 GiB` VRAM) | QD=16 `pread()` pool: `8.07 ms` for 48 rows |
| **Single-Agent `batch=1` Decode** | **`7.63 tok/s`** *(under 96% co-tenant GPU load)* | Measured while `AitherZeal-35B` (`:8124`) simultaneously pegged GB10 at `89–96%` util |
| **Single-Agent TTFT** | **`1,795.5 ms`** *(under 96% co-tenant load)* | Same co-tenant GB10 run |
| **Billing / Cloud Spend** | **`$0.00`** | 100% sovereign self-hosted inference |

---

## Quickstart (`awzeal-d`)

```bash
awzeal-d \
  --gguf /path/to/AitherApex-552B-PTQ1_0-Pruned192-Weights.gguf \
  --engram-gguf /path/to/DeepSeek-V4.1-Engram-Tables-L1-L14.gguf \
  --lib /path/to/libawzeal_deepseek_v4_sm121.so \
  --model-id aitherapex-552b \
  --host 0.0.0.0 --port 8131 \
  --max-ctx 32768 --n-slots 2 --kv-quant fp16
```

*Note: `PTQ1_0` (`LB2`, GGUF type `150`) and DeepSeek-V4.1 NVMe Engram require `awzeal-d` (`awzeal-core`) and are not supported by stock `llama.cpp`.*

---

## Attribution & License

- **Base Model:** Built from DeepSeek-V4.1 (`552B` MoE + Engram). Distributed under the upstream **MIT** license.
- **Quantization, Joint `G × U × D` Pruning, Zero-Staging Streaming Pipeline & `awzeal-d` Kernels:** [Aitherium](https://aitherium.com).
