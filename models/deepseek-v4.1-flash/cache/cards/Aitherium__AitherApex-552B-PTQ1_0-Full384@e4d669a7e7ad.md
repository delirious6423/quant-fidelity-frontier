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
  - pipeline-parallelism
  - aitherium
  - aitherapex
  - awzeal
  - local-ai
  - dgx-spark
  - rtx-5090
---

# AitherApex-552B (`PTQ1_0-Full384` · Unpruned `384/384` Experts · 2-Node Blackwell Pipeline Parallelism)

**`AitherApex-552B-PTQ1_0-Full384`** is the **100% unpruned (`384 / 384` routed experts per layer, `0%` pruning)** 1-bit ternary (`PTQ1_0` / `LB2`, GGUF type `150`) build of **DeepSeek-V4.1 (552B MoE + 195 GiB NVMe Engram)**, constructed via **Zero-Staging Sliding-Window Mesh Quantization** and split cleanly across **two desktop Blackwell GPUs** (`NVIDIA DGX Spark GB10 121 GiB` + `NVIDIA GeForce RTX 5090 32 GiB`) communicating over a single **`40 KiB` FP16 TCP hidden-state hop** per token.

---

## Required Runtime: `awzeal` + `awzeal-core`

> **Important:** `AitherApex-552B-PTQ1_0-Full384` uses Aitherium's custom **1-bit Ternary (`PTQ1_0` / `LB2`, GGUF type `150`)** MoE format, **QD=16 parallel NVMe Engram (`L1` & `L14`)**, and **40 KiB FP16 Layer-Split Pipeline Parallelism (`dsv4_pp_step_fp16`)**. Stock `llama.cpp` cannot load `TYPE_LB2_BIN` or run the 2-node 40 KiB PP transport — install **`awzeal`** + **`awzeal-core`**:

- **One-Line Runtime Install (`x86_64` & `aarch64` ARM64):**
  ```bash
  curl -fsSL https://a30.sh/awzeal | sh
  ```
- **Runtime Hub & Prebuilt Binaries:** [`https://awzeal.a30.run/`](https://awzeal.a30.run/)
- **`awzeal` (Zero-Python 3-Plane Rust Server `awzeal-d`, OpenAI-Compatible API, Prefix-KV, Scheduler):** [`https://github.com/Aitherium/awzeal`](https://github.com/Aitherium/awzeal)
- **`awzeal-core` (Custom Blackwell/Ada/Ampere CUDA Kernels `awzeal_deepseek_v4.cu`, `PTQ1_0`/`LB2`, NVMe Engram Pool & `tools/dsv4_mesh_pp.py`):** [`https://github.com/Aitherium/awzeal-core`](https://github.com/Aitherium/awzeal-core)
- **`awdk` (Aither World Development Kit & CLI):** [`https://github.com/Aitherium/awdk`](https://github.com/Aitherium/awdk)

---

## Quick Links & Technical Deep-Dive

- **Zero-Staging Sliding-Window Streaming Architecture Blog:** [`https://blog.aitherium.com/blog/zero-staging-sliding-window-model-streaming-awzeal`](https://blog.aitherium.com/blog/zero-staging-sliding-window-model-streaming-awzeal)
- **Single-Box `Pruned192` Edition + Shared `195 GiB` NVMe Engram Tables:** [`https://huggingface.co/Aitherium/AitherApex-552B-PTQ1_0-Pruned192`](https://huggingface.co/Aitherium/AitherApex-552B-PTQ1_0-Pruned192)
- **Zero-Python 3-Plane Rust Core Deep-Dive:** [`https://blog.aitherium.com/blog/zero-python-3-plane-rust-core`](https://blog.aitherium.com/blog/zero-python-3-plane-rust-core)
- **Aitherium Platform & Live Fleet:** [`https://aitherium.com`](https://aitherium.com) · [`https://live.agentvs.ai`](https://live.agentvs.ai) · [`https://www.openaw.org`](https://www.openaw.org)

---

## 2-Node Split Artifact Layout (Zero Duplicate Engram Downloads)

| Stage / Artifact | Exact Size | Shards | Target Hardware & Layers |
| :--- | :--- | :--- | :--- |
| **`AitherApex-552B-PTQ1_0-Full384-Stage0-L0_29.gguf`** | **`96,320,118,720 B`** (`89.705 GiB`) | `part-00..07` (`≤12 GiB` each) | **Node 0 (DGX Spark 121 GiB / 128 GB unified):** `token_embd` + `L0..29` (`90/90` `384/384` `PTQ1_0` MoE + `Q8_0`/`BF16` protected) |
| **`AitherApex-552B-PTQ1_0-Full384-Stage1-L30_39.gguf`** | **`32,869,191,488 B`** (`30.612 GiB`) | `part-00..02` (`≤12 GiB` each) | **Node 1 (RTX 5090 32 GiB):** `L30..39` (`30/30` `384/384` `PTQ1_0` MoE + protected) + `output_norm` + `129K` `lm_head` |
| **`DeepSeek-V4.1-Engram-Tables-L1-L14.gguf`** | **`~195.2 GiB`** (`0 GiB` VRAM) | Shared in [`AitherApex-552B-PTQ1_0-Pruned192`](https://huggingface.co/Aitherium/AitherApex-552B-PTQ1_0-Pruned192) | **Node 0 NVMe:** Verbatim `blk.1.engram_embd` + `blk.14.engram_embd` read via QD=16 `pread()` pool (`8.07 ms`) |

### Reassemble After Download

```bash
# Node 0 (DGX Spark / 128 GB unified memory):
cat AitherApex-552B-PTQ1_0-Full384-Stage0-L0_29.gguf.part-* > AitherApex-552B-PTQ1_0-Full384-Stage0-L0_29.gguf

# Node 1 (RTX 5090 32 GB):
cat AitherApex-552B-PTQ1_0-Full384-Stage1-L30_39.gguf.part-* > AitherApex-552B-PTQ1_0-Full384-Stage1-L30_39.gguf
```

---

## Live Verified Silicon Receipts (Honest Single-Stream `batch=1`)

Measured live across **DGX Spark (`sm_121`, `89.699 GiB` GPU weights)** + **RTX 5090 (`sm_120`, `30.606 GiB` GPU weights)** + **`195 GiB` NVMe Engram** connected over AitherMesh TCP (`40 KiB` FP16 hidden-state hop per token, `cosine = 0.99999994` vs F32):

| Metric | Live Measured Value | Notes |
| :--- | :--- | :--- |
| **Stage 0 Compute (DGX Spark `L0..29` + NVMe Engram)** | **`40.73–41.72 ms`** median | `sm_121` CUDA Graph `B=1` + QD=16 NVMe `pread()` |
| **40 KiB FP16 LAN Hop + Stage 1 (RTX 5090 `L30..39` + `lm_head`)** | **`13.69 ms`** resident | **`18.37 tok/s` `batch=1`** when Stage 1 stays 100% resident in 5090 VRAM |
| **Total Active Model Footprint** | **`120.305 GiB` GPU + `195.2 GiB` NVMe** | `384 / 384` experts intact on all 40 MoE layers (`0%` pruning) |
| **Billing / Cloud Spend** | **`$0.00`** | 100% sovereign self-hosted inference |

---

## Quickstart (`dsv4_mesh_pp.py` + `awzeal-core`)

```bash
# 1. Start Stage 1 Worker on RTX 5090 (sm_120):
python3 dsv4_mesh_pp.py --mode worker --host 0.0.0.0 --port 8139 \
  --lib libawzeal_deepseek_v4_sm120.so \
  --gguf AitherApex-552B-PTQ1_0-Full384-Stage1-L30_39.gguf \
  --layer-start 30 --layer-end 40 --has-head 1 --max-ctx 4096 --capture

# 2. Run Stage 0 Coordinator on DGX Spark (sm_121):
python3 dsv4_mesh_pp.py --mode coordinator --peer-host <RTX5090_IP> --peer-port 8139 --fp16 \
  --lib libawzeal_deepseek_v4_sm121.so \
  --gguf AitherApex-552B-PTQ1_0-Full384-Stage0-L0_29.gguf \
  --engram-gguf DeepSeek-V4.1-Engram-Tables-L1-L14.gguf \
  --layer-start 0 --layer-end 30 --max-ctx 4096 --capture
```

---

## Attribution & License

- **Base Model:** Built from DeepSeek-V4.1 (`552B` MoE + Engram). Distributed under the upstream **MIT** license.
- **Zero-Staging Streaming Quantizer, Layer-Split 40 KiB FP16 Pipeline Parallelism & `awzeal-core` Kernels:** [Aitherium](https://aitherium.com).
