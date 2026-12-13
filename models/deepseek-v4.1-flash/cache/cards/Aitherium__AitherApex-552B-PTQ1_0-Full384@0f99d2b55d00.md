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

- **Aither Model Family Capstone Blog (Shipped Models, Field Quirks & Next Round):** [`https://blog.aitherium.com/blog/aither-model-family-capstone-quirks-and-next-round`](https://blog.aitherium.com/blog/aither-model-family-capstone-quirks-and-next-round)
- **Zero-Staging Sliding-Window Streaming Architecture Blog:** [`https://blog.aitherium.com/blog/zero-staging-sliding-window-model-streaming-awzeal`](https://blog.aitherium.com/blog/zero-staging-sliding-window-model-streaming-awzeal)
- **Single-Box `Pruned192` Edition + Shared `195 GiB` NVMe Engram Tables:** [`https://huggingface.co/Aitherium/AitherApex-552B-PTQ1_0-Pruned192`](https://huggingface.co/Aitherium/AitherApex-552B-PTQ1_0-Pruned192)
- **Flagship Daily-Driver `35B` MoTE (`125–179 tok/s`, EMNLP 2026 Eq. 4 `+4.33 pp`):** [`https://huggingface.co/Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE`](https://huggingface.co/Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE)
- **Zero-Python 3-Plane Rust Core Deep-Dive & Receipts Directory:** [`https://blog.aitherium.com/blog/zero-python-3-plane-rust-core`](https://blog.aitherium.com/blog/zero-python-3-plane-rust-core) · [`https://receipts.a30.run/directory`](https://receipts.a30.run/directory)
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

### 65-Item 2-Node `AitherBench` Run (`76 / 76` Live Calls, Zero Crashes)

Evaluated end-to-end across **DGX Spark (`89.699 GiB` GPU + `195.2 GiB` NVMe Engram)** + **RTX 5090 (`29.163 GiB` GPU)** over AitherMesh via `dsv4_mesh_pp.py --mode openai-coordinator` (`max_tokens=1024`, `$0.00` self-hosted):

- **Execution Stability:** `76 / 76` API calls completed across both Blackwell nodes with **zero crashes, zero NaNs, and zero transport drops**.
- **Measured `batch=1` Speed Under Desktop Load:** **`7.17 tok/s` median / `8.44 tok/s` peak** when Windows WDDM desktop held `3.86 GiB` VRAM on the 5090 (vs **`18.37 tok/s`** when Stage 1 sits 100% resident on an idle 5090).
- **Scorecard Transparency (`54 / 65` judged, `overall_raw = 0.4667`, `comparable = False`):**
  - **5 Perfect `1.0000` Dimensions:** `doctrine` (`1.0000`), `escalation` (`1.0000`), `knowledge` (`1.0000`), `offload` (`1.0000`), `repl` (`1.0000`).
  - **Mid-Tier Dimensions:** `effort` (`0.5000`), `logic_traps` (`0.5000`), `long_horizon` (`0.5000`), `search` (`0.3333`), `planning` (`0.1667`).
  - **Honest Caveat (`11` unjudged items):** `11` items (`routing_model`, `multi_turn`, `logic_traps`, `planning`, `offload`, `escalation`) hit the `max_tokens=1024` ceiling before closing their deliberation block (so `aitherbench` marks `comparable: False` rather than guessing). Rerunning with `max_tokens >= 4096` or explicit no-think prompts is recommended for full structured-agent scoring.

### Exact Tensor-Dtype, Desktop Split Math & Lossless Entropy Notes

- **NVMe Engram Tables (`blk.1.engram_embd.weight` & `blk.14.engram_embd.weight`):** Stored as **`Q8_0`** (`8.5 bpw`, `195.2 GiB` combined, `0 GiB` VRAM) — already smaller than lossless BF16 entropy coding (`DFloat11`, `~10.8 bpw`).
- **Protected High-Precision Tensors:** `token_embd.weight` (`1.32 GB` `BF16`, measured exponent entropy `H_exp = 2.789 / 8b` → `32.1%` lossless DF11-compressible to `0.90 GB`), `output.weight` (`Q6_K`), `engram_wkv` (`Q4_K`).
- **Desktop WDDM Split Tip (`L0..31 / L32..39`):** Exact GGUF v3 header sizing shows shifting 2 layers onto DGX Spark (`95.43–95.57 GiB` Spark, `25.4 GiB` headroom) drops RTX 5090 Stage 1 from `29.16 GiB` (`-1.18 GiB` spill under `3.86 GiB` WDDM) to **`23.43 GiB` logical / `24.73 GiB` stride (`+4.55 GiB` free)** — keeping `18+ tok/s` resident even with a live Windows desktop.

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
