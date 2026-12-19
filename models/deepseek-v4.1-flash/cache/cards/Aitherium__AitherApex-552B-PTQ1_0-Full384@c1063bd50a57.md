---
license: other
license_name: orrl-1.0
license_link: LICENSE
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

# AitherApex-552B Full384 — ★ Frontier Flagship Unpruned `384/384` 552B MoE (`PTQ1_0` · 2-Node Blackwell Pipeline Parallelism)

> **★ Frontier Flagship (Tier 3 — `552B` MoE · `1017` Release):** `100%` unpruned (`384/384` routed experts per layer, `0%` pruning) desktop-cluster reasoning build across **DGX Spark + RTX 5090** (`18.37 tok/s` idle `batch=1`, `$0` cloud). **Looking for the upgraded `1214` release (`2× H100`, 64 GB `io_uring` NVMe slab, Graviton 5 CPU, & live `BF16` KLD head-to-head)?** See [`AitherApex-552B-1214-PTQ1_0-Full384`](https://huggingface.co/Aitherium/AitherApex-552B-1214-PTQ1_0-Full384). Need a single-box 128 GB test lane or the shared `194.56 GiB` NVMe Engram artifact? See [`AitherApex-552B-PTQ1_0-Pruned192`](https://huggingface.co/Aitherium/AitherApex-552B-PTQ1_0-Pruned192). Need a fast single-GPU daily driver? Use our **★ Production Workstation Flagship [`AitherZeal-35B-v2-PTQ1_0-MoTE`](https://huggingface.co/Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE)**.

**`AitherApex-552B-PTQ1_0-Full384`** is the **100% unpruned (`384 / 384` routed experts per layer, `0%` pruning)** 1-bit ternary (`PTQ1_0`, stored in GGUF `type 150` for `awzeal_deepseek_v4.cu` — distinct from `AitherZeal-35B`'s `type 143` `PTQ1_0` and `type 150` sub-1-bit `LB2`) build of [`deepseek-ai/DeepSeek-V4.1-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) (`552B` MoE + `194.56 GiB` NVMe Engram), constructed via **Zero-Staging Sliding-Window Mesh Quantization** and split cleanly across **two desktop Blackwell GPUs** (`NVIDIA DGX Spark GB10 121 GiB` + `NVIDIA GeForce RTX 5090 32 GiB`) communicating over a single **`40 KiB` FP16 TCP hidden-state hop** per token.

![AitherApex-552B 2-Node Blackwell Pipeline Parallelism Architecture](./aitherapex-552b-architecture.png)

---

<!-- aither-family-table:start -->
## Aither Model Family — Pick Your Tier

> **4-Tier Local-First Ladder:** **Tier 1 `AitherBits` (`4B`)** · **Tier 2 `AitherZeal` (`35B`)** · **Tier 3 `AitherGale` (`95B` / `422B`, Mistral 5 · `2026 - Mistral`)** · **Tier 4 `AitherApex` (`552B`)** — plus **[`Aither-AudioProj-v3-WhisperSmall`](https://huggingface.co/Aitherium/Aither-AudioProj-v3-WhisperSmall)** native audio projectors & **[Aither Model Forge](https://app.aitherium.com/forge/models)**.

| Tier & Role | Model (Hugging Face / Mirror) | Base Model | Footprint | Headline Receipt (`B=1`, `$0` Local) | Best For |
|---|---|---|---|---|---|
| **Tier 1 · Native Omni Edge 4B** | [`AitherBits-4B-v3-Omni`](https://huggingface.co/Aitherium/AitherBits-4B-v3-Omni) | `Qwen/Qwen3.5-4B` (`Apache-2.0`) | `1.40 GiB` base (`1.91 GiB` full Voice+Vision+Text bundle, `0` PLE) | `84.38 tok/s` (`93.62` peak, `180.7 ms` TTFT) RTX 5070 Laptop · `H_128` `PTQ2_A32` + WhisperBase Audio Graft + Omni LoRA | Native voice + vision + text on 4–6 GB phones & laptop GPUs (plus [aitherium.com/pool](https://aitherium.com/pool)) |
| **Tier 1 · Universal Browser & Edge 4B** | [`AitherBits-4B-v2-PTQ1_0`](https://huggingface.co/Aitherium/AitherBits-4B-v2-PTQ1_0) | `Qwen/Qwen3.5-4B` (`Apache-2.0`) | `2.39 GiB` (`0` PLE) | `51.02 tok/s` WebGPU · `222 MiB` RAM in `31.2 KB` WASM · `6.36 tok/s` Zero-SDK Vulkan v2 | CPU-only browsers, phones, low-RAM devices, AMD/Intel/Apple Vulkan GPUs |
| **★ Tier 2 · Flagship Workstation 35B (Production)** | [`AitherZeal-35B-Orchestrator-v2-PTQ1_0-MoTE`](https://huggingface.co/Aitherium/AitherZeal-35B-Orchestrator-v2-PTQ1_0-MoTE) *(Orchestrator)* | `Qwen/Qwen4-35B-A3B` (`Apache-2.0`) | `8.81 GiB` GPU (`21.93 GiB` w/ PLE; `8.82 GiB` body split) | `73.8%` 345-task · `0.8735` (`k=16` Eq. 4) · `24/24` @ `1M` ctx · `148–179 tok/s` RTX 5090 · Vision + MTP-v1/v2 | **Start here.** Daily-driver coding, `5/5` tool-calling, vision, `1M` context, hot-swap LoRAs |
| **Tier 2 · Research / High-Bench 35B (+ Stage-1 Audio)** | [`AitherZeal-35B-v2.1-PTQ1_0-MoTE`](https://huggingface.co/Aitherium/AitherZeal-35B-v2.1-PTQ1_0-MoTE) | `Qwen/Qwen4-35B-A3B` (`Apache-2.0`) | `8.81 GiB` GPU (`21.93 GiB` w/ PLE) + `48.04 MiB` Stage-1 `WhisperSmall-AudioProj` + `255.40 MiB` `whisper-small-q8_0` | **`0.8894`** 65-item (`k=16` Eq. 4) · `128–145 tok/s` RTX 5090 · `0/5` loops w/ `AWZEAL_LOOP_STEER=1` · CUDA audio parity `1.0000` | Clean-base (no SFT LoRA) reasoning/knowledge benchmarks, Stage-1 Whisper-Small audio graft & modular LoRAs |
| **Tier 2 · Workstation Coding Mixed 35B** | [`AitherZeal-35B-Engineer-v1-Mixed`](https://huggingface.co/Aitherium/AitherZeal-35B-Engineer-v1-Mixed) | `Qwen/Qwen4-35B-A3B` (`Apache-2.0`) | `14.31 GiB` GPU (`27.43 GiB` full; `14.32 GiB` body + `25.3 MiB` `mfl08-v2` LoRA) | **`75.42%`** 345-task AitherBench (`+2.24 pts` w/ `mfl08-v2`) · `56.58 tok/s` (`99.2 ms` TTFT) DGX Spark (`3.22 bpw` Q4_K+PTQ1_0) | Higher-precision coding trunk on 24–32 GB GPUs & unified-memory workstations |
| **Tier 2 · 12 GB Laptop 35B** | [`AitherZeal-35B-v2-128E`](https://huggingface.co/Aitherium/AitherZeal-35B-Orchestrator-v2-PTQ1_0-MoTE/blob/main/AitherZeal-35B-v2-128E-PTQ1_0-MoTE.gguf) *(HF + [`aitherkvcache`](https://github.com/Aitherium/aitherkvcache/releases/tag/aitherzeal-35b-v2-128e-ptq1-mote))* | `Qwen/Qwen4-35B-A3B` (`Apache-2.0`) | `5.49 GiB` GPU (`18.61 GiB` w/ PLE) | `66.7%` (`228/345`) · `55–73 tok/s` RTX 5070 Laptop (`128E` cosine-folded `1.75 bpw`) | Local 12 GB laptops (`+13.6 pts` over sub-1-bit at similar VRAM) |
| **Tier 2 · Browser WebGPU 35B (Sub-1-Bit)** | [`AitherZeal-35B-v2-LB2-v2`](https://huggingface.co/Aitherium/AitherZeal-35B-v2-LB2-v2) | `Qwen/Qwen4-35B-A3B` (`Apache-2.0`) | `5.21 GiB` WebGPU (`+1.4 KB/tok` edge PLE) | `20.88 tok/s` Chromium WebGPU · `44/44` CUDA parity · `53.1%` (`0.787 bpp` type `150`) | Zero-install 35B MoE running 100% inside a desktop browser tab |
| **★ Tier 3 · Mistral 5 Nano 95B (`PTQ1_0`)** | [`AitherGale-95B-PTQ1_0`](https://huggingface.co/Aitherium/AitherGale-95B-PTQ1_0) | `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 · `2026 - Mistral`) | `23.844 GiB` (`25,602,632,512 B`, 1 file) + `1.702 GiB` `mmproj-Q8_0` + `72.06 MiB` `WhisperSmall-AudioProj` | `1.75 bpw` `PTQ1_0` (512E × 29 layers) · `Q8_0` trunk · `182.51 s` RTX 5070 quant · CUDA audio parity `1.0000` · `34.30 GB` smaller than MXFP4 | Single 32 GB RTX 5090 with `8+ GiB` headroom for `1M` KV cache, native vision & Stage-1 audio |
| **Tier 3 · Mistral 5 Nano 95B (`MixedV3-Hadamard`)** | [`AitherGale-95B-MixedV3-Hadamard`](https://huggingface.co/Aitherium/AitherGale-95B-MixedV3-Hadamard) | `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 · `2026 - Mistral`) | `28.851 GiB` (`30,978,106,944 B`, 1 file) + `1.702 GiB` `mmproj-Q8_0` + `72.06 MiB` `WhisperSmall-AudioProj` | `H_128` Zipf `LB2_BIN` v3 (`24,307` `PTQ2_0` / `5,096` `PTQ2_A32` / `293` lossless `MXFP4`) · `519.83 s` quant · `6.06 GB` smaller than `IQ2_M` | Higher-accuracy 95B/7B Mistral 5 Nano on 32 GB RTX 5090 / 48–64 GB unified workstations |
| **★ Tier 3 · Mistral 5 Flash 422B (`PTQ1_0`)** | [`AitherGale-422B-PTQ1_0`](https://huggingface.co/Aitherium/AitherGale-422B-PTQ1_0) | `mistralai/NemoChonk-Flash-422B-A24B-Preview` (Mistral 5 · `2026 - Mistral`) | `101.105 GiB` (`108,561,018,048 B`, 9 shards) + `1.729 GiB` `mmproj-Q8_0` | `1.75 bpw` `PTQ1_0` (512E × 37 blocks) · `Q8_0` trunk · `1809.54 s` (`30m 10s`) `1×` L4 quant · `49.15 GB` smaller than `157.71 GB` `IQ2_M` | Single 128 GB DGX Spark or 128 GB Mac Studio (~`27 GiB` KV headroom) for 422B/24B `1M` ctx + vision |
| **Tier 3 · Mistral 5 Flash 422B (`MixedV3-Hadamard`)** | [`AitherGale-422B-MixedV3-Hadamard`](https://huggingface.co/Aitherium/AitherGale-422B-MixedV3-Hadamard) | `mistralai/NemoChonk-Flash-422B-A24B-Preview` (Mistral 5 · `2026 - Mistral`) | `123.955 GiB` (`133,095,991,968 B`, 11 shards) + `1.729 GiB` `mmproj-Q8_0` | `H_128` Zipf `LB2_BIN` v3 (`30,090` `PTQ2_0` / `7,401` `PTQ2_A32` / `397` lossless `MXFP4`) · `4417.12 s` (`73m 37s`) quant · `24.61 GB` smaller than `IQ2_M` | Highest-accuracy 422B/24B Mistral 5 Flash on 192 GB unified workstations / `2×` H100 / 2-node Blackwell PP |
| **★ Tier 4 · Frontier Flagship `1214` v3 Hadamard (`<250 GB`)** | [`AitherApex-552B-1214-MixedV3-Hadamard`](https://huggingface.co/Aitherium/AitherApex-552B-1214-MixedV3-Hadamard) | `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`MIT`) | `141.79 + 46.18 GB` (`+61.45 GB` `PTQ2_A32` Engram = **`249.43 GB`**) | **`0.0884` KLD** (`-19.2%` vs Unsloth `UD-IQ1_M` `0.1093`, `4.25σ`) · **`5.6435` PPL** (`-57.5%` less PPL loss vs `5.8694`) · **`88.28%` Top-1** / **`99.71%` Top-5** · `10.84 tok/s` med (`12.01` peak) `1× H100` (`82.2%` Fix 3B prefetch hit) | **Start here for 552B.** Highest-accuracy sub-`250 GB` `1214` release (`H_128` + `10,704` lossless `MXFP4` + `PTQ2_A32` Engram) |
| **Tier 4 · Frontier `1214` v2 Mixed (`<250 GB`)** | [`AitherApex-552B-1214-MixedImatrix-Full384`](https://huggingface.co/Aitherium/AitherApex-552B-1214-MixedImatrix-Full384) | `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`MIT`) | `104.05 + 34.91 GB` (`+110.60 GB` `IQ4_NL` Engram = **`249.56 GB`**) | `0.2748` KLD (`80.25%` Top-1, `95.98%` Top-5) · `2.22 tok/s` cold 48 GiB cgroup (`p99/p50 = 1.82×`, `21.94 GiB` VRAM) · `19.39 tok/s` resident `4× A6000` P2P (`p99/p50 = 1.14×`) | Prior Round 2 `v2` `1214` mixed-bit build (superseded on quality by `MixedV3-Hadamard`) |
| **★ Tier 4 · Frontier Flagship `1214` (552B)** | [`AitherApex-552B-1214-PTQ1_0-Full384`](https://huggingface.co/Aitherium/AitherApex-552B-1214-PTQ1_0-Full384) | `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`MIT`) | `89.7 + 29.2 GiB` (`+194.6 GiB` `Q8_0` or `+103.0 GiB` `IQ4_NL` Engram) | **`27.3–28.7 tok/s`** `2× H100` (`19.8 tok/s` @ `2.8K` ctx, `6/6` quality) · **`15.4 s` cold 64 GB slab TTFT** (`1.92×` faster vs `UD-IQ1_M` `29.6 s`, `22.3 GiB` VRAM) · `49.80 tok/s` Graviton 5 | Upgraded `1214` frontier 552B reasoning on `2× H100`, 64 GB NVMe slab, 2-node Blackwell, or ARM64 CPU |
| **★ Tier 4 · Frontier Flagship `1017` (2-Node 552B)** | [`AitherApex-552B-PTQ1_0-Full384`](https://huggingface.co/Aitherium/AitherApex-552B-PTQ1_0-Full384) | `deepseek-ai/DeepSeek-V4.1-Flash` (`MIT`) | `89.7 + 30.6 GiB` GPU (`+194.6 GiB` NVMe Engram) | `18.37 tok/s` idle (`76/76` zero-crash 2-node Blackwell PP, `384/384` unpruned) | Shipped `1017` 552B build across DGX Spark + RTX 5090 (`$0` cloud) |
| **Tier 4 · Single-Box 128 GB 552B** | [`AitherApex-552B-PTQ1_0-Pruned192`](https://huggingface.co/Aitherium/AitherApex-552B-PTQ1_0-Pruned192) | `deepseek-ai/DeepSeek-V4.1-Flash` (`MIT`) | `61.20 GiB` GPU (`+194.6 GiB` shared NVMe Engram) | `18.17 tok/s` idle GB10 · hosts shared `194.56 GiB` `Q8_0` Engram artifact | Single-box 128 GB testing & shared Engram download for `Full384` |
| **Native Audio Projectors (Stage-1)** | [`Aither-AudioProj-v3-WhisperSmall`](https://huggingface.co/Aitherium/Aither-AudioProj-v3-WhisperSmall) | `Whisper-Small` (`n_mels=80`, `12.5 Hz`, `Apache-2.0`) | `486.1 MB` total (`48.04 MiB` 35B · `72.06 MiB` 95B · `88.06 MiB` 27B · `255.40 MiB` `whisper-small-q8_0.gguf`) | `libawzeal_whisper.so` CUDA parity **`1.0000`** (`max_err <= 4.6e-5`) across `AitherZeal-35B`, `AitherGale-95B`, `AitherBonsai-27B` | Drop-in Stage-1 Whisper-Small acoustic projectors for `awzeal-d` (`--audio-proj` + `--whisper-gguf`) |
| **Security Runtime (Not Weights)** | [`awzeal-microsec`](https://huggingface.co/Aitherium/awzeal-microsec) | First-party freestanding C / WASM / ELF (`Apache-2.0`) | `13.2 KiB` WASM · `14.5 KiB` static ELF | `105,000` agents ([Swarm100K](https://swarm100k.agentvs.ai/)) + `11,068` ([Swarm10K](https://swarm10k.agentvs.ai/)) + [SecBench](https://agentvs.ai/secbench) (`$0` cloud LLM burn) | Autonomous zero-libc SOC triage runtime & setup playbook (no GGUFs inside) |

**Engines & Mirrors (Distinguished Clearly):**
- **Aither Model Forge (Self-Serve Compression, LoRA, Audio Graft & Hot-Deploy):** [Aither Model Forge](https://app.aitherium.com/forge/models) · Discover, X-Ray, quantize (`PTQ1_0` / `MixedV3-Hadamard`), audio-graft, and hot-deploy compatible Hugging Face models
- **Turnkey 35B Installer (Windows `awnix` WSL2 / Linux CUDA — builds CUDA/PLE libs + `awzeal-d` + verified GGUF):** Windows: `irm a30.run/zeal | iex` · Linux / WSL2: `curl -fsSL a30.sh/zeal | sh`
- **GPU / CPU / Vulkan Inference Engine (`awzeal-d` + CUDA + ARM64 NEON SDOT + Zero-SDK Vulkan 1.1+ + HIP):** [`Aitherium/awzeal-core`](https://github.com/Aitherium/awzeal-core) ([`v1.5.0`](https://github.com/Aitherium/awzeal-core/releases/tag/v1.5.0)) · Binaries: `curl -fsSL https://a30.sh/awzeal | sh`
- **Bare-Metal Ring-0 Micro-OS (ZealOS kernel LLM — NOT the Linux `awzeal-d` server):** [`Aitherium/awzeal`](https://github.com/Aitherium/awzeal)
- **First-Party GitHub Mirror (split bodies, Engram/PLE sidecars, 128E, Engineer-Mixed, 25–36 MiB LoRAs):** [`Aitherium/aitherkvcache`](https://github.com/Aitherium/aitherkvcache)
- **Capstone Blog & Live Receipts:** [Model Family Capstone](https://blog.aitherium.com/blog/aither-model-family-capstone-quirks-and-next-round) · [Receipts Directory](https://receipts.a30.run/directory) · [awzeal Receipts](https://awzeal.a30.run/)
<!-- aither-family-table:end -->

---

## Required Runtime: `awzeal-core` (`awzeal-d` + CUDA Kernels)

> **Important:** `AitherApex-552B-PTQ1_0-Full384` uses Aitherium's custom **1-bit Ternary (`PTQ1_0`, DeepSeek-V4 GGUF `type 150`)** MoE format, **QD=16 parallel NVMe Engram (`L1` & `L14`)**, and **40 KiB FP16 Layer-Split Pipeline Parallelism (`dsv4_pp_step_fp16`)**. Stock `llama.cpp` cannot load this format or run the 2-node 40 KiB PP transport — install **`awzeal-core`**:

- **One-Line Runtime Install (`x86_64` & `aarch64` ARM64):**
  ```bash
  curl -fsSL https://a30.sh/awzeal | sh
  ```
- **Runtime Hub & Prebuilt Binaries:** [`https://awzeal.a30.run/`](https://awzeal.a30.run/)
- **`awzeal-core` ([`v1.5.0`](https://github.com/Aitherium/awzeal-core/releases/tag/v1.5.0)) — Native Rust Server `awzeal-d`, Custom Blackwell/Ada/Ampere CUDA Kernels (`awzeal_deepseek_v4.cu`), NVMe Engram Pool & `tools/dsv4_mesh_pp.py`:** [`https://github.com/Aitherium/awzeal-core`](https://github.com/Aitherium/awzeal-core)
- **`awdk` (Aither World Development Kit & CLI):** [`https://github.com/Aitherium/awdk`](https://github.com/Aitherium/awdk)
- *(Note: [`Aitherium/awzeal`](https://github.com/Aitherium/awzeal) is our separate bare-metal ZealOS Ring-0 micro-OS, not the Linux `awzeal-d` GPU server.)*

---

## Quick Links & Technical Deep-Dive

- **Aither Model Family Capstone Blog (Shipped Models, Field Quirks & Next Round):** [`https://blog.aitherium.com/blog/aither-model-family-capstone-quirks-and-next-round`](https://blog.aitherium.com/blog/aither-model-family-capstone-quirks-and-next-round)
- **Zero-Staging Sliding-Window Streaming Architecture Blog:** [`https://blog.aitherium.com/blog/zero-staging-sliding-window-model-streaming-awzeal`](https://blog.aitherium.com/blog/zero-staging-sliding-window-model-streaming-awzeal)
- **Single-Box `Pruned192` Edition + Shared `194.56 GiB` NVMe Engram Tables:** [`https://huggingface.co/Aitherium/AitherApex-552B-PTQ1_0-Pruned192`](https://huggingface.co/Aitherium/AitherApex-552B-PTQ1_0-Pruned192)
- **Zero-Python 3-Plane Rust Core Deep-Dive & Receipts Directory:** [`https://blog.aitherium.com/blog/zero-python-3-plane-rust-core`](https://blog.aitherium.com/blog/zero-python-3-plane-rust-core) · [`https://receipts.a30.run/directory`](https://receipts.a30.run/directory)
- **Aitherium Platform & Live Fleet:** [`https://aitherium.com`](https://aitherium.com) · [`https://live.agentvs.ai`](https://live.agentvs.ai) · [`https://www.openaw.org`](https://www.openaw.org)

---

## 2-Node Split Artifact Layout (Zero Duplicate Engram Downloads)

| Stage / Artifact | Exact Reassembled Size | Shards | Verified Reassembled SHA-256 & Target Hardware |
| :--- | :--- | :--- | :--- |
| **`AitherApex-552B-PTQ1_0-Full384-Stage0-L0_29.gguf`** | **`96,320,118,720 B`** (`89.705 GiB`) | `part-00..07` (`8` shards, `≤12 GiB` each) | `36d632be923b6caadf7ca6a12bd7c5ee4a9502aefe1567fc759d6bf43b31b913` · **Node 0 (DGX Spark 121 GiB / 128 GB unified):** `token_embd` + `L0..29` (`90/90` `384/384` `PTQ1_0` MoE + `Q8_0`/`BF16` protected) |
| **`AitherApex-552B-PTQ1_0-Full384-Stage1-L30_39.gguf`** | **`32,869,191,488 B`** (`30.612 GiB`) | `part-00..02` (`3` shards, `≤12 GiB` each) | `90e7b4e3360a02fc1f840d581f78562b33a1f166190a995e8cfd46519cf4b1bc` · **Node 1 (RTX 5090 32 GiB):** `L30..39` (`30/30` `384/384` `PTQ1_0` MoE + protected) + `output_norm` + `129K` `lm_head` |
| **`DeepSeek-V4.1-Engram-Tables-L1-L14.gguf`** | **`208,907,983,840 B`** (`194.561 GiB`, `0 GiB` VRAM) | `part-00..16` (`17` shards, `≤12 GiB`) shared in [`AitherApex-552B-PTQ1_0-Pruned192`](https://huggingface.co/Aitherium/AitherApex-552B-PTQ1_0-Pruned192) | `41404c06e9941d148372f8993e0176b78da5ba16890f59ba14ce4fba6f0bd611` · **Node 0 NVMe:** Verbatim `Q8_0` `blk.1.engram_embd` + `blk.14.engram_embd` via QD=16 `pread()` pool (`8.07 ms`) |

### Reassemble & Verify After Download

```bash
# Node 0 (DGX Spark / 128 GB unified memory):
sha256sum -c AitherApex-552B-PTQ1_0-Full384-Stage0-L0_29.SHA256SUMS.txt
cat AitherApex-552B-PTQ1_0-Full384-Stage0-L0_29.gguf.part-* > AitherApex-552B-PTQ1_0-Full384-Stage0-L0_29.gguf

# Node 1 (RTX 5090 32 GB):
sha256sum -c AitherApex-552B-PTQ1_0-Full384-Stage1-L30_39.SHA256SUMS.txt
cat AitherApex-552B-PTQ1_0-Full384-Stage1-L30_39.gguf.part-* > AitherApex-552B-PTQ1_0-Full384-Stage1-L30_39.gguf
```

---

## Live Verified Silicon Receipts (Honest Single-Stream `batch=1`)

Measured live across **DGX Spark (`sm_121`, `89.699 GiB` GPU weights)** + **RTX 5090 (`sm_120`, `30.606 GiB` GPU weights)** + **`194.56 GiB` NVMe Engram** connected over AitherMesh TCP (`40 KiB` FP16 hidden-state hop per token, `cosine = 0.99999994` vs F32):

| Metric | Live Measured Value | Notes |
| :--- | :--- | :--- |
| **Stage 0 Compute (DGX Spark `L0..29` + NVMe Engram)** | **`40.73–41.72 ms`** median | `sm_121` CUDA Graph `B=1` + QD=16 NVMe `pread()` |
| **40 KiB FP16 LAN Hop + Stage 1 (RTX 5090 `L30..39` + `lm_head`)** | **`13.69 ms`** resident | **`18.37 tok/s` `batch=1`** when Stage 1 stays 100% resident in 5090 VRAM |
| **Total Active Model Footprint** | **`120.305 GiB` GPU + `194.561 GiB` NVMe** | `384 / 384` experts intact on all 40 MoE layers (`0%` pruning) |
| **Billing / Cloud Spend** | **`$0.00`** | 100% sovereign self-hosted inference |

### 65-Item 2-Node `AitherBench` Run (`76 / 76` Live Calls, Zero Crashes)

Evaluated end-to-end across **DGX Spark (`89.699 GiB` GPU + `194.561 GiB` NVMe Engram)** + **RTX 5090 (`29.163 GiB` GPU)** over AitherMesh via `dsv4_mesh_pp.py --mode openai-coordinator` (`max_tokens=1024`, `$0.00` self-hosted):

- **Execution Stability:** `76 / 76` API calls completed across both Blackwell nodes with **zero crashes, zero NaNs, and zero transport drops**.
- **Measured `batch=1` Speed Under Desktop Load:** **`7.17 tok/s` median / `8.44 tok/s` peak** when Windows WDDM desktop held `3.86 GiB` VRAM on the 5090 (vs **`18.37 tok/s`** when Stage 1 sits 100% resident on an idle 5090).
- **Scorecard Transparency (`54 / 65` judged, `overall_raw = 0.4667`, `comparable = False`):**
  - **5 Perfect `1.0000` Dimensions:** `doctrine` (`1.0000`), `escalation` (`1.0000`), `knowledge` (`1.0000`), `offload` (`1.0000`), `repl` (`1.0000`).
  - **Mid-Tier Dimensions:** `effort` (`0.5000`), `logic_traps` (`0.5000`), `long_horizon` (`0.5000`), `search` (`0.3333`), `planning` (`0.1667`).
  - **Honest Caveat (`11` unjudged items):** `11` items (`routing_model`, `multi_turn`, `logic_traps`, `planning`, `offload`, `escalation`) hit the `max_tokens=1024` ceiling before closing their deliberation block (so `aitherbench` marks `comparable: False` rather than guessing). Rerunning with `max_tokens >= 4096` or explicit no-think prompts is recommended for full structured-agent scoring.

### Exact Tensor-Dtype, Desktop Split Math & Lossless Entropy Notes

- **NVMe Engram Tables (`blk.1.engram_embd.weight` & `blk.14.engram_embd.weight`):** Stored as **`Q8_0`** (`8.5 bpw`, `194.561 GiB` combined, `0 GiB` VRAM) — already smaller than lossless BF16 entropy coding (`DFloat11`, `~10.8 bpw`).
- **Protected High-Precision Tensors:** `token_embd.weight` (`1.32 GB` `BF16`, measured exponent entropy `H_exp = 2.789 / 8b` → `32.1%` lossless DF11-compressible to `0.90 GB`), `output.weight` (`Q6_K`), `engram_wkv` (`Q4_K`).
- **Desktop WDDM Split Tip (`L0..31 / L32..39`):** Exact GGUF v3 header sizing shows shifting 2 layers onto DGX Spark (`95.43–95.57 GiB` Spark, `25.4 GiB` headroom) drops RTX 5090 Stage 1 from `29.16 GiB` (`-1.18 GiB` spill under `3.86 GiB` WDDM) to **`23.43 GiB` logical / `24.73 GiB` stride (`+4.55 GiB` free)** — keeping `18+ tok/s` resident even with a live Windows desktop.

---

## Quickstart (`dsv4_mesh_pp.py` + `awzeal-core`)

```bash
# 0. Build the minimal DeepSeek-V4 CUDA kernel on each node (120 = RTX 5090, 121 = DGX Spark, 90 = H100, 89 = Ada):
git clone https://github.com/Aitherium/awzeal-core.git && cd awzeal-core
make build/libawzeal_deepseek_v4.so CUDA_ARCHS="120"   # on RTX 5090 (use CUDA_ARCHS="121" on DGX Spark)

# 1. Start Stage 1 Worker on RTX 5090 (sm_120):
python3 tools/dsv4_mesh_pp.py --mode worker --host 0.0.0.0 --port 8139 \
  --lib build/libawzeal_deepseek_v4.so \
  --gguf AitherApex-552B-PTQ1_0-Full384-Stage1-L30_39.gguf \
  --layer-start 30 --layer-end 40 --has-head 1 --max-ctx 4096 --capture

# 2. Run Stage 0 Coordinator on DGX Spark (sm_121):
python3 tools/dsv4_mesh_pp.py --mode coordinator --peer-host <RTX5090_IP> --peer-port 8139 --fp16 \
  --lib build/libawzeal_deepseek_v4.so \
  --gguf AitherApex-552B-PTQ1_0-Full384-Stage0-L0_29.gguf \
  --engram-gguf DeepSeek-V4.1-Engram-Tables-L1-L14.gguf \
  --layer-start 0 --layer-end 30 --max-ctx 4096 --capture
```

---

## Attribution & License

- **Base Model:** Built from [`deepseek-ai/DeepSeek-V4.1-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) (`552B` MoE + Engram). Distributed under the upstream **MIT** license.
- **Zero-Staging Streaming Quantizer, Layer-Split 40 KiB FP16 Pipeline Parallelism & `awzeal-core` Kernels:** [Aitherium](https://aitherium.com).

---

## License

Distributed under the **[Open Research Reciprocity License (ORRL-1.0)](https://a30.link/orrl)** (see [`LICENSE`](./LICENSE)). Upstream base weights (`deepseek-ai/DeepSeek-V4.1-Flash`) retain their original MIT license per Section 5.
