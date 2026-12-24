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
  - pruning
  - aitherium
  - aitherapex
  - awzeal
  - local-ai
  - dgx-spark
---

# AitherApex-552B Pruned192 — Single-Box 128 GB 552B MoE (`61.201 GiB` GPU + Shared `194.561 GiB` NVMe Engram)

<!-- aither-nav-banner:start -->
> **📦 Legacy `1017` Pruned-192 Build (+ Shared `1017` NVMe Engram Host):** Kept live for `128 GB` single-box testing and the shared `1017` `Q8_0` Engram download. For new `552B` deployments, use the unpruned `1214` flagships:
> - **Best accuracy (`0.0884` KLD):** [`AitherApex-552B-1214-MixedV3-Hadamard`](https://huggingface.co/Aitherium/AitherApex-552B-1214-MixedV3-Hadamard)
> - **Fastest `1214` / 64 GB slab:** [`AitherApex-552B-1214-PTQ1_0-Full384`](https://huggingface.co/Aitherium/AitherApex-552B-1214-PTQ1_0-Full384)
<!-- aither-nav-banner:end -->

> **Role in the Aither Model Family (Tier 3 — Single-Box `128 GB` `552B` Edition + Shared Engram Host · `1017` Release):** Fits `192/384` jointly pruned experts on a single `128 GB` unified-memory box (`18.17 tok/s` idle GB10) and hosts the shared immutable **`194.561 GiB` `Q8_0` NVMe Engram tables** reused by our unpruned `1017` build [`AitherApex-552B-PTQ1_0-Full384`](https://huggingface.co/Aitherium/AitherApex-552B-PTQ1_0-Full384). **Looking for the upgraded `1214` Frontier Flagship (`2× H100`, 64 GB `io_uring` NVMe slab, Graviton 5 CPU, & live `BF16` KLD head-to-head)?** See [`AitherApex-552B-1214-PTQ1_0-Full384`](https://huggingface.co/Aitherium/AitherApex-552B-1214-PTQ1_0-Full384). For daily-driver single-GPU agentic coding & tool-calling, use our **★ Production Workstation Flagship [`AitherZeal-35B-Orchestrator-v2-PTQ1_0-MoTE`](https://huggingface.co/Aitherium/AitherZeal-35B-Orchestrator-v2-PTQ1_0-MoTE)**.

**`AitherApex-552B-PTQ1_0-Pruned192`** is Aitherium's single-box **552B-parameter [`deepseek-ai/DeepSeek-V4.1-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)** sparse Mixture-of-Experts model quantized with **Zero-Staging Sliding-Window 1-Bit Ternary (`PTQ1_0`, stored in GGUF `type 150` for `awzeal_deepseek_v4.cu` — distinct from `AitherZeal-35B`'s `type 143` `PTQ1_0` and `type 150` sub-1-bit `LB2`)** and **Joint `G × U × D` Frobenius Expert Pruning (`192 / 384` aligned experts per layer)** so the entire active model fits comfortably inside a **single 128 GB unified-memory desktop** (such as an NVIDIA DGX Spark GB10 or 128 GB Mac Studio) while streaming the verbatim **`194.561 GiB` Engram memory tables** from NVMe at **`8.07 ms`** per token.

---

<!-- aither-family-table:start -->
## Aither Model Family — Pick the Right Version

> **Local-First Ladder:** **Tier 1 `AitherBits` (`4B`)** · **Tier 2 `AitherCore Anima` (`3B`/`8B`/`14B` Living Weights Spine)** · **Tier 2 `AitherZeal` (`35B` Workstation MoE)** · **Tier 3 `AitherGale` (`95B`/`422B` Mistral 5 · Preview)** · **Tier 4 `AitherApex` (`552B` Frontier)** — plus [`Aither-AudioProj-v3-WhisperSmall`](https://huggingface.co/Aitherium/Aither-AudioProj-v3-WhisperSmall) & [Aither Model Forge](https://app.aitherium.com/forge/models).

- **Best Daily-Driver Coding & Agent Workstation (`12–32 GB` GPU):** [`AitherZeal-35B-Orchestrator-v2-PTQ1_0-MoTE`](https://huggingface.co/Aitherium/AitherZeal-35B-Orchestrator-v2-PTQ1_0-MoTE) (`8.81 GiB` GPU, `148–179 tok/s` RTX 5090, `5/5` tools, vision, `1M` ctx) — or [`AitherZeal-35B-Engineer-v1-Mixed`](https://huggingface.co/Aitherium/AitherZeal-35B-Engineer-v1-Mixed) (`75.42%` highest 35B coding accuracy on `24–32 GB` GPUs).
- **Best Western Dense Living-Weights Architecture (`Anima` · `6–12 GB` Laptop/Enterprise, `Ministral-3` + Native Pixtral Vision & Whisper Audio):** [`AitherCore Anima 14B`](https://huggingface.co/Aitherium/AitherCore-14B-Hadamard-PTQ2_A32) (`6.04 GiB` Spine v3 + Pixtral `mmproj` + Whisper-Small `AudioProj` + Omni LoRA, `42.45 tok/s` `batch=1` RTX 5070 Laptop, zero PyTorch — [Omni Receipts](https://omni.a30.run/) · [Read Anima](https://blog.aitherium.com/blog/sleep-wake-spine-consolidation-and-world-model-halting/)) — or [`AitherCore Anima 8B`](https://huggingface.co/Aitherium/AitherCore-8B-Hadamard-PTQ2_A32) / [`AitherCore Anima 3B`](https://huggingface.co/Aitherium/AitherCore-3B-Hadamard-PTQ2_A32).
- **Best Phone / Edge / Laptop Skydive (`2–6 GB`):** [`AitherBits-4B-v3-Omni`](https://huggingface.co/Aitherium/AitherBits-4B-v3-Omni) (Native Voice + Vision + `<1.5s` Skydive GUI Grounder, `41.25–84.38 tok/s` RTX 5070, `10/10` GUI JSON/schema) or [`AitherBits-4B-v2-PTQ1_0`](https://huggingface.co/Aitherium/AitherBits-4B-v2-PTQ1_0) (WebGPU / `31.2 KB` WASM / Vulkan).
- **Best Frontier 552B (`1×/2× H100`, 2-Node Blackwell, 192–256 GB):** [`AitherApex-552B-1214-MixedV3-Hadamard`](https://huggingface.co/Aitherium/AitherApex-552B-1214-MixedV3-Hadamard) (`0.0884` KLD / `88.28%` Top-1 flagship) or [`AitherApex-552B-1214-PTQ1_0-Full384`](https://huggingface.co/Aitherium/AitherApex-552B-1214-PTQ1_0-Full384) (fastest `27.3–28.7 tok/s` `2× H100` / `49.8 tok/s` Graviton 5).
- **Mistral 5 MoE (`AitherGale` 95B / 422B — Preview / Research Only):** Prefer `MixedV3-Hadamard` (`awzeal-core` `LB2_BIN` preview pending `nemochonk` runtime). Avoid `AitherGale-*-PTQ1_0` for daily coding (uncalibrated RTN ternary research artifact); for stock `llama.cpp` / `ocak` on Mistral 5 today, use upstream `MXFP4` / `IQ2_M`.

| Tier & Role | Model (Hugging Face / Mirror) | Status & Runtime | Base Model | Footprint | Headline Receipt (`B=1`, `$0` Local) | Best For |
|---|---|---|---|---|---|---|
| **★ Tier 1 · Native Omni Edge 4B** | [`AitherBits-4B-v3-Omni`](https://huggingface.co/Aitherium/AitherBits-4B-v3-Omni) | **✅ Production** · `awzeal-core v1.6.0` | `Qwen/Qwen3.5-4B` (`Apache-2.0`) | `1.40 GiB` base (`1.91 GiB` Voice+Vision+GUI, `0` PLE) | `41.25–84.38 tok/s` (`6.3 GiB` free VRAM) RTX 5070 · `10/10` GUI JSON (`760–1,455 ms`) · verbatim 16 kHz speech (`616–884 ms`) | **Start here for 4B.** Native voice + vision + `<1.5s` Skydive GUI grounder on phones & laptops |
| **Tier 1 · Universal Browser & Edge 4B** | [`AitherBits-4B-v2-PTQ1_0`](https://huggingface.co/Aitherium/AitherBits-4B-v2-PTQ1_0) | **✅ Production** · WebGPU / WASM / `awzeal-core` | `Qwen/Qwen3.5-4B` (`Apache-2.0`) | `2.39 GiB` (`0` PLE) | `51.02 tok/s` WebGPU · `222 MiB` RAM in `31.2 KB` WASM · `6.36 tok/s` Zero-SDK Vulkan v2 | CPU-only browsers, phones, low-RAM devices, AMD/Intel/Apple Vulkan GPUs |
| **★ Tier 2 · `Anima` Living Weights 14B (Spine v3 + Omni)** | [`AitherCore Anima 14B`](https://huggingface.co/Aitherium/AitherCore-14B-Hadamard-PTQ2_A32) | **✅ Production** · `awzeal-core v1.6.0` | `mistralai/Ministral-3-14B-Instruct-2512-BF16` (`Apache-2.0`) | `6.04 GiB` (`Spine v3`) + `446 MiB` Pixtral + `88 MiB` AudioProj + `233 MiB` Omni LoRA | **`42.45 tok/s`** `B=1` (`1,610 MiB` free VRAM) RTX 5070 · Pixtral GUI `2/2` · verbatim 16 kHz speech (`1.0–1.4s`) · Sleep-Wake `+14.06 pp` | **Start here for `Anima` (Western Apache-2.0 Living Weights + Omni).** Pixtral Vision + Whisper Audio + certified cartridges (`8–12 GB` GPUs) |
| **Tier 2 · `Anima` Living Weights 8B (Spine + Omni)** | [`AitherCore Anima 8B`](https://huggingface.co/Aitherium/AitherCore-8B-Hadamard-PTQ2_A32) | **✅ Production** · `awzeal-core v1.6.0` | `mistralai/Ministral-3-8B-Instruct-2512-BF16` (`Apache-2.0`) | `3.98 GiB` (`Mixed`) + `435 MiB` Pixtral + `60 MiB` AudioProj + `128 MiB` Omni LoRA | `765 tok/s` prefill · `51–52 tok/s` text / `4.2 GiB` free VRAM Omni on RTX 5070 · Pixtral GUI `2/2` · `4/5` audio | Fast `6–8 GB` laptop GPU `Anima` dense spine + Pixtral Vision + Whisper Audio |
| **Tier 2 · `Anima` Edge 3B (Spine + Omni)** | [`AitherCore Anima 3B`](https://huggingface.co/Aitherium/AitherCore-3B-Hadamard-PTQ2_A32) | **✅ Production** · `awzeal-core v1.6.0` | `mistralai/Ministral-3-3B-Instruct-2512-BF16` (`Apache-2.0`) | `1.77 GiB` (`Mixed`) + `427 MiB` Pixtral + `28 MiB` AudioProj + `47 MiB` Omni LoRA | `117.4 tok/s` text · `~3.4 GiB` full Omni VRAM · Pixtral GUI `2/2` (`1,479 ms`) · `4/5` audio | Ultra-light Western edge & mobile `Anima` devices with native Vision + Audio |
| **★ Tier 2 · Flagship Workstation 35B** | [`AitherZeal-35B-Orchestrator-v2-PTQ1_0-MoTE`](https://huggingface.co/Aitherium/AitherZeal-35B-Orchestrator-v2-PTQ1_0-MoTE) | **✅ Production** · `awzeal-core` | `Qwen/Qwen4-35B-A3B` (`Apache-2.0`) | `8.81 GiB` GPU (`21.93 GiB` w/ PLE; `5.49 GiB` `128E` laptop variant) | `73.8%` 345-task · `0.8735` (`k=16` Eq. 4) · `24/24` @ `1M` ctx · `148–179 tok/s` RTX 5090 · Vision + MTP | **Start here for 35B.** Daily-driver coding, `5/5` tools, vision, `1M` context, `12–32 GB` GPUs |
| **★ Tier 2 · Coding Mixed 35B (Best 35B Coding)** | [`AitherZeal-35B-Engineer-v1-Mixed`](https://huggingface.co/Aitherium/AitherZeal-35B-Engineer-v1-Mixed) | **✅ Production** · `awzeal-core` | `Qwen/Qwen4-35B-A3B` (`Apache-2.0`) | `14.31 GiB` GPU (`27.43 GiB` full + `25.3 MiB` `mfl08-v2` LoRA) | **`75.42%`** 345-task AitherBench (`+2.24 pts` w/ `mfl08-v2`) · `56.58 tok/s` (`99.2 ms` TTFT) DGX Spark | Highest-precision 35B coding trunk on 24–32 GB GPUs & unified-memory workstations |
| **Tier 2 · Clean-Base Research 35B (+ Audio)** | [`AitherZeal-35B-v2.1-PTQ1_0-MoTE`](https://huggingface.co/Aitherium/AitherZeal-35B-v2.1-PTQ1_0-MoTE) | **✅ Verified** · `awzeal-core` | `Qwen/Qwen4-35B-A3B` (`Apache-2.0`) | `8.81 GiB` GPU (`21.93 GiB` w/ PLE) + `48.04 MiB` Stage-1 AudioProj | **`0.8894`** 65-item (`k=16` Eq. 4) · `128–145 tok/s` RTX 5090 · `0/5` loops · CUDA audio parity `1.0000` | Clean-base (no SFT LoRA) reasoning benchmarks, audio graft & custom LoRA training |
| **Tier 2 · Browser WebGPU 35B (Sub-1-Bit)** | [`AitherZeal-35B-v2-LB2-v2`](https://huggingface.co/Aitherium/AitherZeal-35B-v2-LB2-v2) | **✅ Verified** · Browser WebGPU | `Qwen/Qwen4-35B-A3B` (`Apache-2.0`) | `5.21 GiB` WebGPU (`+1.4 KB/tok` edge PLE) | `20.88 tok/s` Chromium WebGPU · `44/44` CUDA parity · `53.1%` (`0.787 bpp` type `150`) | Zero-install 35B MoE inside a desktop browser tab (on local GPUs use `Orchestrator` / `128E`) |
| **Tier 3 · Mistral 5 Nano 95B (`MixedV3-Hadamard`)** | [`AitherGale-95B-MixedV3-Hadamard`](https://huggingface.co/Aitherium/AitherGale-95B-MixedV3-Hadamard) | **🧪 Preview** · `awzeal-core` `LB2_BIN` (pending `nemochonk`) | `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`2026 - Mistral`) | `28.85 GiB` + `1.70 GiB` Vision + `72.1 MiB` AudioProj | `H_128` + `24,307` `PTQ2_0` + `5,096` `PTQ2_A32` + `293` lossless `MXFP4` (**0 ternary experts**) | Preferred `95B` compression once `nemochonk` lands in `awzeal-core` (*not for stock `llama.cpp`/`ocak`*) |
| **Tier 3 · Mistral 5 Flash 422B (`MixedV3-Hadamard`)** | [`AitherGale-422B-MixedV3-Hadamard`](https://huggingface.co/Aitherium/AitherGale-422B-MixedV3-Hadamard) | **🧪 Preview** · `awzeal-core` `LB2_BIN` (pending `nemochonk`) | `mistralai/NemoChonk-Flash-422B-A24B-Preview` (`2026 - Mistral`) | `123.96 GiB` (`11` shards) + `1.73 GiB` Vision | `H_128` + Global Zipf `LB2_BIN` v3 mixed-bit (**0 ternary experts**) | Preferred `422B` compression once `nemochonk` lands in `awzeal-core` (192 GB / 2× H100) |
| **Tier 3 · Mistral 5 95B / 422B (`PTQ1_0` — Experimental)** | [`AitherGale-95B-PTQ1_0`](https://huggingface.co/Aitherium/AitherGale-95B-PTQ1_0) · [`AitherGale-422B-PTQ1_0`](https://huggingface.co/Aitherium/AitherGale-422B-PTQ1_0) | **⚠️ Experimental Research Only** | `mistralai/NemoChonk-{Nano-95B,Flash-422B}-Preview` | `23.84 GiB` (`95B`) · `101.11 GiB` (`422B`) | Uncalibrated unrotated `1.75 bpw` RTN ternary (`~44–47.5%` routed-expert RMSE on `95B`) | Quantization research only — **do NOT use for daily coding** (use `AitherZeal-35B`, `AitherCore-14B`, `MixedV3-Hadamard`, or upstream `MXFP4`/`IQ2_M`) |
| **★ Tier 4 · Frontier `1214` 552B (Best Accuracy)** | [`AitherApex-552B-1214-MixedV3-Hadamard`](https://huggingface.co/Aitherium/AitherApex-552B-1214-MixedV3-Hadamard) | **✅ Production** · `awzeal-core` | `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`MIT`) | `141.79 + 46.18 GB` + `61.45 GB` `PTQ2_A32` Engram = **`249.43 GB`** | **`0.0884` KLD** (`-19.2%` vs `UD-IQ1_M`) · **`88.28%` Top-1** · `10.84 tok/s` med `1× H100` | **Start here for 552B.** Highest-accuracy sub-`250 GB` `1214` flagship |
| **★ Tier 4 · Frontier `1214` 552B (Fastest `PTQ1_0`)** | [`AitherApex-552B-1214-PTQ1_0-Full384`](https://huggingface.co/Aitherium/AitherApex-552B-1214-PTQ1_0-Full384) | **✅ Production** · `awzeal-core` | `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`MIT`) | `89.7 + 29.2 GiB` (`+194.6 GiB` `Q8_0` or `+103.0 GiB` `IQ4_NL` Engram) | **`27.3–28.7 tok/s`** `2× H100` · **`15.4 s`** cold 64 GB slab TTFT · `49.80 tok/s` Graviton 5 | Fastest `1214` throughput on `2× H100`, 64 GB NVMe slab, 2-node Blackwell, or ARM64 CPU |
| **Tier 4 · Frontier `1214` v2 Mixed (Superseded)** | [`AitherApex-552B-1214-MixedImatrix-Full384`](https://huggingface.co/Aitherium/AitherApex-552B-1214-MixedImatrix-Full384) | **📦 Superseded** · use `MixedV3-Hadamard` | `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`MIT`) | `249.56 GB` (`IQ4_NL` Engram) | `0.2748` KLD (`80.25%` Top-1) · `19.39 tok/s` `4× A6000` | Archive / comparison only — superseded by `AitherApex-552B-1214-MixedV3-Hadamard` (`0.0884` KLD) |
| **Tier 4 · Legacy `1017` 552B (Superseded)** | [`AitherApex-552B-PTQ1_0-Full384`](https://huggingface.co/Aitherium/AitherApex-552B-PTQ1_0-Full384) · [`AitherApex-552B-PTQ1_0-Pruned192`](https://huggingface.co/Aitherium/AitherApex-552B-PTQ1_0-Pruned192) | **📦 Legacy `1017`** · use `1214` builds | `deepseek-ai/DeepSeek-V4.1-Flash` (`MIT`) | `120.3 GiB` (`Full384`) · `61.2 GiB` (`Pruned192` + shared `1017` Engram) | `18.37 tok/s` 2-node Blackwell (`Full384`) · `18.17 tok/s` GB10 (`Pruned192`) | Legacy `1017` base & shared `1017` Engram host — new deployments should use `1214` builds above |
| **Projectors & Security Runtime (Not Base LLMs)** | [`Aither-AudioProj-v3-WhisperSmall`](https://huggingface.co/Aitherium/Aither-AudioProj-v3-WhisperSmall) · [`awzeal-microsec`](https://huggingface.co/Aitherium/awzeal-microsec) | **✅ Production** · `awzeal-core v1.6.0` | `Whisper-Small` / `Whisper-v3` / Freestanding C-WASM | `48–97 MiB` Stage-1/2 projectors + `70 MiB` Omni LoRAs · `13.2 KiB` WASM | CUDA parity `1.0000` (`AudioProj` + `35B-128E`/`35B-v3` Stage-2) · `105K` agent swarm (`awzeal-microsec`) | Drop-in Stage-1/2 voice projectors + Omni LoRAs & zero-libc SOC triage runtime (not standalone LLMs) |

**Engines & Mirrors (Distinguished Clearly):**
- **Aither Model Forge (Self-Serve Compression, LoRA & Audio Graft):** [Aither Model Forge](https://app.aitherium.com/forge/models)
- **Turnkey 35B Installer (Windows `awnix` WSL2 / Linux CUDA):** Windows: `irm a30.run/zeal | iex` · Linux / WSL2: `curl -fsSL a30.sh/zeal | sh`
- **GPU / CPU / Vulkan Inference Engine (`awzeal-d` — CUDA/NEON/Vulkan/HIP):** [`Aitherium/awzeal-core`](https://github.com/Aitherium/awzeal-core) ([`v1.6.0`](https://github.com/Aitherium/awzeal-core/releases/tag/v1.6.0)) · `curl -fsSL https://a30.sh/awzeal | sh`
- **Bare-Metal Ring-0 Micro-OS (ZealOS kernel LLM — NOT Linux `awzeal-d`):** [`Aitherium/awzeal`](https://github.com/Aitherium/awzeal)
- **First-Party GitHub Mirror (split bodies, Engram/PLE sidecars, 128E, LoRAs):** [`Aitherium/aitherkvcache`](https://github.com/Aitherium/aitherkvcache)
- **Capstone Blog & Live Receipts:** [Model Family Capstone](https://blog.aitherium.com/blog/aither-model-family-capstone-quirks-and-next-round) · [Omni Receipts](https://omni.a30.run/) · [Receipts Directory](https://receipts.a30.run/directory) · [awzeal Receipts](https://awzeal.a30.run/)
<!-- aither-family-table:end -->

---

## Required Runtime: `awzeal-core` (`awzeal-d` + CUDA Kernels)

> **Important:** `AitherApex-552B` uses Aitherium's custom **1-bit Ternary (`PTQ1_0`, DeepSeek-V4 GGUF `type 150`)** MoE format and **QD=16 parallel NVMe Engram (`L1` & `L14`)**. Stock `llama.cpp` cannot load this format or stream the `194.56 GiB` NVMe Engram tables — install **`awzeal-core`**:

- **One-Line Runtime Install (`x86_64` & `aarch64` ARM64):**
  ```bash
  curl -fsSL https://a30.sh/awzeal | sh
  ```
- **Runtime Hub & Prebuilt Binaries:** [`https://awzeal.a30.run/`](https://awzeal.a30.run/)
- **`awzeal-core` ([`v1.5.0`](https://github.com/Aitherium/awzeal-core/releases/tag/v1.5.0)) — Native Rust Server `awzeal-d`, Custom Blackwell/Ada/Ampere CUDA Kernels (`awzeal_deepseek_v4.cu`), NVMe Engram Pool & 40 KiB FP16 PP:** [`https://github.com/Aitherium/awzeal-core`](https://github.com/Aitherium/awzeal-core)
- **`awdk` (Aither World Development Kit & CLI):** [`https://github.com/Aitherium/awdk`](https://github.com/Aitherium/awdk)
- *(Note: [`Aitherium/awzeal`](https://github.com/Aitherium/awzeal) is our separate bare-metal ZealOS Ring-0 micro-OS, not the Linux `awzeal-d` GPU server.)*

---

## Quick Links & Technical Deep-Dive

- **Aither Model Family Capstone Blog (Shipped Models, Field Quirks & Next Round):** [`https://blog.aitherium.com/blog/aither-model-family-capstone-quirks-and-next-round`](https://blog.aitherium.com/blog/aither-model-family-capstone-quirks-and-next-round)
- **Zero-Staging Sliding-Window Streaming Architecture Blog:** [`https://blog.aitherium.com/blog/zero-staging-sliding-window-model-streaming-awzeal`](https://blog.aitherium.com/blog/zero-staging-sliding-window-model-streaming-awzeal)
- **★ Frontier Flagship Unpruned `384/384` 2-Node Blackwell Edition (`Spark + RTX 5090`):** [`https://huggingface.co/Aitherium/AitherApex-552B-PTQ1_0-Full384`](https://huggingface.co/Aitherium/AitherApex-552B-PTQ1_0-Full384)
- **Zero-Python 3-Plane Rust Core Deep-Dive & Receipts Directory:** [`https://blog.aitherium.com/blog/zero-python-3-plane-rust-core`](https://blog.aitherium.com/blog/zero-python-3-plane-rust-core) · [`https://receipts.a30.run/directory`](https://receipts.a30.run/directory)
- **Aitherium Platform & Live Fleet:** [`https://aitherium.com`](https://aitherium.com) · [`https://live.agentvs.ai`](https://live.agentvs.ai) · [`https://www.openaw.org`](https://www.openaw.org)

---

## Modular Artifact Layout (Zero Duplicate Engram Downloads)

To stay well under Hugging Face's per-file limit (`≤12 GiB` shards) and let users share the immutable **`194.561 GiB` `Q8_0` Engram tables** across both `Pruned192` (single-box) and [`Full384`](https://huggingface.co/Aitherium/AitherApex-552B-PTQ1_0-Full384) (unpruned 2-node Pipeline Parallelism), this repository splits the model (`255.762 GiB` reassembled across two GGUFs, derived from the `278,631,497,824 B` unsplit source) into **two clean GGUF files**:

| Artifact | Exact Reassembled Size | Shards in Repo | Verified Reassembled SHA-256 & Purpose |
| :--- | :--- | :--- | :--- |
| **`AitherApex-552B-PTQ1_0-Pruned192-Weights.gguf`** | **`65,713,574,336 B`** (**`61.201 GiB`** / `65.71 GB`) | **`part-00..05`** (`6` shards, `≤12 GiB` each) | `fe4aba5e043774816b7ffb8ca8f12c52aac28f82152c54ebdfc5dbb123d004ff` · All 40 layers: `192/384` joint `G ∩ U ∩ D` `PTQ1_0` routed experts + `Q4_K`/`Q6_K` MLA attention, norms, routers, `BF16` `token_embd` (`1.32 GB`), `Q6_K` LM head (`61.195 GiB` GPU resident) |
| **`DeepSeek-V4.1-Engram-Tables-L1-L14.gguf`** | **`208,907,983,840 B`** (**`194.561 GiB`** / `208.91 GB`, `0 GiB` VRAM) | **`part-00..16`** (`17` shards, `≤12 GiB` each) | `41404c06e9941d148372f8993e0176b78da5ba16890f59ba14ce4fba6f0bd611` · Verbatim `Q8_0` `blk.1.engram_embd.weight` & `blk.14.engram_embd.weight` lookup tables (already `8.5 bpw` — smaller than lossless BF16 `DFloat11`, reusable across any V4.1 quant via `--engram-gguf`) |
| **`SHA256SUMS.txt` & `manifest.json`** | Metadata | Single files | Exact byte counts and SHA-256 checksums for every shard (`23/23` parts) and reassembled GGUF |

### Verify & Reassemble After Download

```bash
# 1. Verify all 23 shards before reassembly
sha256sum -c SHA256SUMS.txt

# 2. Reassemble GPU weights (61.201 GiB / 65,713,574,336 B)
cat AitherApex-552B-PTQ1_0-Pruned192-Weights.gguf.part-* > AitherApex-552B-PTQ1_0-Pruned192-Weights.gguf

# 3. Reassemble shared NVMe Engram tables (194.561 GiB / 208,907,983,840 B)
cat DeepSeek-V4.1-Engram-Tables-L1-L14.gguf.part-* > DeepSeek-V4.1-Engram-Tables-L1-L14.gguf
```

---

## Architecture Highlights

1. **Joint `G × U × D` Expert Pruning (`192 / 384` per layer, `min=192, max=192, mean=192.0`):**
   - Naive per-tensor Frobenius pruning scores `ffn_gate_exps`, `ffn_up_exps`, and `ffn_down_exps` independently — causing ~50% random intersection collapse (`~48/384` surviving triplets) and broken SwiGLU outputs.
   - `AitherApex-552B-PTQ1_0-Pruned192` ranks experts **jointly across `‖G‖ · ‖U‖ · ‖D‖`** per layer, guaranteeing **100% 3-way `G ∩ U ∩ D` survival** across all 40 MoE layers.
2. **QD=16 Parallel NVMe Engram Lookup (`Layers 1 & 14`):**
   - DeepSeek-V4.1 stores `194.56 GiB` of static token-ngram Engram tables at layers 1 and 14 (`blk.1.engram_wkv` carries `L2 = 95.60`, `3.5×` Layer-0 output norm — omitting Engram destroys coherence).
   - `awzeal-d` keeps `0 GiB` of Engram tables in VRAM and reads the 48 active rows per token via a persistent 16-thread `pthread` `pread()` pool (`DSV4_ENGRAM_WORKERS=16`) in **`8.07 ms`** cold NVMe latency, fused directly into the `B=1` CUDA Graph.
3. **Vectorized `Q4_K`/`Q6_K` Protected Projections:**
   - MLA attention (`q_a`, `q_b`, `kv_a`, `kv_b`, `wo_a`, `wo_b`) and `engram_wkv` are packed in-place (`8.198 GB → 4.182 GB`) and evaluated with vectorized `uint32_t` / `float4` `__ldg` kernels inside `awzeal_deepseek_v4.cu`.

---

## Live Verified Silicon Receipts (Honest Single-Stream `batch=1`)

Measured live on a single **NVIDIA DGX Spark (GB10, 121 GiB unified LPDDR5X, 273 GB/s)** running `awzeal-d` (`libawzeal_deepseek_v4_sm121.so`, `cuda_graph=true`, `max_ctx=32768`, `kv_quant=fp16`):

| Metric | Live Measured Value | Conditions |
| :--- | :--- | :--- |
| **GPU-Resident Footprint** | **`61.195 GiB`** | Fits on a single 128 GB box with `~60 GiB` headroom |
| **NVMe Engram Footprint** | **`194.561 GiB`** (`0 GiB` VRAM) | QD=16 `pread()` pool: `8.07 ms` for 48 rows |
| **Single-Agent `batch=1` Decode (Idle GB10)** | **`18.17 tok/s`** (`TTFT 1,114.4 ms`) | Measured live via `aitherbench` (`96` tok / `6.399s`, `cuda_graph=true`) |
| **Single-Agent `batch=1` Decode (96% Co-Tenant Load)** | **`7.63 tok/s`** (`TTFT 1,795.5 ms`) | Measured while `AitherZeal-35B` (`:8124`) simultaneously pegged GB10 at `89–96%` util |
| **Billing / Cloud Spend** | **`$0.00`** | 100% sovereign self-hosted inference |

### Honest Field Notes (50% Expert Pruning Tradeoff)

- **Best for:** Single-box 128 GB proof-of-concept testing, short Q&A, and sharing the immutable `194.561 GiB` `DeepSeek-V4.1-Engram-Tables-L1-L14.gguf` artifact.
- **Known limitation & `awzeal-core v1.4.0+` Runtime Mitigation:** Because `Pruned192` removes `50%` of routed experts (`192 / 384`) and packs MLA/`engram_wkv` to `Q4_K`, long `[system, user]` structured prompts (such as 15-dimension `AitherBench` orchestrator items) can find the right answer early but **miss EOS and drift into repetition loops** on raw weights (`loop_steer=False`). Running on **[`awzeal-core v1.5.0`](https://github.com/Aitherium/awzeal-core/releases/tag/v1.5.0)** / `v1.4.0+` (`cba53c30`, **`AWZEAL_LOOP_STEER=1`**) on DGX Spark (`:8131`, `16.3 tok/s` `batch=1`) detects the EOS-miss loop (`steers=2`) and closes cleanly with `finish_reason="stop"`, while keeping clean factual prompts untouched (`steers=0`) and preserving exact raw-weight parity via `"loop_steer": false` / `X-Awzeal-Loop-Steer: 0`.
- **For production / structured agentic workloads:** Use our unpruned **★ Frontier Flagship [`Aitherium/AitherApex-552B-PTQ1_0-Full384`](https://huggingface.co/Aitherium/AitherApex-552B-PTQ1_0-Full384)** (`0%` pruning, `18.37 tok/s` idle `batch=1` across DGX Spark + RTX 5090, `76/76` live 2-node `AitherBench` calls with zero crashes, reusing the exact same `Q8_0` `Engram-Tables` artifact from this repo) — or our **★ Production Workstation Flagship [`Aitherium/AitherZeal-35B-Orchestrator-v2-PTQ1_0-MoTE`](https://huggingface.co/Aitherium/AitherZeal-35B-Orchestrator-v2-PTQ1_0-MoTE)** (`0.8735` on 65-item `AitherBench` with `k=16` EMNLP 2026 Eq. 4 at `125.3 tok/s` on a single RTX 5090).

---

## Quickstart (`awzeal-d` · `awzeal-core v1.5.0+`)

```bash
# Build minimal DeepSeek-V4 CUDA kernel + Rust awzeal-d (or install prebuilt binaries via: curl -fsSL https://a30.sh/awzeal | sh):
git clone https://github.com/Aitherium/awzeal-core.git && cd awzeal-core
make build/libawzeal_deepseek_v4.so CUDA_ARCHS="121"   # 121 = DGX Spark GB10, 120 = RTX 5090, 90 = H100, 89 = Ada
cargo build --release --manifest-path rust/awzeal-d/Cargo.toml -p zeal-server

# Enable AWZEAL_LOOP_STEER=1 (awzeal-core v1.4.0+ / v1.5.0) to catch Pruned192 EOS-miss loops cleanly
# (pass "loop_steer": false or X-Awzeal-Loop-Steer: 0 per request for raw-weight benchmarks):
AWZEAL_LOOP_STEER=1 ./rust/awzeal-d/target/release/awzeal-d \
  --gguf /path/to/AitherApex-552B-PTQ1_0-Pruned192-Weights.gguf \
  --engram-gguf /path/to/DeepSeek-V4.1-Engram-Tables-L1-L14.gguf \
  --lib ./build/libawzeal_deepseek_v4.so \
  --model-id aitherapex-552b \
  --host 0.0.0.0 --port 8131 \
  --max-ctx 32768 --n-slots 2 --kv-quant fp16
```

*Note: DeepSeek-V4.1 `PTQ1_0` (GGUF `type 150`) and NVMe Engram require `awzeal-d` ([`Aitherium/awzeal-core`](https://github.com/Aitherium/awzeal-core)) and are not supported by stock `llama.cpp`.*

---

## Attribution & License

- **Base Model:** Built from [`deepseek-ai/DeepSeek-V4.1-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) (`552B` MoE + Engram). Distributed under the upstream **MIT** license.
- **Quantization, Joint `G × U × D` Pruning, Zero-Staging Streaming Pipeline & `awzeal-d` Kernels:** [Aitherium](https://aitherium.com).

---

## License

Distributed under the **[Open Research Reciprocity License (ORRL-1.0)](https://a30.link/orrl)** (see [`LICENSE`](./LICENSE)). Upstream base weights (`deepseek-ai/DeepSeek-V4.1-Flash`) retain their original MIT license per Section 5.
