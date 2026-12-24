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

<!-- aither-nav-banner:start -->
> **📦 Legacy `1017` Base — Newer `1214` Frontier Flagships Available:** This repo preserves the earlier `DeepSeek-V4.1-Flash` (`1017`) 2-node Blackwell release. For new deployments, upgrade to the `1214` checkpoint:
> - **Best accuracy (`0.0884` KLD / `88.28%` Top-1):** [`AitherApex-552B-1214-MixedV3-Hadamard`](https://huggingface.co/Aitherium/AitherApex-552B-1214-MixedV3-Hadamard)
> - **Fastest `PTQ1_0` (`27.3–28.7 tok/s` `2× H100`, `49.8 tok/s` Graviton 5):** [`AitherApex-552B-1214-PTQ1_0-Full384`](https://huggingface.co/Aitherium/AitherApex-552B-1214-PTQ1_0-Full384)
<!-- aither-nav-banner:end -->

> **★ Frontier Flagship (Tier 3 — `552B` MoE · `1017` Release):** `100%` unpruned (`384/384` routed experts per layer, `0%` pruning) desktop-cluster reasoning build across **DGX Spark + RTX 5090** (`18.37 tok/s` idle `batch=1`, `$0` cloud). **Looking for the upgraded `1214` release (`2× H100`, 64 GB `io_uring` NVMe slab, Graviton 5 CPU, & live `BF16` KLD head-to-head)?** See [`AitherApex-552B-1214-PTQ1_0-Full384`](https://huggingface.co/Aitherium/AitherApex-552B-1214-PTQ1_0-Full384). Need a single-box 128 GB test lane or the shared `194.56 GiB` NVMe Engram artifact? See [`AitherApex-552B-PTQ1_0-Pruned192`](https://huggingface.co/Aitherium/AitherApex-552B-PTQ1_0-Pruned192). Need a fast single-GPU daily driver? Use our **★ Production Workstation Flagship [`AitherZeal-35B-Orchestrator-v2-PTQ1_0-MoTE`](https://huggingface.co/Aitherium/AitherZeal-35B-Orchestrator-v2-PTQ1_0-MoTE)**.

**`AitherApex-552B-PTQ1_0-Full384`** is the **100% unpruned (`384 / 384` routed experts per layer, `0%` pruning)** 1-bit ternary (`PTQ1_0`, stored in GGUF `type 150` for `awzeal_deepseek_v4.cu` — distinct from `AitherZeal-35B`'s `type 143` `PTQ1_0` and `type 150` sub-1-bit `LB2`) build of [`deepseek-ai/DeepSeek-V4.1-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) (`552B` MoE + `194.56 GiB` NVMe Engram), constructed via **Zero-Staging Sliding-Window Mesh Quantization** and split cleanly across **two desktop Blackwell GPUs** (`NVIDIA DGX Spark GB10 121 GiB` + `NVIDIA GeForce RTX 5090 32 GiB`) communicating over a single **`40 KiB` FP16 TCP hidden-state hop** per token.

![AitherApex-552B 2-Node Blackwell Pipeline Parallelism Architecture](./aitherapex-552b-architecture.png)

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
