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

> **Role in the Aither Model Family (Tier 3 — Single-Box `128 GB` `552B` Edition + Shared Engram Host · `1017` Release):** Fits `192/384` jointly pruned experts on a single `128 GB` unified-memory box (`18.17 tok/s` idle GB10) and hosts the shared immutable **`194.561 GiB` `Q8_0` NVMe Engram tables** reused by our unpruned `1017` build [`AitherApex-552B-PTQ1_0-Full384`](https://huggingface.co/Aitherium/AitherApex-552B-PTQ1_0-Full384). **Looking for the upgraded `1214` Frontier Flagship (`2× H100`, 64 GB `io_uring` NVMe slab, Graviton 5 CPU, & live `BF16` KLD head-to-head)?** See [`AitherApex-552B-1214-PTQ1_0-Full384`](https://huggingface.co/Aitherium/AitherApex-552B-1214-PTQ1_0-Full384). For daily-driver single-GPU agentic coding & tool-calling, use our **★ Production Workstation Flagship [`AitherZeal-35B-v2-PTQ1_0-MoTE`](https://huggingface.co/Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE)**.

**`AitherApex-552B-PTQ1_0-Pruned192`** is Aitherium's single-box **552B-parameter [`deepseek-ai/DeepSeek-V4.1-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)** sparse Mixture-of-Experts model quantized with **Zero-Staging Sliding-Window 1-Bit Ternary (`PTQ1_0`, stored in GGUF `type 150` for `awzeal_deepseek_v4.cu` — distinct from `AitherZeal-35B`'s `type 143` `PTQ1_0` and `type 150` sub-1-bit `LB2`)** and **Joint `G × U × D` Frobenius Expert Pruning (`192 / 384` aligned experts per layer)** so the entire active model fits comfortably inside a **single 128 GB unified-memory desktop** (such as an NVIDIA DGX Spark GB10 or 128 GB Mac Studio) while streaming the verbatim **`194.561 GiB` Engram memory tables** from NVMe at **`8.07 ms`** per token.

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
- **For production / structured agentic workloads:** Use our unpruned **★ Frontier Flagship [`Aitherium/AitherApex-552B-PTQ1_0-Full384`](https://huggingface.co/Aitherium/AitherApex-552B-PTQ1_0-Full384)** (`0%` pruning, `18.37 tok/s` idle `batch=1` across DGX Spark + RTX 5090, `76/76` live 2-node `AitherBench` calls with zero crashes, reusing the exact same `Q8_0` `Engram-Tables` artifact from this repo) — or our **★ Production Workstation Flagship [`Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE`](https://huggingface.co/Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE)** (`0.8735` on 65-item `AitherBench` with `k=16` EMNLP 2026 Eq. 4 at `125.3 tok/s` on a single RTX 5090).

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
