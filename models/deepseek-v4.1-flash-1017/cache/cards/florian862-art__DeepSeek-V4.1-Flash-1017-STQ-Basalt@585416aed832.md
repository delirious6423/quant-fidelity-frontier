---
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
license: mit
library_name: basalt
pipeline_tag: image-text-to-text
language:
- en
- zh
tags:
- basalt
- deepseek_v41
- moe
- multimodal
- quantized
- stq
- pair1
- trellis
---

<div align="center">

# ⚡ DeepSeek-V4.1-Flash-1017 — High-Speed STQ (`PAIR1` v8) Packs for Basalt
### `128 GB` · `192 GB` · `256 GB` PC Workstation Editions

<p align="center">
  <a href="https://github.com/jesdga95/basalt"><img src="https://img.shields.io/badge/Basalt-v0.7.2%2B_Official-10b981?style=flat-square&labelColor=1e293b" height="22" alt="Basalt v0.7.2+ Official"/></a>
  <a href="https://huggingface.co/florian862-art"><img src="https://img.shields.io/badge/STQ_Series-550K%2B_Downloads-6366f1?style=flat-square&labelColor=1e293b" height="22" alt="550K+ Downloads"/></a>
  <a href="https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1017-STQ-Basalt/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-475569?style=flat-square&labelColor=1e293b" height="22" alt="MIT License"/></a>
  <a href="https://ko-fi.com/florian862art"><img src="https://img.shields.io/badge/Buy_me_a_Coffee-Ko--fi-FF5E5B?style=flat-square&logo=ko-fi&logoColor=white&labelColor=1e293b" height="22" alt="Buy me a Coffee on Ko-fi"/></a>
</p>

</div>

> [!IMPORTANT]
> **Official Upstream Basalt `v0.7.2+` Support:** Natively supported in **[Basalt `v0.7.2+`](https://github.com/jesdga95/basalt/releases/tag/v0.7.3)** (STQ v8 merged via [PR #1793](https://github.com/jesdga95/basalt/pull/1793); multi-GPU `--gpu-mode peer` via [PR #2215](https://github.com/jesdga95/basalt/pull/2215) and AVX2 wide-decode / VRAM tier optimizations via [PR #2422](https://github.com/jesdga95/basalt/pull/2422) merged on `main`). Older Basalt builds (`<= v0.7.1`) cannot load these files.

> [!TIP]
> **Newer Checkpoint Available (`DeepSeek-V4.1-Flash-1214`):** Looking for the latest official **DeepSeek-V4.1-Flash-1214** checkpoint with all 4 directly quantized STQ tiers (`1.750 / 2.250 / 2.750 / 3.250 bpw`, `Basalt v0.8.0+`, 0-RAM NVMe Engram)? See **[`florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt`](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt)**.

---

## 🛠️ Engineered for PC & NVIDIA Workstations by [`florian862-art`](https://huggingface.co/florian862-art)

From custom GPU quantization to hand-tuned PC decode kernels, these packs run on the native STQ-Trellis stack I engineered and merged directly into upstream [Basalt](https://github.com/jesdga95/basalt):

- **Hand-Optimized PC Decoder & Engine Optimizations (CUDA & AVX2):** Native **STQ `PAIR1` / `# experts v8` engine integration** ([#1793](https://github.com/jesdga95/basalt/pull/1793), [#1887](https://github.com/jesdga95/basalt/pull/1887)), **multi-GPU `--gpu-mode peer` & compact peer slots** ([#2215](https://github.com/jesdga95/basalt/pull/2215)), and **hand-optimized AVX2 wide-decode kernels, adaptive bus control & VRAM tier sizing/routing** ([#2422](https://github.com/jesdga95/basalt/pull/2422)) *(see [all merged Basalt contributions](https://github.com/jesdga95/basalt/pulls?q=is%3Apr+is%3Amerged+author%3Aflorian862-art))*.
- **Direct Quantization + Native Basalt Packaging:**
  - **`STQ-2.750bpw`** is quantized directly from official [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) weights via my custom GPU-accelerated, calibrated STQ converter with activation-aware error compensation (no upstream Sushi expert weights used).
  - **`STQ-1.75bpw-Q8Trunk`** and **`STQ-FullLoopCoda`** losslessly transplant calibrated MIT-licensed STQ experts created by [`beamster`](https://huggingface.co/beamster) ([`beamivalice/sushi`](https://github.com/beamivalice/sushi)) into canonical BF16 router order (`0..383`) inside Basalt's high-precision `Q8_0` PC/CUDA container with zero requantization.

---

## ⚡ Why These STQ Packs Are Faster & Higher-Quality Than Standard Quants

- **Near-Shannon-Limit Compression (Why STQ beats GGUF `IQ`/`Q_K`):** Unlike conventional scalar/block quantizers that round weights independently, STQ `PAIR1` uses **structured trellis coding over Hadamard-rotated weight tiles**, **per-expert mixed-bitrate allocation** (giving high-impact experts higher precision while keeping cold experts compact), and **activation-aware error compensation** — operating close to the theoretical Shannon compression limit.
- **Smaller file does *not* mean worse quality:** Think of modern video codecs (**AV1 vs. old MPEG-2**) — a smarter codec delivers a **sharper picture in far less space** by preserving detail where it matters instead of cutting corners everywhere.
- **Stronger compression does *not* mean slower decode:** For giant MoE models, **memory bandwidth (DDR5 / PCIe) — not compute — is the bottleneck**. Shrinking experts by 30–40% lets far more experts live directly in ultra-fast GPU VRAM and eliminates SSD spill, while my hand-optimized **CUDA & AVX2 wide-decode kernels** unpack weights on-the-fly in nanoseconds.
- **Measured Quality & Speed *(2× RTX 5070 Ti 16 GiB + Intel Core Ultra 7 270K Plus + 192 GiB DDR5, Split Mode, `--kv fp8`, DSpark on)*:**
  - **`STQ-1.75bpw-Q8Trunk` (`121.0 GiB` active, `0%` spill):** Beats `UD-IQ2_XXS` (`161.4 GiB`) by **−10.6% KLD** (`0.2153` vs. `0.2408`) while saving **`40.4 GiB` RAM** and running **+45% faster (`134.9` vs. `93 tok/s` `struct`; `1,979 tok/s` `pp16384`)** thanks to `69/48` VRAM slots/layer.
  - **`STQ-FullLoopCoda` (`145.6 GiB` active, `0%` spill):** Matches `UD-Q2_K_XL` (`~193 GiB`, `PPL 2.733` vs. `2.738`) while saving **`47.4 GiB` RAM** and running **+33.7% faster (`111.2` vs. `83.2 tok/s` `struct`)** — with rock-solid `T=2`/`T=3` looped reasoning.
  - <sub>*Benchmark params: `--gpu 1,0 --gpu-mode split --kv fp8 --draft-experts 32 --pool-workers 20 --vram-reserve-mib 256 --split-peer-fetch 8`.*</sub>

---

## 📦 Pack Overview & Side-by-Side Comparison

Measured on **`2× RTX 5070 Ti 16 GiB` + `Intel Core Ultra 7 270K Plus` + `192 GiB DDR5`** (`--gpu 1,0 --gpu-mode split --kv fp8 --draft-experts 32`, DSpark on). KLD-100 measured via `basalt-bench --kld 100` (`T=1`, `25,500` rows vs. BF16 reference `PPL 2.7314` by [@giveen](https://github.com/giveen)).

> [!WARNING]
> **`STQ-2.750bpw` (`v1`) — Experimental / Validation Ongoing:** Extended multi-turn / reasoning stability testing is currently in progress (see [Discussion #1](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1017-STQ-Basalt/discussions/1)). An upgraded **`v2`** flagship build is in development — **`v1` is for experimental testing only**; for production use, choose **`FullLoopCoda`** / **`1.75bpw-Q8Trunk`** or wait for **`v2`**.

| Pack (`.basalt`) | Profile | Active RAM+VRAM | Disk *(incl. Engram)* | Avg `bpw` | **KLD-100 ↓** | **PPL ↓** *(BF16 `2.7314`)* | **Top-1 ↑** | **`pp16384` ↑** | **Stock `struct / conv / prose` ↑** | **Looped `T=2`** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `UD-IQ2_XXS` *(Ref.)* | Unsloth Dynamic V3.1 | `161.4 GiB` | `292 GiB` | `~2.65` | `0.2408` | — | `85.50%` | `1,875 t/s` | `93 / 56.5 / 54.6 t/s` | `43.2 t/s` |
| `UD-Q2_K_XL` *(Ref.)* | Unsloth (`18 GiB` spill) | `~193.0 GiB` | — | — | `0.1496` | `2.7380` | `88.58%` | `1,712 t/s` | `83.2 / 44.5 / 46.2 t/s` | — |
| ⚡ **`STQ-1.75bpw-Q8Trunk`** | **Speed & 128–192 GiB** *(Sushi repack)* | **`121.0 GiB`** *(`0%` spill)* | `254.09 GiB` | `1.750` | **`0.21532`** *(−10.6%)* | `2.8691` | `86.23%` | **`1,979 t/s`** | **`134.9 / 61 / 60 t/s`** | **`48.6 t/s`** *(`LCB 21/30`)* |
| 🏆 **`STQ-FullLoopCoda`** | **Sweetspot & Looping** *(Sushi repack)* | **`145.6 GiB`** *(`0%` spill)* | `278.73 GiB` | `2.139` | **`0.15183`** *(−37.0%)* | **`2.7332`** | **`88.56%`** | `1,588 t/s` | **`111.2 / 56.7 / 52 t/s`** | **`42.8 t/s`** *(`T=3` stable)* |
| 🧪 **`STQ-2.750bpw`** | **Experimental / In Validation** *(Direct Quant `v1`)* | **`184.3 GiB`** *(`0%` spill\*)* | `317.37 GiB` | `2.750` | **`0.12507`** *(−48.1%)* | **`2.6828`** | **`89.62%`** | `751 t/s`\* | **`80.9 / 34.0 / 40.5 t/s`**\* | In validation |

*\*Benchmarked on `192 GiB RAM + 2× 16 GiB VRAM` with `--resident-budget-gib 155` (`0.0%` steady-state spill). `256 GiB` RAM or `2× 24–32 GiB` VRAM recommended for unconstrained headroom.*

### 🎯 Which Pack Should You Choose?
- **⚡ `STQ-1.75bpw-Q8Trunk` (`121.0 GiB` active)** — Best for **`128–192 GiB` RAM** and **maximum speed** (`134.9 t/s`, `1,979 t/s` prefill, saves `40.4 GiB` RAM vs. `UD-IQ2_XXS` with `−10.6%` lower KLD).
- **🏆 `STQ-FullLoopCoda` (`145.6 GiB` active)** — Best **all-round quality/speed sweetspot** for **`192 GiB` RAM** (upgrades 100% of the `L24–L39` Loop Core & Coda to `2.7 bpw`, matches `UD-Q2_K_XL` quality with `47.4 GiB` less RAM and `+33.7%` faster decode; rock-solid at `T=2` and `T=3`).
- **🧪 `STQ-2.750bpw` (`184.3 GiB` active, `v1`)** — **Experimental / testing only** (not recommended for production use yet). Wait for the upcoming **`v2`** flagship release for production deployments.

---

## 🚀 Download & Quick Start

```bash
# Download your preferred pack:
hf download florian862-art/DeepSeek-V4.1-Flash-1017-STQ-Basalt \
  DeepSeek-V4.1-Flash-1017-STQ-FullLoopCoda.basalt --local-dir models

# Serve on dual-GPU split mode (Basalt v0.7.2+):
bin/basalt serve models/DeepSeek-V4.1-Flash-1017-STQ-FullLoopCoda.basalt \
  --gpu 1,0 --gpu-mode split --kv fp8 --vision dynamic --draft-experts 32

# On 192 GiB RAM + 2x 16 GiB VRAM with STQ-2.750bpw, add --resident-budget-gib 155:
bin/basalt serve models/DeepSeek-V4.1-Flash-1017-STQ-2.750bpw.basalt \
  --gpu 1,0 --gpu-mode split --kv fp8 --vision dynamic --draft-experts 32 --resident-budget-gib 155
```

---

> [!TIP]
> ### ☕ Support Future Releases & Custom Quantizations
> Over **550K+ downloads** across my Basalt STQ & hybrid packs! Every pack takes hours of GPU compute & benchmarking — if these packs save you VRAM or speed up your local setup, consider buying me a coffee or leaving a **♥ Like** at the top:
>
> <a href="https://ko-fi.com/florian862art"><img src="https://img.shields.io/badge/Buy_me_a_Coffee-Ko--fi-FF5E5B?style=for-the-badge&logo=ko-fi&logoColor=white" height="30" alt="Buy me a Coffee on Ko-fi"/></a>
>
> - **☕ Donations & Compute Sponsorship:** Every coffee directly funds GPU compute & electricity for new flagship quantizations and PC decoder optimizations.
> - **🛠️ Custom Packs & Consulting:** Need a tailored bitrate/VRAM fit or a high-speed STQ pack for your own model or fine-tune? Contact me at **`florian862@gmx.com`**.

---

<details>
<summary><b>🔍 Detailed Specifications, Looped Reasoning, Provenance & SHA-256 Checksums</b></summary>

### SHA-256 Integrity
| File | Exact Size (Bytes) | Size (GiB) | SHA-256 |
|---|---:|---:|---|
| `DeepSeek-V4.1-Flash-1017-STQ-1.75bpw-Q8Trunk.basalt` | `272,827,984,796` | `254.09 GiB` | `b1e1f89e66c363870c1a0c1340960f7c6827eab2953d2b82eeebc3d9f6590058` |
| `DeepSeek-V4.1-Flash-1017-STQ-FullLoopCoda.basalt` | `299,279,363,057` | `278.73 GiB` | `d89d24607de500e940c3e46eff2832e125b18f49d680ba81136a94856ea96345` |
| `DeepSeek-V4.1-Flash-1017-STQ-2.750bpw.basalt` | `340,773,612,134` | `317.37 GiB` | `46d601e435c3ca93b403fe4aa0331d24e944eefca6d129c7402915b8d9351bc7` |

### Component Provenance
| Component | Format / Bitrate | Size | Upstream Source |
|---|---|---:|---|
| Routed experts (`1.75bpw-Q8Trunk`) | STQ `PAIR1` (`v8`, `1.750 bpw` avg) | `111.38 GiB` | Lossless Basalt repack from [beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw](https://huggingface.co/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw) (Rev. 2.0, MIT) |
| Routed experts (`FullLoopCoda`) | STQ `PAIR1` (`v8`, `2.1393 bpw` avg) | `136.01 GiB` | Lossless Basalt repack from `Sushi-STQ-1.75bpw` (`L00–L23`) + `Sushi-STQ-2.7bpw` (`L24–L39`) (MIT) |
| Routed experts (`STQ-2.750bpw`) | STQ `PAIR1` (`v8`, `2.7500 bpw` avg) | `174.66 GiB` | Directly quantized from [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (MIT) |
| Backbone (`gguf` + `dense`), Engram (`Q5_K`), `Q8_0` DSpark, `BF16` Vision, Tokenizer | `Q8_0`/`Q6_K`/`F32` trunk, `Q5_K` Engram (`125.89 GiB`), `Q8_0` DSpark (`7.43 GiB`), `BF16` Vision (`0.91 GiB`) | `142.71 GiB` | [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) (`UD-Q2_K_XL` Dynamic V3.1) via [jesdga/DeepSeek-V4.1-Flash-1017-Basalt](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) (MIT) |

- **Optional Looped Reasoning:** None of the `.basalt` files bundle a loop adapter (all run `T=1` by default). All packs pair cleanly with external MIT-licensed DeepSeek-V4.1 loop adapters by **Jason Titus** ([sliderforthewin/Looped-DeepSeek-V4.1-Flash](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash)) when using Basalt with Loop-Adapter support ([PR #1427](https://github.com/jesdga95/basalt/pull/1427)).
- **PC/Basalt vs. Apple Silicon/Sushi:** Upstream Apple Silicon Sushi `.safetensors` packs use Metal `SPEC1` trunks, bitrate-permuted expert ordering, and Sushi-specific attention-sink conventions, so they cannot run directly on Basalt. These packs provide Basalt's native `.basalt` v2 container, canonical BF16 router order (`0..383`), and `Q8_0` CUDA/AVX2 backbone for PC/Linux/Windows workstations. Apple Silicon users should use [beamster's packs](https://huggingface.co/beamster) directly in Sushi.

</details>

---

## 🔗 More Basalt Packs by [`florian862-art`](https://huggingface.co/florian862-art)

| Model | Highlights | Repository |
| :--- | :--- | :--- |
| **DeepSeek-V4.1-Flash-1214 (STQ)** | Latest checkpoint · `1.75–3.25 bpw` lineup (`122–217 GiB` active, 0-RAM NVMe Engram, Basalt `v0.8.0+`) | [`DeepSeek-V4.1-Flash-1214-STQ-Basalt`](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt) |
| **Qwen4-35B-A3B (STQ)** | `6–24 GB+` `v3` 5-tier single-GPU packs (`4.000bpw` beats NVFP4, `100%` VRAM on `16 GB`, Basalt `v0.7.3+`) | [`Qwen4-35B-A3B-STQ-Basalt`](https://huggingface.co/florian862-art/Qwen4-35B-A3B-STQ-Basalt) |
| **Hy4-flash (Hybrid)** | Upstream-ready Basalt hybrid packs (`Q4_K/Q3_K`, `Q6_K/NVFP4`) with Vision | [`Hy4-flash-Hybrid-Q4_K-Q3_K-Basalt`](https://huggingface.co/florian862-art/Hy4-flash-Hybrid-Q4_K-Q3_K-Basalt) · [`Hy4-flash-Hybrid-Q6_K-NVFP4-Basalt`](https://huggingface.co/florian862-art/Hy4-flash-Hybrid-Q6_K-NVFP4-Basalt) |
| **ERNIE-5.5-Flash-Preview** | Upstream-ready Basalt single-file pack (`MXFP4` + `Q8_0` trunk + DSpark) | [`ERNIE-5.5-Flash-Preview-Basalt`](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) |

---

## 📜 Credits & License

- **PC/CUDA/AVX2 STQ Decoder, Basalt Integration & Direct Quantization Pipeline:** [`florian862-art`](https://huggingface.co/florian862-art) ([merged Basalt PRs](https://github.com/jesdga95/basalt/pulls?q=is%3Apr+is%3Amerged+author%3Aflorian862-art)).
- **DeepSeek-AI:** Original base model and weights — [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (**MIT License**, `Copyright (c) 2023 DeepSeek`).
- **Theinruj Toranavikrai ([beamivalice](https://github.com/beamivalice) / [beamster](https://huggingface.co/beamster)) & David Dalcu:** Inventors of the STQ (`PAIR1` / `SPEC1`) trellis quantization format in [beamivalice/sushi](https://github.com/beamivalice/sushi) (**MIT License**) and creators of the upstream calibrated Sushi expert weights repacked in `1.75bpw-Q8Trunk` & `FullLoopCoda`. Trellis coding builds on [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) (MIT).
- **Unsloth:** [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) Dynamic V3.1 `UD-Q2_K_XL` backbone weights, `Q5_K` Engram table, DSpark drafter, and vision projector (**MIT License**).
- **jesdga / Basalt:** [jesdga95/basalt](https://github.com/jesdga95/basalt) (fork of [Niko1221/Strata](https://github.com/Niko1221/Strata), **MIT License**) and [jesdga/DeepSeek-V4.1-Flash-1017-Basalt](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) (**MIT License**).
- **Jason Titus (`jasontitus` / `sliderforthewin`):** External MIT-licensed DeepSeek-V4.1 looped reasoning adapters ([sliderforthewin/Looped-DeepSeek-V4.1-Flash](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash), not bundled).

Distributed under the **[MIT License](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1017-STQ-Basalt/blob/main/LICENSE)** (see [`LICENSE`](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1017-STQ-Basalt/blob/main/LICENSE) and [`NOTICE`](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1017-STQ-Basalt/blob/main/NOTICE)). Independent community release — not affiliated with or endorsed by DeepSeek, beamster / Sushi, Unsloth, or Basalt.
