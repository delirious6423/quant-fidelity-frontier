---
base_model:
- google/gemma-4-26B-A4B-it
library_name: transformers
license: apache-2.0
pipeline_tag: image-text-to-text
tags:
- IteraCompute
- gemma4
- moe
- multimodal
- mxfp4
- ocp-mxfp4
- compressed-tensors
- vllm
- fp4
language:
- en
- zh
- multilingual
model-index:
- name: gemma-4-26B-A4B-it-MXFP4
  results: []
thumbnail: https://huggingface.co/IteraCompute/gemma-4-26B-A4B-it-MXFP4/resolve/main/assets/iteracompute-cover.png
---

<div align="center">

<!-- ITERACOMPUTE_HERO_START -->
<p align="center">
  <a href="https://iteracompute.com/models/">
    <img src="assets/iteracompute-cover.png" alt="gemma-4-26B-A4B-it-MXFP4 — IteraCompute" width="100%" />
  </a>
</p>
<!-- ITERACOMPUTE_HERO_END -->

# gemma-4-26B-A4B-it — OCP MXFP4 (`compressed-tensors`, W4A16, g32)

**Structurally verified OCP MXFP4 (`compressed-tensors`, W4A16, g32) quantization of [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) (Instruction-tuned 26B-A4B Sparse MoE Vision-Language Model (128 experts, 4B active, 2.59M+ monthly downloads), `Apache-2.0`)**

*Engineered by [IteraCompute](https://iteracompute.com/) — drops full-precision weights from `48.07 GiB` down to `14.58 GiB` (`-69.7%`), fitting cleanly on **1x 24 GB consumer GPUs** while preserving the Vision Tower (`model.vision_tower.*`), `model.embed_vision.*`, all 30 MoE routers (`router.proj`, `router.scale`, `per_expert_scale`), `layer_scalar`, embeddings, and all norms in native BF16.*

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg?style=flat-square)](https://huggingface.co/google/gemma-4-26B-A4B-it)
[![Format: MXFP4](https://img.shields.io/badge/Quantization-OCP_MXFP4_(g32_E8M0)-0EA5E9?style=flat-square)](https://github.com/vllm-project/compressed-tensors)
[![HF Collection](https://img.shields.io/badge/HF_Collection-NVFP4_%2B_MXFP4_%2B_FP8_Models-090D16?style=flat-square)](https://huggingface.co/collections/IteraCompute/nvfp4-mxfp4-and-fp8-open-weight-quantizations-174-models-6b17b7402d966c3919ccd775)
[![IteraCompute API](https://img.shields.io/badge/API-iteracompute.com-087DFF?style=flat-square)](https://iteracompute.com/models/)
[![IteraBot Desktop](https://img.shields.io/badge/IteraBot-Desktop_AI_Assistant-10B981?style=flat-square)](https://iteracompute.com/harness/)

[English](README.md) | [中文说明](#中文说明) | [NVFP4 Edition](https://huggingface.co/IteraCompute/gemma-4-26B-A4B-it-NVFP4) | [Colab Reproduction](https://colab.research.google.com/github/IteraCompute/qwen4-35b-a3b-quant/blob/main/notebooks/63_colab_gemma_4_26b_a4b_it_nvfp4_mxfp4.ipynb)

</div>

---

## Memory & Deployment Comparison

<!-- ITERACOMPUTE_QUANT_CHART_START -->
<p align="center">
  <img src="assets/iteracompute-quant-chart.png" alt="gemma-4-26B-A4B-it-MXFP4 VRAM Compression & SQNR Telemetry" width="100%" />
</p>
<!-- ITERACOMPUTE_QUANT_CHART_END -->

| Metric / Variant | Upstream `BF16` (`google`) | IteraCompute **`MXFP4` (`compressed-tensors`)** |
| :--- | :--- | :--- |
| **Artifact Footprint (measured)** | `48.07 GiB` (`51.61 GB`, 2 shards) | **`14.58 GiB`** (`15.65 GB`, 4 shards, **-69.7%**) |
| **Format & Activation Profile** | Native `bfloat16` | **OCP `MXFP4`** (`E2M1`, group `32`, MSE-optimal `E8M0` power-of-2 block scale, `W4A16` Blackwell / ROCm) |
| **Quantized Linear Matrices** | None (BF16 backbone) | **`7,885`** decoder & MoE expert matrices (`12.11 GiB` packed) |
| **Protected BF16 Precision** | Full model | **`2.46 GiB`**: `model.vision_tower.*`, `model.embed_vision.*`, all MoE `router.*` & `per_expert_scale`, `layer_scalar`, `embed_tokens`, and all norms |
| **Measured Weight Reconstruction SQNR** | Reference | **`18.959 dB`** mean (`min 18.02 dB`, eq. RMSE `11.27%`) |
| **Minimum Single-GPU Target** | 1x 80 GB GPU (A100/H100) | **1x 24 GB** (RTX 4090 / Blackwell / AMD ROCm) |
| **Runtime Compatibility** | `BF16` only | **Standard OCP `compressed-tensors` `mxfp4-pack-quantized` (`W4A16`)** for Blackwell / AMD ROCm / vLLM |

> Note: Quantized weight reconstruction SQNR (`18.96 dB`) is measured across `1,278` output tensors against `google/gemma-4-26B-A4B-it@4d7ae498`. Verified offline via preflight integrity audit (`SHA256SUMS` + zero `NaN`/`Inf`). GPU serving quality validation is distinct from weight-only reconstruction SQNR.

---

## Architecture-Aware Protection Highlights

1. **100% Native BF16 Vision & Multimodal Bridge**: Every `model.vision_tower.*` encoder block, `patch_embedder`, and `model.embed_vision.embedding_projection` remains native BF16.
2. **Untouched MoE Routing Precision**: All `router.proj`, `router.scale`, `router.per_expert_scale`, and `layer_scalar` weights stay native BF16 for clean 128-expert top-k dispatch.
3. **Single 24 GB GPU Fit**: Compresses the `48.07 GiB` BF16 checkpoint down to `~16–17 GiB`, unlocking single RTX 3090 / RTX 4090 / L4 deployment with 4B active parameters per token.

---

## Quick Start (`vLLM`)

```bash
pip install -U "vllm>=0.8.5" "transformers>=4.51.0" compressed-tensors

vllm serve IteraCompute/gemma-4-26B-A4B-it-MXFP4 \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90
```

---

## Provenance & Integrity

* **Upstream Model**: [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it)
* **Pinned Upstream Revision**: `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`
* **License**: Apache 2.0 (inherited upstream)
* **Verification**: Verified group-scale divisibility, dual-scale / E8M0 shapes, zero NaN/Inf values, and bit-exact [`SHA256SUMS`](SHA256SUMS).

---

<a id="中文说明"></a>

## 中文说明

本仓库是由 [IteraCompute](https://iteracompute.com/) 团队发布的 **`google/gemma-4-26B-A4B-it`**（Google Gemma 4 26B-A4B 128 专家稀疏 MoE 多模态模型，激活参数 4B，Apache-2.0 协议）标准 `compressed-tensors` `OCP MXFP4` (`E8M0`, group `32`, `W4A16`) 量化版本。

* **单卡 24 GB 消费级部署**：将原始 `48.07 GiB` BF16 权重压缩至 **`14.58 GiB`**（下降 **`69.7%`**），支持单张 RTX 3090 / RTX 4090 / L4 流畅运行。
* **视觉塔与 MoE 路由全保护**：`model.vision_tower.*`、`model.embed_vision.*`、全部 MoE 路由权重（`router.*`、`per_expert_scale`）、`layer_scalar`、词表嵌入与所有归一化层（共 `2.46 GiB`）均保持原生 BF16；量化 `7,885` 个解码与专家矩阵，实测权重重构均方信噪比达 **`18.959 dB`**。
* **云端 API 与桌面助手**：欢迎访问 [IteraCompute API 平台](https://iteracompute.com/models/) 或下载桌面端 AI 助手 [IteraBot](https://iteracompute.com/harness/)（[Microsoft Store](https://apps.microsoft.com/detail/9MT45W3LQC6N)）。

<!-- ITERACOMPUTE_ECOSYSTEM_START -->
---

## IteraCompute Ecosystem & More Open-Weight Releases

Want to skip local GPU setup or run frontier open-weight models inside a local-first desktop agent?

| Platform / Product | What It Offers | Quick Links |
| --- | --- | --- |
| **[IteraCompute API Platform](https://iteracompute.com/)** | Unified OpenAI & Anthropic-compatible API (`https://api.iteracompute.com/v1`) for DeepSeek, GLM, Kimi, Qwen & video models with `Auto` routing, prompt caching, Reserved throughput, and Dedicated GPU clusters. | [Live Model Catalog](https://iteracompute.com/models/) · [Auto Routing](https://iteracompute.com/auto/) · [Pricing](https://iteracompute.com/pricing/) · [API Docs](https://iteracompute.com/docs.html) |
| **[IteraBot](https://iteracompute.com/harness/)** | **Desktop AI Assistant** — local-first multi-agent workspace with parallel workers, inline human approval, local memory, and native MCP & Skill support. | [Overview](https://iteracompute.com/harness/) · [Microsoft Store](https://apps.microsoft.com/detail/9MT45W3LQC6N) · [GitHub Releases](https://github.com/IteraCompute/IteraBot-Releases) |
| **Open-Source Agent & Quantization Toolkits** | Streaming `NVFP4` / `OCP MXFP4` / `FP8 [128x128]` quantizer, `IteraCoder` 3-stage `SFT + ORPO + KL-RLVR` pipeline with official third-party `EvalPlus` / `BFCL` / `LiveCodeBench` harness, `707+` audited Agent Skills, and `agent-connect`. | [`qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant) · [`iteracoder-4b-adaptive`](https://github.com/IteraCompute/iteracoder-4b-adaptive) · [`agent-skills-mcp`](https://github.com/IteraCompute/agent-skills-mcp) |

### More Open-Weight Releases by IteraCompute

| Model Release | Category | Verified Highlights |
| --- | --- | --- |
| [**`IteraCoder-27B-v4`**](https://huggingface.co/IteraCompute/IteraCoder-27B-v4) | 27B Qwen3.8 Adaptive Coding & Tool-Use (SFT + ORPO + KL-RLVR) | **`-61.4%` `<think>` (`1.95x` faster)** · bit-exact `333` Vision + `15` MTP · **BF16 / FP8 / `15.84 GiB` GGUF (24 GB GPU)** |
| [**`IteraCoder-9B-v3`**](https://huggingface.co/IteraCompute/IteraCoder-9B-v3) | 9B Adaptive Coding & Tool-Use (SFT + ORPO + KL-RLVR) | **`100%` tight-budget tool-use** · `-36.5%` `<think>` (`1.26x` faster) · bit-exact Vision + MTP · **`5.43 GiB` GGUF (8 GB GPU)** |
| [**`IteraCoder-4B-v4`**](https://huggingface.co/IteraCompute/IteraCoder-4B-v4) | 4B Edge Adaptive Coding & Tool-Use (SFT + ORPO + KL-RLVR) | **`100%` tight-budget tool-use** · `-40.2%` fast `<think>` (`1.22x` faster) · bit-exact `297` Vision + `15` MTP · **`2.62 GiB` GGUF (4 GB GPU)** |
| [**`IteraCoder-2B-v3`**](https://huggingface.co/IteraCompute/IteraCoder-2B-v3) | 2B Pocket-Edge Adaptive Coder (SFT + ORPO + KL-RLVR) | **`-55.6%` fast `<think>` (`1.33x` faster)** · `86.1%` closure · **`1.23 GiB` GGUF (2-4 GB GPU / Laptop)** |
| [**`IteraCoder-27B-v4-GGUF`**](https://huggingface.co/IteraCompute/IteraCoder-27B-v4-GGUF) | 27B Qwen3.8 Flagship GGUF (Ollama / LM Studio / 24 GB GPU) | `15.84 GiB` `Q4_K_M` · `20.89 GiB` `Q6_K` · `27.05 GiB` `Q8_0` · `-61.4%` `<think>` · **1x 24 GB RTX 4090 / 32 GB Mac** |
| [**`IteraCoder-9B-v3-GGUF`**](https://huggingface.co/IteraCompute/IteraCoder-9B-v3-GGUF) | 9B Adaptive Coder GGUF (Ollama / LM Studio / 8 GB GPU) | `5.43 GiB` `Q4_K_M` · `7.04 GiB` `Q6_K` · `9.11 GiB` `Q8_0` · `100%` tool-use · **1x 8 GB GPU / 16 GB Mac** |

Browse the full catalog: [IteraCoder Adaptive Family (0.8B - 35B-A3B MoE)](https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-family-08b-2b-4b-9b-27b-6b18fca94c0b2c3f98c28deb) · [All 164+ Verified FP4 & FP8 Quantizations](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775) · [IteraCompute Organization Hub](https://huggingface.co/IteraCompute)
<!-- ITERACOMPUTE_ECOSYSTEM_END -->

---

<div align="center">

Maintained by **[IteraCompute](https://iteracompute.com/)** — Open-Weight Quantization, High-Speed Inference API & **[IteraBot](https://iteracompute.com/harness/)** Desktop Assistant

</div>
