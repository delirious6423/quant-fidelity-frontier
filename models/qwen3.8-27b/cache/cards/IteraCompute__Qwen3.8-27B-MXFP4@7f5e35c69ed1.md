---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: vllm
pipeline_tag: image-text-to-text
language:
  - en
  - zh
  - multilingual
tags:
  - qwen3.8
  - qwen3_5
  - mxfp4
  - ocp-mxfp4
  - compressed-tensors
  - quantized
  - w4a16
  - marlin
  - blackwell
  - rocm
  - vllm
  - multimodal
  - reasoning
  - iteracompute
thumbnail: https://huggingface.co/IteraCompute/Qwen3.8-27B-MXFP4/resolve/main/assets/iteracompute-cover.png
---

<div align="center">

<!-- ITERACOMPUTE_HERO_START -->
<p align="center">
  <a href="https://iteracompute.com/models/">
    <img src="assets/iteracompute-cover.png" alt="Qwen3.8-27B-MXFP4 — IteraCompute" width="100%" />
  </a>
</p>
<!-- ITERACOMPUTE_HERO_END -->

# Qwen3.8-27B — OCP MXFP4 Mixed-Precision

**Single-24GB-GPU cross-vendor `compressed-tensors` `OCP MXFP4` (E8M0 MSE, W4A16) build of [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (`Apache-2.0`) by [IteraCompute](https://iteracompute.com/).**  
**`18.47 GiB` (`-64.3%` vs `51.75 GiB` BF16) · `18.96 dB` MSE SQNR · 100% Native BF16 Vision, DeltaNet Gates & MTP · 1× 24 GB GPU Ready**

[![Weights](https://img.shields.io/badge/Weights-18.47_GiB_(-64.3%25)-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/Qwen3.8-27B-MXFP4)
[![Weight SQNR](https://img.shields.io/badge/Mean_SQNR-18.957_dB-0055FF?style=flat-square)](#quantization-fidelity--architecture-map)
[![Format](https://img.shields.io/badge/Format-OCP_MXFP4_E8M0_MSE-090D16?style=flat-square)](#quantization-fidelity--architecture-map)
[![License](https://img.shields.io/badge/License-Apache_2.0-087DFF?style=flat-square)](https://huggingface.co/Qwen/Qwen3.8-27B)
[![Sibling](https://img.shields.io/badge/NVFP4_Twin-Qwen3.8--27B--NVFP4-6366F1?style=flat-square)](https://huggingface.co/IteraCompute/Qwen3.8-27B-NVFP4)
[![HF Collection](https://img.shields.io/badge/HF_Collection-60_FP4_Models-F59E0B?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)
[![IteraCompute API](https://img.shields.io/badge/API-iteracompute.com-087DFF?style=flat-square)](https://iteracompute.com/models/)
[![IteraBot Desktop](https://img.shields.io/badge/IteraBot-Desktop_AI_Assistant-10B981?style=flat-square)](https://iteracompute.com/harness/)

[Download & Verify](#download--verify) · [Serve with vLLM](#serve-with-vllm) · [VRAM Comparison](#memory--deployment-comparison) · [NVFP4 vs MXFP4](#choosing-between-nvfp4-and-mxfp4) · [中文说明](#中文说明)

</div>

---

## Highlights

- **Single-24GB-GPU Cross-Vendor Deployment:** Compresses the 27B multimodal hybrid-attention flagship [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (`Apache-2.0`, `Qwen3_5ForConditionalGeneration`, `64` layers) from `51.75 GiB` BF16 to **`18.47 GiB`** (`-64.3%`) in open-standard **OCP MXFP4 (`group_size=32`, E8M0 MSE)** — fitting comfortably on a **single 24 GB GPU** (RTX 4090 / 3090 / A10G / L4 via Marlin, Blackwell RTX 5090, or AMD ROCm).
- **Exact E8M0 MSE Calibration (`18.957 dB` Mean SQNR, Min `18.25 dB`):** Quantizes **`400`** dense LLM linear matrices across all 64 layers with per-block MSE scale search (`RMSE ≈ 11.28%`).
- **100% Native BF16 Across Every Sensitive Subsystem:**
  - **All 297 Vision Encoder Tensors (`model.visual.*`):** Preserved 100% byte-for-byte in native BF16 for crisp OCR, chart, and GUI reasoning.
  - **All 48 Gated DeltaNet Recurrent Decay & Conv Parameters (`linear_attn.{in_proj_a, in_proj_b, A_log, dt_bias, conv1d}`):** Preserved in native BF16 for exact long-context stability.
  - **`embed_tokens`, `lm_head`, All Norms & All `mtp.*` Speculative Decoding Tensors:** Untouched native BF16.
- **100% Open & Verifiable (`Apache-2.0`):** Built from pinned commit `37561816e66b5b9153b1b64c10968c18c1e6f4a0` with structural preflight verification (`scripts/validate_artifact.py`), bit-exact `SHA256SUMS`, `quantization-run.json`, and open-source pipeline at [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant).

---

## Memory & Deployment Comparison

<!-- ITERACOMPUTE_QUANT_CHART_START -->
<p align="center">
  <img src="assets/iteracompute-quant-chart.png" alt="Qwen3.8-27B-MXFP4 VRAM Compression & SQNR Telemetry" width="100%" />
</p>
<!-- ITERACOMPUTE_QUANT_CHART_END -->

| Checkpoint | Safetensors Size | VRAM Savings vs BF16 | Mean Linear SQNR | Practical Single-GPU Tier |
| --- | ---: | ---: | ---: | --- |
| [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) *(BF16)* | 51.75 GiB (`55.56 GB`) | Reference | Reference | 1× 80 GB A100/H100 *(or 2× 48 GB)* |
| [`IteraCompute/Qwen3.8-27B-NVFP4`](https://huggingface.co/IteraCompute/Qwen3.8-27B-NVFP4) *(sister build)* | 16.69 GiB (`17.92 GB`) | -67.8% | ModelOpt NVFP4 | **1× 24–32 GB NVIDIA Blackwell (RTX 5090)** |
| [**`IteraCompute/Qwen3.8-27B-MXFP4`**](https://huggingface.co/IteraCompute/Qwen3.8-27B-MXFP4) *(this repo)* | **18.47 GiB** (`19.83 GB`) | **-64.3%** | **18.957 dB** | **1× 24 GB (RTX 4090 / A100 / Blackwell / AMD ROCm)** |

*Exact checkpoint layout: `400` quantized MXFP4 linear layers (`12.04 GiB`) + `6.43 GiB` preserved BF16 tensors across `5` shard(s) (`1,599` total tensors).*

---

## Choosing Between NVFP4 and MXFP4

| Priority | Recommended Build | Why |
| --- | --- | --- |
| **Cross-GPU deployment (RTX 4090 / A100 / H100 Marlin, Blackwell & AMD ROCm)** | [**`IteraCompute/Qwen3.8-27B-MXFP4`**](https://huggingface.co/IteraCompute/Qwen3.8-27B-MXFP4) *(this repo)* | Open-standard OCP MXFP4 (`compressed-tensors`, E8M0 MSE) with full BF16 vision, DeltaNet gates & MTP preserved. |
| **Native NVIDIA Blackwell FP4 Tensor Cores (RTX 5090 / B200)** | [`IteraCompute/Qwen3.8-27B-NVFP4`](https://huggingface.co/IteraCompute/Qwen3.8-27B-NVFP4) | Pre-calibrated NVIDIA ModelOpt NVFP4 deployment edition (`17.92 GB`). |

---

## Download & Verify

```bash
hf download IteraCompute/Qwen3.8-27B-MXFP4 --local-dir ./Qwen3.8-27B-MXFP4
cd Qwen3.8-27B-MXFP4
sha256sum -c SHA256SUMS
```

---

## Serve with vLLM

```bash
vllm serve ./Qwen3.8-27B-MXFP4 \
  --served-model-name qwen3.8-27b-mxfp4 \
  --trust-remote-code \
  --tensor-parallel-size 1 \
  --enable-prefix-caching \
  --max-model-len 65536 \
  --gpu-memory-utilization 0.90 \
  --kv-cache-dtype fp8
```

---

## Quantization Fidelity & Architecture Map

| Module Group | Precision | Details |
| --- | --- | --- |
| 64-Layer Hybrid LLM Linear Projections (`mlp.*`, `self_attn.*`, `linear_attn.{in_proj_qkv,in_proj_z,out_proj}`) | **OCP MXFP4 (`compressed-tensors` W4A16)** | `400` matrices, E2M1 4-bit weights, `group_size=32`, E8M0 MSE scales (mean SQNR **`18.957 dB`**, min `18.25 dB`, RMSE ≈ `11.28%`) |
| 48 Gated DeltaNet Recurrent Gates (`in_proj_a`, `in_proj_b`, `A_log`, `dt_bias`, `conv1d`) | **BF16 (Unchanged)** | Preserves exact recurrent decay dynamics and long-context stability |
| 297 Vision Encoder Tensors (`model.visual.*`), `embed_tokens`, `lm_head` & `mtp.*` | **BF16 (Unchanged)** | Preserves multimodal accuracy, output logits & speculative decoding head |

---

## 中文说明

**`IteraCompute/Qwen3.8-27B-MXFP4`** 是 [IteraCompute](https://iteracompute.com/) 基于 [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B)（Apache-2.0，commit `37561816`）构建的跨平台 **`OCP MXFP4` (`compressed-tensors` W4A16, E8M0 MSE) 混合精度版本**，补齐与 [`IteraCompute/Qwen3.8-27B-NVFP4`](https://huggingface.co/IteraCompute/Qwen3.8-27B-NVFP4) 的双格式旗舰矩阵：

- **单卡 24 GB 流畅部署**：将 `51.75 GiB` BF16 权重压缩至 **`18.47 GiB`**（节省 **`64.3%`**，平均 SQNR **`18.957 dB`**），兼容 RTX 4090 / A100 / H100（Marlin）、RTX 5090（Blackwell）及 AMD ROCm。
- **敏层 100% 原生 BF16**：全部 297 个视觉编码器张量（`model.visual.*`）、48 层 Gated DeltaNet 递归门控/卷积参数、`embed_tokens`、`lm_head` 及全部 `mtp.*` 均保持原生 BF16。

<!-- ITERACOMPUTE_ECOSYSTEM_START -->
---

## IteraCompute Ecosystem & More Open-Weight Releases

Want to skip local GPU setup or run frontier open-weight models inside a local-first desktop agent?

| Platform / Product | What It Offers | Quick Links |
| --- | --- | --- |
| **[IteraCompute API Platform](https://iteracompute.com/)** | Unified OpenAI & Anthropic-compatible API (`https://api.iteracompute.com/v1`) for DeepSeek, GLM, Kimi, Qwen & video models with `Auto` routing, prompt caching, Reserved throughput, and Dedicated GPU clusters. | [Live Model Catalog](https://iteracompute.com/models/) · [Auto Routing](https://iteracompute.com/auto/) · [Pricing](https://iteracompute.com/pricing/) · [API Docs](https://iteracompute.com/docs.html) |
| **[IteraBot](https://iteracompute.com/harness/)** | **Desktop AI Assistant** — local-first multi-agent workspace with parallel workers, inline human approval, local memory, and native MCP & Skill support. | [Overview](https://iteracompute.com/harness/) · [Microsoft Store](https://apps.microsoft.com/detail/9MT45W3LQC6N) · [GitHub Releases](https://github.com/IteraCompute/IteraBot-Releases) |
| **Open-Source Agent & Quantization Toolkits** | Streaming `NVFP4` / `OCP MXFP4` quantizer, `IteraCoder` two-stage SFT + ORPO training pipeline, `707+` audited Agent Skills, and `agent-connect`. | [`qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant) · [`iteracoder-4b-adaptive`](https://github.com/IteraCompute/iteracoder-4b-adaptive) · [`agent-skills-mcp`](https://github.com/IteraCompute/agent-skills-mcp) |

### More Open-Weight Releases by IteraCompute

| Model Release | Category | Verified Highlights |
| --- | --- | --- |
| [**`IteraCoder-27B-Adaptive`**](https://huggingface.co/IteraCompute/IteraCoder-27B-Adaptive) | 27B Flagship Adaptive SWE & Math | `66.7%` Pass@1 · `100%` tool-use · `Algo/Math +8.3 pp` · `19.18 GiB` NVFP4 (1× 24 GB) |
| [**`IteraCoder-4B-Adaptive`**](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive) | Compact Flagship Adaptive Fine-Tune | `+11.1 pp` Pass@1 · `-32.6%` fast `<think>` · `100%` tool-use · BF16 / NVFP4 / MXFP4 |
| [**`IteraCoder-0.8B-Adaptive`**](https://huggingface.co/IteraCompute/IteraCoder-0.8B-Adaptive) | Sub-1 GiB Edge Coding Agent | `+2.8 pp` Pass@1 · `Python/SWE +16.7 pp` · `0.96 GiB` NVFP4 · Vision & MTP intact |
| [**`Qwen4-35B-A3B-NVFP4`**](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-NVFP4) | 56.8B Sparse MoE + FP8 PLE | `24.58 GiB` GPU weights (`-63.7%`) · `20.48 dB` SQNR · Single 32 GB RTX 5090 |
| [**`clef-2-MXFP4`**](https://huggingface.co/IteraCompute/clef-2-MXFP4) | Cloudflare 56.8B Decision MoE | `23.63 GiB` GPU + BF16 `joint_head` · First OCP MXFP4 build · 1× 32 GB GPU |
| [**`Sophon-Realtime-v2-29B-NVFP4`**](https://huggingface.co/IteraCompute/Sophon-Realtime-v2-29B-NVFP4) | 29B Full-Duplex Voice + Vision | `18.26 GiB` Thinker (`23.51 GiB` full) · World's first NVFP4 · BF16 Talker/ASR |

Browse the full catalog: [IteraCoder Adaptive Family (0.8B / 2B / 4B / 9B / 27B)](https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-family-08b-2b-4b-9b-27b-6b18fca94c0b2c3f98c28deb) · [All 60 Verified NVFP4 & MXFP4 Quantizations](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775) · [IteraCompute Organization Hub](https://huggingface.co/IteraCompute)
<!-- ITERACOMPUTE_ECOSYSTEM_END -->

---

<div align="center">

Maintained by **[IteraCompute](https://iteracompute.com/)** · [Hugging Face Org](https://huggingface.co/IteraCompute) · [NVFP4 & MXFP4 Collection](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775) · [Open-Source Quantization Toolkit](https://github.com/IteraCompute/qwen4-35b-a3b-quant)

</div>
