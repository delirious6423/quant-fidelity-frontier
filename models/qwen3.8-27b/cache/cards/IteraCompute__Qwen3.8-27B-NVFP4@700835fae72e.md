---
license: apache-2.0
language:
  - en
  - zh
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: transformers
pipeline_tag: image-text-to-text
tags:
  - qwen3.8
  - nvfp4
  - modelopt
  - blackwell
  - rtx-5090
  - vllm
  - quantization
  - conversational
  - iteracompute
thumbnail: https://huggingface.co/IteraCompute/Qwen3.8-27B-NVFP4/resolve/main/assets/iteracompute-cover.png
---

<div align="center">

<!-- ITERACOMPUTE_HERO_START -->
<p align="center">
  <a href="https://iteracompute.com/models/">
    <img src="assets/iteracompute-cover.png" alt="Qwen3.8-27B-NVFP4 — IteraCompute" width="100%" />
  </a>
</p>
<!-- ITERACOMPUTE_HERO_END -->

# Qwen3.8-27B — NVFP4 Deployment Edition

**Open-weight single-RTX-5090 `NVFP4` deployment release maintained by [IteraCompute](https://iteracompute.com/).**  
**17.92 GB verified Safetensors · 262K configured context · FP8 KV Cache + Chunked Prefill + Reasoning/Tool-Call vLLM config**

[![Weights](https://img.shields.io/badge/Weights-17.92_GB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/Qwen3.8-27B-NVFP4)
[![Format](https://img.shields.io/badge/Format-NVFP4_ModelOpt-090D16?style=flat-square)](#checkpoint)
[![Context](https://img.shields.io/badge/Context-262K_Tokens-0055FF?style=flat-square)](#checkpoint)
[![License](https://img.shields.io/badge/License-Apache_2.0-10B981?style=flat-square)](LICENSE)
[![Qwen4 Live](https://img.shields.io/badge/Qwen4_Live-35B--A3B_NVFP4_%26_MXFP4-6366F1?style=flat-square)](#qwen-4-nvfp4--mxfp4-are-now-live)
[![HF Collection](https://img.shields.io/badge/HF_Collection-37_FP4_Models-F59E0B?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)
[![IteraCompute API](https://img.shields.io/badge/API-iteracompute.com-087DFF?style=flat-square)](https://iteracompute.com/models/)
[![IteraBot Desktop](https://img.shields.io/badge/IteraBot-Desktop_AI_Assistant-10B981?style=flat-square)](https://iteracompute.com/harness/)

[Checkpoint](#checkpoint) · [Download & Verify](#download-and-verify) · [Serve with vLLM](#serve-with-vllm) · [Qwen 4 Live Now](#qwen-4-nvfp4--mxfp4-are-now-live) · [Source & License](#source-and-license) · [中文说明](#中文说明)

</div>

---

An open-weight deployment release maintained by [IteraCompute](https://iteracompute.com/) for efficient inference on NVIDIA Blackwell GPUs, with our RTX 5090 serving configuration and deployment guide.

IteraCompute's deployment optimization brings together FP8 KV cache, chunked prefill, prefix caching, scheduling, and OpenAI-compatible reasoning/tool-call integration. The serving example below describes this deployment approach. The original checkpoint tensors and model configuration remain unchanged; this edition documents our deployment work rather than a new training or quantization run.

---

## Checkpoint

| Item | Details |
| --- | --- |
| Model | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) |
| Quantization | NVIDIA Model Optimizer NVFP4; see `config.json` and `hf_quant_config.json` for layer coverage |
| Weight files | Two Safetensors shards, `17,916,112,584` bytes in total (~**17.92 GB**) |
| Configuration architecture | `Qwen3_5ForConditionalGeneration` / `qwen3_5`, as supplied upstream |
| Configured maximum context | `262,144` tokens, input and output combined |
| IteraCompute deployment | vLLM 0.31.0, one RTX 5090 32 GB per instance, FP8 KV cache |
| License | Apache 2.0; retain [LICENSE](LICENSE) and upstream notices |

NVFP4 execution requires compatible Blackwell hardware and engine support. Available context and concurrency depend on engine settings and memory. The checkpoint's context configuration is separate from the limits of any hosted API plan. This release does not add a new quality evaluation or benchmark; figures in the preserved source card belong to its authors and their stated test conditions.

---

## Download and verify

```bash
hf download IteraCompute/Qwen3.8-27B-NVFP4 --local-dir ./Qwen3.8-27B-NVFP4
cd Qwen3.8-27B-NVFP4
sha256sum -c SHA256SUMS
```

For reproducible use, add `--revision <full-commit-sha>` with a commit from this repository's history. `SHA256SUMS` covers the checkpoint, serving files, and preserved upstream documentation. `release.json` records the source commit and confirms comparison with the deployed checkpoint.

---

## Serve with vLLM

The following settings reflect IteraCompute's vLLM 0.31.0 deployment. Install an appropriate CUDA/Blackwell build of vLLM in a separate environment, then run:

```bash
vllm serve ./Qwen3.8-27B-NVFP4 \
  --served-model-name qwen3.8-27b-nvfp4 \
  --host 127.0.0.1 --port 8000 \
  --quantization modelopt \
  --tensor-parallel-size 1 \
  --max-model-len 262144 \
  --gpu-memory-utilization 0.97 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 2048 \
  --kv-cache-dtype fp8 \
  --attention-backend FLASHINFER \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  --reasoning-parser qwen3
```

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-27b-nvfp4","messages":[{"role":"user","content":"Hello!"}],"max_tokens":256,"chat_template_kwargs":{"enable_thinking":false}}'
```

The example binds to localhost. Engine and driver compatibility must be checked for your environment. Use the included chat template for reasoning and tool calls; further upstream details are in [SOURCE_MODEL_CARD.md](SOURCE_MODEL_CARD.md).

---

## Qwen 4 NVFP4 & MXFP4 Are Now Live

**Upgrading to Qwen 4?** Our open-source **Qwen4-35B-A3B** mixed-precision checkpoints (single 32 GB RTX 5090 ready, with bit-exact official FP8 PLE and 100% BF16 attention, vision & MTP) are now public on Hugging Face:

| Qwen 4 Release | GPU-Resident Weights | Mean Expert SQNR | Single-GPU Target |
| --- | ---: | ---: | --- |
| [**`IteraCompute/Qwen4-35B-A3B-NVFP4`**](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-NVFP4) | **24.58 GiB** *(-63.7% vs BF16)* | **20.479 dB** | 1× 32 GB RTX 5090 (NVIDIA Blackwell) |
| [**`IteraCompute/Qwen4-35B-A3B-MXFP4`**](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-MXFP4) | **23.64 GiB** *(-65.1% vs BF16)* | **18.897 dB** | 1× 32 GB (Blackwell · Hopper/Ampere Marlin · ROCm) |

Explore all **`37`** public FP4 checkpoints in our [NVFP4 & MXFP4 Open-Weight Quantizations Collection](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775) and open-source scripts at [`github.com/IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant).

---

## About IteraCompute

IteraCompute provides OpenAI-compatible model inference. The former hosted Qwen3.8-27B API has been retired; the weights on this page remain available to download. See the [Auto guide](https://iteracompute.com/auto/) for current hosted access and allowances, and the [API documentation](https://iteracompute.com/docs.html) for setup.

This is an independent community distribution, unaffiliated with Qwen or NVIDIA. Original model and quantization credit remains with the respective upstream authors.

---

## Source and license

**Provenance:** The original model is from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B), and this NVFP4 quantization is from [`gittensor-model-hub/Qwen3.8-27B-NVFP4-RTX5090`](https://huggingface.co/gittensor-model-hub/Qwen3.8-27B-NVFP4-RTX5090). IteraCompute hosts this verified checkpoint and contributes deployment documentation. The weights and serving files are unchanged from the pinned source; we do not claim authorship of the original model or quantization. See [release.json](release.json) for the exact source revision and [SOURCE_MODEL_CARD.md](SOURCE_MODEL_CARD.md) for the preserved source documentation.

---

## 中文说明

**IteraCompute 部署优化版 `Qwen3.8-27B-NVFP4`** 提供经过 `SHA256SUMS` 校验的可下载权重及单卡 RTX 5090（32 GB）vLLM 推理部署配置（涵盖 FP8 KV Cache、Chunked Prefill、Prefix Caching 及思考/工具调用解析参数）。底层权重与模型配置保持上游原样，完整上游溯源与 Apache 2.0 许可说明见上文。

**Qwen 4 量化权重已正式上线**：如需体验新一代 Qwen 4，欢迎直接部署我们已公开发布的 [**`IteraCompute/Qwen4-35B-A3B-NVFP4`**](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-NVFP4)（GPU 权重 `24.58 GiB`，`20.479 dB` SQNR）与 [**`IteraCompute/Qwen4-35B-A3B-MXFP4`**](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-MXFP4)（GPU 权重 `23.64 GiB`，支持 Blackwell / Marlin / ROCm）。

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
| [**`IteraCoder-4B-Adaptive`**](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive) | First-Party Flagship Fine-Tune | `+11.1 pp` Pass@1 · `-32.6%` fast `<think>` · `100%` tool-use · BF16 / NVFP4 / MXFP4 |
| [**`IteraCoder-0.8B-Adaptive`**](https://huggingface.co/IteraCompute/IteraCoder-0.8B-Adaptive) | Sub-1 GiB Edge Coding Agent | `+2.8 pp` Pass@1 · `Python/SWE +16.7 pp` · `0.96 GiB` NVFP4 · Vision & MTP intact |
| [**`Qwen4-35B-A3B-NVFP4`**](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-NVFP4) | 56.8B Sparse MoE + FP8 PLE | `24.58 GiB` GPU weights (`-63.7%`) · `20.48 dB` SQNR · Single 32 GB RTX 5090 |
| [**`SOV-Omni-1-Mini-NVFP4`**](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-NVFP4) | 31.4B Audio-Native Voice Agent | `19.26 GiB` (`-67.1%`) · `20.47 dB` SQNR · BF16 Whisper + SwiGLU Projector |
| [**`MiniCPM5-15B-A2.5B-NVFP4`**](https://huggingface.co/IteraCompute/MiniCPM5-15B-A2.5B-NVFP4) | 15B 512K Sparse MoE Reasoning | `9.69 GiB` (`-65.3%`) · `20.45 dB` SQNR · Single 12–16 GB GPU |
| [**`Lumine2-NVFP4`**](https://huggingface.co/IteraCompute/Lumine2-NVFP4) | 9.65B Real-Time Multimodal VLM | `8.73 GiB` (`-51.5%`) · `20.47 dB` SQNR · BF16 27-Block Vision & DeltaNet SASH |

Browse the full catalog: [IteraCoder Adaptive Family (0.8B / 2B / 4B / 9B)](https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb) · [All 37 Verified NVFP4 & MXFP4 Quantizations](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775) · [IteraCompute Organization Hub](https://huggingface.co/IteraCompute)
<!-- ITERACOMPUTE_ECOSYSTEM_END -->

---

<div align="center">

Maintained by **[IteraCompute](https://iteracompute.com/)** · [Hugging Face Org](https://huggingface.co/IteraCompute) · [NVFP4 & MXFP4 Collection](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775) · [Open-Source Quantization Toolkit](https://github.com/IteraCompute/qwen4-35b-a3b-quant)  
<sub>Independent community deployment release under Apache 2.0, unaffiliated with Qwen or NVIDIA.</sub>

</div>
