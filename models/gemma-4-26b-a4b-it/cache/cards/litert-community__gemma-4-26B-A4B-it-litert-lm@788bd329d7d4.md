---
license: apache-2.0
base_model:
- google/gemma-4-26B-A4B-it
base_model_relation: quantized
tags:
  - litert-lm
---
# litert-community/gemma-4-26B-A4B-it-litert-lm

Main Model Card: [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)

This repository provides the Gemma 4 26B (A4B) mixture-of-experts model in LiteRT-LM format for deployment on desktop and web. Please check back regularly for updates on wider platform support and further improvements. The latest unified [`gemma-4-26B-A4B-it.litertlm`](https://huggingface.co/litert-community/gemma-4-26B-A4B-it-litert-lm/blob/main/gemma-4-26B-A4B-it.litertlm) and GPU-specific [`gemma-4-26B-A4B-it-gpu.litertlm`](https://huggingface.co/litert-community/gemma-4-26B-A4B-it-litert-lm/blob/main/gemma-4-26B-A4B-it-gpu.litertlm) releases support text, vision, and Multi-Token Prediction (MTP) speculative decoding.

Gemma is a family of lightweight, state-of-the-art open models from Google, built from the same research and technology used to create the Gemini models. This particular Gemma 4 model is a medium size so it is ideal for desktop use cases. By running this model on device, users can have private access to Generative AI technology without even requiring an internet connection.

These models are provided in the `.litertlm` format for use with the LiteRT-LM
framework. LiteRT-LM is a specialized orchestration layer built directly on top
of LiteRT, Google’s high-performance multi-platform runtime trusted by millions
of Android and edge developers. LiteRT provides the foundational hardware
acceleration via XNNPack for CPU, ML Drift for GPU, and vendor accelerators such
as NVIDIA TensorRT-RTX. LiteRT-LM adds the specialized GenAI libraries and APIs,
such as KV-cache management, prompt templating, and function calling. This
integrated stack is the same technology powering the Google AI Edge Gallery
showcase app.

The model is provided as a QAT quantized model with blockwise int4 weights and
float activations.

## Available Model Files

| Model File | Variant | Size | Backends / Platforms | Capabilities | LiteRT-LM Requirement |
| :--- | :--- | ---: | :--- | :--- | :--- |
| [`gemma-4-26B-A4B-it.litertlm`](https://huggingface.co/litert-community/gemma-4-26B-A4B-it-litert-lm/blob/main/gemma-4-26B-A4B-it.litertlm) | **Unified** *(recommended for Desktop)* | 16.9 GB | Multi-backend desktop: **NVIDIA TensorRT-RTX** (Linux, Windows), **Apple Metal** (macOS) | Text, Vision, **MTP speculative decoding** | **Preview:** `litert-lm-nightly` *(stable support coming soon in **v0.21.0**)* |
| [`gemma-4-26B-A4B-it-gpu.litertlm`](https://huggingface.co/litert-community/gemma-4-26B-A4B-it-litert-lm/blob/main/gemma-4-26B-A4B-it-gpu.litertlm) | **GPU-specific** *(recommended for long-context, cross-vendor GPU, and Web)* | 16.7 GB | **WebGPU** (Linux, Windows, Web), **Apple Metal** (macOS) | Text, Vision, **MTP speculative decoding**, **up to 256K context** | **v0.21.0+** (`v0.17.1+` for unoptimized text only, `v0.19.1+` for vision) |

## Quick Start

### Unified Model (`gemma-4-26B-A4B-it.litertlm`)

[`gemma-4-26B-A4B-it.litertlm`](https://huggingface.co/litert-community/gemma-4-26B-A4B-it-litert-lm/blob/main/gemma-4-26B-A4B-it.litertlm)
(16.9 GB) is our new unified desktop model running on the **LiteRT Compiled
Model API**. It supports multiple hardware backends from a single file, adding
**Multi-Token Prediction (MTP)** speculative decoding, integration with
[NVIDIA TensorRT-RTX](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/index.html)
on NVIDIA RTX GPUs, and optimized **Apple Metal** acceleration on Apple Silicon
via ML Drift.

> **Preview (v0.21.0 coming soon):** Running `gemma-4-26B-A4B-it.litertlm` with
> NVIDIA TensorRT-RTX, Apple Metal, and Multi-Token Prediction (MTP) currently
> requires the **LiteRT-LM nightly build** (`litert-lm-nightly`, plus
> `ai-edge-litert-sdk-nvidia-nightly` for NVIDIA TensorRT-RTX, Python 3.11 or
> later). Stable release support is coming soon in **LiteRT-LM v0.21.0**.

#### NVIDIA RTX GPUs (NVIDIA TensorRT-RTX)

LiteRT-LM selects TensorRT-RTX through `--backend=npu` on Linux (x86_64) and
Windows 11 (x64 and ARM64) with an NVIDIA RTX 30 series GPU or newer (16 GB VRAM
minimum).

```bash
# Install the LiteRT-LM nightly CLI and the LiteRT NVIDIA TensorRT-RTX package
uv tool install litert-lm-nightly --with ai-edge-litert-sdk-nvidia-nightly
# Or with pip:
# pip install --pre --upgrade litert-lm-nightly ai-edge-litert-sdk-nvidia-nightly

# Run with NVIDIA TensorRT-RTX and MTP speculative decoding
litert-lm run \
  --from-huggingface-repo=litert-community/gemma-4-26B-A4B-it-litert-lm \
  gemma-4-26B-A4B-it.litertlm \
  --backend=npu \
  --speculative-decoding=adaptive
```

#### Apple Silicon (Apple Metal)

```bash
# Install the LiteRT-LM nightly CLI
uv tool install litert-lm-nightly
# Or with pip:
# pip install --pre --upgrade litert-lm-nightly

# Run with Apple Metal acceleration and MTP speculative decoding
litert-lm run \
  --from-huggingface-repo=litert-community/gemma-4-26B-A4B-it-litert-lm \
  gemma-4-26B-A4B-it.litertlm \
  --backend=gpu \
  --vision-backend=gpu \
  --speculative-decoding=adaptive
```

Speculative decoding (`--speculative-decoding`) defaults to `off`. Pass
`adaptive` to speculate when measured faster than plain decode, or `on` to
speculate on every decode step.

### GPU-Specific Model (`gemma-4-26B-A4B-it-gpu.litertlm`)

[`gemma-4-26B-A4B-it-gpu.litertlm`](https://huggingface.co/litert-community/gemma-4-26B-A4B-it-litert-lm/blob/main/gemma-4-26B-A4B-it-gpu.litertlm)
(16.7 GB) is purpose-built for cross-vendor GPU execution across **Apple Metal**
(macOS), **WebGPU / Direct3D 12** (Windows), **WebGPU / Vulkan** (Linux), and **Web** (WebGPU). It scales
cleanly to **256K context**, supports an optional **INT8 KV cache**, and starts
quickly via direct memory-mapped weights with **zero on-disk weight cache** for text and MTP components. It is memory-aware,
so it may optimize for the reported available GPU memory. It is GPU-only, accelerated by ML Drift.

> **Requirement:** Running `gemma-4-26B-A4B-it-gpu.litertlm` on Desktop requires
> **LiteRT-LM v0.21.0 or later** for full support. Use this variant if you target any of the following:
> - Longer context lengths
> - GPU memory-constrained devices (e.g., 16 GB discrete or 32 GB unified)
> - Non-NVIDIA GPUs on Windows or Linux
> - Web
> - Minimal HD footprint

```bash
# Install or upgrade the LiteRT-LM CLI (v0.21.0+)
uv tool install --upgrade litert-lm
# Or with pip:
# pip install -U litert-lm

# Run on Desktop GPU with 64K context using INT8 KV cache for lower memory & faster decode
litert-lm run \
  --from-huggingface-repo=litert-community/gemma-4-26B-A4B-it-litert-lm \
  gemma-4-26B-A4B-it-gpu.litertlm \
  --backend=gpu \
  --vision-backend=gpu \
  --max-num-tokens=65536 \
  --kv-cache-type=INT8
```

Speculative decoding (`--speculative-decoding`) defaults to `off`. Pass
`adaptive` to speculate when measured faster than plain decode, or `on` to
speculate on every decode step.

<div align="center">

| [<svg xmlns="http://www.w3.org/2000/svg" height="72px" viewBox="0 -960 960 960" width="72px" fill="currentColor"><path d="M320-120v-40l80-80H160q-33 0-56.5-23.5T80-320v-440q0-33 23.5-56.5T160-840h640q33 0 56.5 23.5T880-760v440q0 33-23.5 56.5T800-240H560l80 80v40H320ZM160-440h640v-320H160v320Zm0 0v-320 320Z"/></svg>](https://ai.google.dev/edge/litert-lm/cli) |  [<svg xmlns="http://www.w3.org/2000/svg" height="72px" viewBox="0 -960 960 960" width="72px" fill="currentColor"><path d="M838-79 710-207v103h-60v-206h206v60H752l128 128-42 43Zm-358-1q-83 0-156-31.5T197-197q-54-54-85.5-126.36T80-478q0-83.49 31.5-156.93Q143-708.36 197-762.68 251-817 324-848.5 397-880 480-880t156 31.5q73 31.5 127 85.82 54 54.32 85.5 127.75Q880-561.49 880-478q0 23-2 44.5t-7 43.5h-63q6-21.67 9-43.33 3-21.67 3-44.47 0-22.8-2.95-45.6-2.94-22.8-8.83-45.6H648q2 23 4 45.5t2 45q0 22.5-1.25 44.5T649-390h-61q3-22 4.5-44t1.5-44q0-22.75-1.5-45.5T588-569H373.42q-3.42 23-4.92 45.5t-1.5 45q0 22.5 1.5 44.5t4.5 44h197v60H384q14 53 34 104t62 86q23 0 45-2.5t45-7.5v60q-23 5-45 7.5T480-80ZM151.78-390H312q-2.5-22-3.75-44T307-478q0-22.75 1-45.5t3-45.5H151.71q-5.85 22.8-8.78 45.6-2.93 22.8-2.93 45.6t2.95 44.47q2.94 21.66 8.83 43.33ZM172-629h149.59q11.41-48 28.91-93.5T395-810q-71 24-129.5 69.5T172-629Zm222 478q-26-41-43.5-86T323-330H172q33 67 91 114t131 65Zm-10-478h193q-13-54-36-104t-61-89q-38 40-61 89.5T384-629Zm255.34 0H788q-35-66-93-112t-129-68q27 41 44.5 86.5t28.84 93.5Z"/></svg>](https://google-ai-edge.github.io/LiteRT-LM/web_demos/chat/index.html) |
| :---: | :---: |
| [Desktop](https://ai.google.dev/edge/litert-lm/cli)| [Web](https://google-ai-edge.github.io/LiteRT-LM/web_demos/chat/index.html) |

</div>

## Performance

### Unified Model (`gemma-4-26B-A4B-it.litertlm`)

#### NVIDIA TensorRT-RTX

Benchmarks below were measured on `gemma-4-26B-A4B-it.litertlm` with NVIDIA
TensorRT-RTX.

**NVIDIA GeForce RTX 5080**

| Context | Prefill tokens | Prefill (tokens/sec) | Decode (tokens/sec) | MTP decode (tokens/sec) | MTP speedup | MTP acceptance |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2k | 1,024 | 11,920 | 236.3 | 299.4 | 1.27x | 47.2% |
| 4k | 3,072 | 11,659 | 231.8 | 313.0 | 1.35x | 52.1% |
| 8k | 7,168 | 11,141 | 226.1 | 293.0 | 1.30x | 49.6% |
| 16k | 15,360 | 10,323 | 214.9 | 259.6 | 1.21x | 45.6% |
| 32k | 31,744 | 8,988 | 192.1 | 227.3 | 1.18x | 44.6% |
| 64k | 64,512 | 7,157 | 159.8 | 189.9 | 1.19x | 45.5% |

**NVIDIA GeForce RTX 5090 Laptop GPU**

| Context | Prefill tokens | Prefill (tokens/sec) | Decode (tokens/sec) | MTP decode (tokens/sec) | MTP speedup | MTP acceptance |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2k | 1,024 | 7,804 | 161.1 | 202.7 | 1.26x | 44.1% |
| 4k | 3,072 | 8,115 | 164.0 | 196.7 | 1.20x | 41.4% |
| 8k | 7,168 | 7,872 | 158.4 | 246.2 | 1.55x | 62.7% |
| 16k | 15,360 | 7,273 | 150.4 | 195.7 | 1.30x | 49.7% |
| 32k | 31,744 | 6,233 | 134.1 | 173.2 | 1.29x | 49.7% |
| 64k | 64,512 | 4,837 | 108.1 | 123.0 | 1.14x | 41.4% |

**NVIDIA RTX Spark**

| Context | Prefill tokens | Prefill (tokens/sec) | Decode (tokens/sec) | MTP decode (tokens/sec) | MTP speedup | MTP acceptance |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2k | 1,024 | 5,344 | 91.7 | 110.8 | 1.21x | 44.1% |
| 4k | 3,072 | 4,921 | 90.7 | 123.7 | 1.36x | 55.0% |
| 8k | 7,168 | 4,689 | 87.4 | 126.6 | 1.45x | 60.7% |
| 16k | 15,360 | 4,369 | 82.3 | 107.0 | 1.30x | 54.6% |
| 32k | 31,744 | 3,687 | 72.7 | 94.4 | 1.30x | 54.7% |
| 64k | 64,512 | 2,902 | 60.7 | 77.7 | 1.28x | 55.3% |

**Quality Evaluation (LiveCodeBench v6, 64K context)**

| Mode | Score |
| :--- | ---: |
| With MTP | 132/175 (75.4%) |
| Without MTP | 127/175 (72.6%) |

#### Apple Metal

Benchmarks below were measured on `gemma-4-26B-A4B-it.litertlm` with Apple
Metal (MTP off).

**Mac Studio (Apple M5 Max, 32-core GPU, 36 GB unified memory)**

| Context | Prefill tokens | Prefill (tokens/sec) | Decode (tokens/sec) | Peak memory |
| :--- | ---: | ---: | ---: | ---: |
| 2k | 1,024 | 4,516.1 | 105.5 | 15.63 GB |
| 4k | 3,072 | 4,483.7 | 104.3 | 15.74 GB |
| 8k | 7,168 | 4,329.4 | 102.4 | 15.85 GB |
| 16k | 15,360 | 4,037.7 | 97.1 | 16.02 GB |
| 32k | 31,744 | 3,389.2 | 89.3 | 16.45 GB |
| 64k | 64,512 | 2,635.3 | 76.8 | 17.38 GB |

### GPU-Specific Model (`gemma-4-26B-A4B-it-gpu.litertlm`)

Desktop benchmarks below were measured on `gemma-4-26B-A4B-it-gpu.litertlm`
(16.7 GB on disk) using real-text documentation prompts for Windows and Linux,
and synthetic prompts for macOS (see note below), with `~context - 1024`
prefill tokens, 256 decode tokens, MTP off, autosized local ringbuffers, and
zero on-disk weight caching.

Each table compares **FP16** (default) and **INT8**
(`--kv-cache-type=INT8`) KV caches. *Init. time* reports warm engine
initialization (`CreateEngine` wall time). *Peak GPU memory* reports the peak
resident GPU memory of the process during the run; on unified-memory devices it
is drawn from system RAM. CPU-side process memory is not included.

#### macOS (Apple Metal)

**Mac Studio (Apple M5 Max, 32-core GPU, 36 GB unified memory)**

| Context | KV cache | Prefill tokens | Prefill (tokens/sec) | Decode (tokens/sec) | Peak GPU memory | Init. time (sec) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 16k | FP16 | 15,360 | 3,799.4 | 94.0 | 14.58 GiB | 2.32 |
| 16k | INT8 | 15,360 | 3,610.4 | 96.2 | 14.88 GiB | 2.33 |
| 32k | FP16 | 31,744 | 3,294.7 | 85.7 | 14.93 GiB | 2.32 |
| 32k | INT8 | 31,744 | 3,015.4 | 88.9 | 15.06 GiB | 2.33 |
| 64k | FP16 | 64,512 | 2,707.3 | 72.6 | 15.65 GiB | 2.32 |
| 64k | INT8 | 64,512 | 2,551.4 | 76.6 | 15.41 GiB | 2.34 |
| 128k | FP16 | 130,048 | 1,765.0 | 54.4 | 17.10 GiB | 2.38 |
| 128k | INT8 | 130,048 | 1,726.0 | 61.9 | 16.11 GiB | 2.40 |
| 256k | FP16 | 261,120 | 1,097.8 | 35.2 | 20.47 GiB | 2.38 |
| 256k | INT8 | 261,120 | 1,059.1 | 44.8 | 18.49 GiB | 2.40 |

> *Note:* Unlike the Windows and Linux tables below (which use real-text
> documentation prompts), this macOS table was generated with synthetic
> (padded) prompts to match the [Apple Metal](#apple-metal) benchmarks for
> `gemma-4-26B-A4B-it.litertlm` above. With real text prompts, peak GPU memory
> would be `0.39 GiB` higher for all rows, due to `filter_channel_content_from_kv_cache=true`.

#### Windows (WebGPU / Direct3D 12)

**NVIDIA GeForce RTX 5090 Laptop GPU (24 GB VRAM)**

| Context | KV cache | Prefill tokens | Prefill (tokens/sec) | Decode (tokens/sec) | Peak GPU memory | Init. time (sec) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 16k | FP16 | 15,360 | 1,772.6 | 95.0 | 15.36 GiB | 6.72 |
| 16k | INT8 | 15,360 | 1,747.2 | 98.5 | 15.68 GiB | 6.38 |
| 32k | FP16 | 31,740 | 1,532.9 | 85.8 | 16.20 GiB | 6.29 |
| 32k | INT8 | 31,740 | 1,562.4 | 93.6 | 16.89 GiB | 6.29 |
| 64k | FP16 | 64,508 | 1,234.3 | 57.0 | 16.63 GiB | 6.85 |
| 64k | INT8 | 64,508 | 1,221.6 | 60.8 | 16.41 GiB | 6.48 |
| 128k | FP16 | 130,044 | 810.7 | 37.7 | 18.16 GiB | 6.53 |
| 128k | INT8 | 130,044 | 813.6 | 41.8 | 17.05 GiB | 6.65 |
| 256k | FP16 | 261,112 | 446.2 | 23.2 | 20.86 GiB | 6.95 |
| 256k | INT8 | 261,112 | 464.4 | 26.0 | 18.50 GiB | 6.77 |

**AMD Radeon 8060S (128 GB unified memory)**

| Context | KV cache | Prefill tokens | Prefill (tokens/sec) | Decode (tokens/sec) | Peak GPU memory | Init. time (sec) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 16k | FP16 | 15,360 | 522.8 | 46.7 | 15.26 GiB | 11.86 |
| 16k | INT8 | 15,360 | 529.7 | 46.8 | 15.33 GiB | 12.16 |
| 32k | FP16 | 31,740 | 446.2 | 42.6 | 15.87 GiB | 12.39 |
| 32k | INT8 | 31,740 | 454.8 | 44.8 | 16.00 GiB | 12.20 |
| 64k | FP16 | 64,508 | 329.7 | 35.3 | 16.57 GiB | 12.33 |
| 64k | INT8 | 64,508 | 341.4 | 38.2 | 16.33 GiB | 12.27 |
| 128k | FP16 | 130,044 | 196.4 | 27.2 | 17.98 GiB | 11.83 |
| 128k | INT8 | 130,044 | 218.8 | 29.9 | 17.00 GiB | 12.01 |
| 256k | FP16 | 261,112 | 93.6 | 17.6 | 20.80 GiB | 12.54 |
| 256k | INT8 | 261,112 | 112.1 | 20.3 | 18.33 GiB | 12.65 |

**Intel Arc B390 GPU (32 GB unified memory)**

| Context | KV cache | Prefill tokens | Prefill (tokens/sec) | Decode (tokens/sec) | Peak GPU memory | Init. time (sec) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 16k | FP16 | 15,360 | 552.9 | 25.7 | 15.30 GiB | 18.30 |
| 16k | INT8 | 15,360 | 537.7 | 25.8 | 15.59 GiB | 19.14 |
| 32k | FP16 | 31,740 | 419.5 | 22.1 | 16.12 GiB | 19.00 |
| 32k | INT8 | 31,740 | 420.6 | 23.4 | 16.27 GiB | 19.17 |
| 64k | FP16 | 64,508 | 319.0 | 18.8 | 16.32 GiB | 19.57 |
| 64k | INT8 | 64,508 | 311.3 | 20.8 | 16.32 GiB | 19.45 |

#### Linux (WebGPU / Vulkan)

**NVIDIA GeForce RTX 5080 Laptop GPU (16 GB VRAM)**

| Context | KV cache | Prefill tokens | Prefill (tokens/sec) | Decode (tokens/sec) | Peak GPU memory | Init. time (sec) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 16k | FP16 | 15,360 | 1,416.4 | 79.8 | 14.97 GiB | 7.59 |
| 16k | INT8 | 15,360 | 1,489.4 | 81.0 | 15.24 GiB | 8.76 |
| 32k* | FP16 | 31,740 | 1,317.7 | 73.7 | 15.23 GiB | 11.92 |
| 32k* | INT8 | 31,740 | 1,345.8 | 77.0 | 15.17 GiB | 9.55 |
| 64k* | INT8 | 64,508 | 1,117.3 | 63.3 | 15.28 GiB | 9.39 |

> *Note:* Rows marked `*` were measured with experimental `--head-chunked-attention-mib=32`
> to fit attention buffers inside 16 GB VRAM.

#### Quality Evaluation (LiveCodeBench v6, 32K context)

| KV cache | MTP | Score |
| :--- | :--- | ---: |
| FP16 (default) | Off | 133/175 (76.0%) |
| FP16 (default) | On | 123/175 (70.3%) |
| INT8 (`--kv-cache-type=INT8`) | Off | 127/175 (72.6%) |
| INT8 (`--kv-cache-type=INT8`) | On | 130/175 (74.3%) |

#### Web

Web benchmarks were taken in Chrome using 1024 prefill tokens and 256 decode tokens with a context length of 1280 tokens. The model can support up to 256k context length.

| Device &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;| Backend | Quantization | Prefill (tokens/sec) | Decode (tokens/sec) | <span style="white-space: nowrap;">Time-to-first</span>-token (sec) | Model size (MB) | GPU Memory (MB) | Peak CPU Memory (MB) |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| MacBook Pro 2024 (M4 Max) 48GB | GPU | Q4_0 | 968 | 51 | 14.0 | 16392 | ~15000 | ~3600 |

## Build with Gemma 4 26B (A4B) and LiteRT-LM

Ready to integrate this into your product? Get started [with LiteRT-LM documentation](https://ai.google.dev/edge/litert-lm/overview).

For sample apps, see [google-ai-edge/litert-samples](https://github.com/google-ai-edge/litert-samples).
