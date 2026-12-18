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

This repository provides the Gemma 4 26B (A4B) mixture-of-experts model in LiteRT-LM format for deployment on desktop and web. Please check back regularly for updates on wider platform support and further improvements. The latest unified [`gemma-4-26B-A4B-it.litertlm`](https://huggingface.co/litert-community/gemma-4-26B-A4B-it-litert-lm/blob/main/gemma-4-26B-A4B-it.litertlm) release supports text, vision, and Multi-Token Prediction (MTP) speculative decoding.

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
| [`gemma-4-26B-A4B-it-gpu.litertlm`](https://huggingface.co/litert-community/gemma-4-26B-A4B-it-litert-lm/blob/main/gemma-4-26B-A4B-it-gpu.litertlm) | **GPU-specific** | 16.4 GB | Desktop GPU (Linux, macOS, Windows), **Web** (WebGPU) | Text, Vision | **v0.17.1+** (`v0.19.1+` for vision) |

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

> **Requirement:** Running `gemma-4-26B-A4B-it-gpu.litertlm` on Desktop requires
> **LiteRT-LM v0.17.1 or later** (v0.19.1 or later for vision). Use this variant
> if you are running on Web or staying on the current stable LiteRT-LM release.

<div align="center">

| [<svg xmlns="http://www.w3.org/2000/svg" height="72px" viewBox="0 -960 960 960" width="72px" fill="currentColor"><path d="M320-120v-40l80-80H160q-33 0-56.5-23.5T80-320v-440q0-33 23.5-56.5T160-840h640q33 0 56.5 23.5T880-760v440q0 33-23.5 56.5T800-240H560l80 80v40H320ZM160-440h640v-320H160v320Zm0 0v-320 320Z"/></svg>](https://ai.google.dev/edge/litert-lm/cli) |  [<svg xmlns="http://www.w3.org/2000/svg" height="72px" viewBox="0 -960 960 960" width="72px" fill="currentColor"><path d="M838-79 710-207v103h-60v-206h206v60H752l128 128-42 43Zm-358-1q-83 0-156-31.5T197-197q-54-54-85.5-126.36T80-478q0-83.49 31.5-156.93Q143-708.36 197-762.68 251-817 324-848.5 397-880 480-880t156 31.5q73 31.5 127 85.82 54 54.32 85.5 127.75Q880-561.49 880-478q0 23-2 44.5t-7 43.5h-63q6-21.67 9-43.33 3-21.67 3-44.47 0-22.8-2.95-45.6-2.94-22.8-8.83-45.6H648q2 23 4 45.5t2 45q0 22.5-1.25 44.5T649-390h-61q3-22 4.5-44t1.5-44q0-22.75-1.5-45.5T588-569H373.42q-3.42 23-4.92 45.5t-1.5 45q0 22.5 1.5 44.5t4.5 44h197v60H384q14 53 34 104t62 86q23 0 45-2.5t45-7.5v60q-23 5-45 7.5T480-80ZM151.78-390H312q-2.5-22-3.75-44T307-478q0-22.75 1-45.5t3-45.5H151.71q-5.85 22.8-8.78 45.6-2.93 22.8-2.93 45.6t2.95 44.47q2.94 21.66 8.83 43.33ZM172-629h149.59q11.41-48 28.91-93.5T395-810q-71 24-129.5 69.5T172-629Zm222 478q-26-41-43.5-86T323-330H172q33 67 91 114t131 65Zm-10-478h193q-13-54-36-104t-61-89q-38 40-61 89.5T384-629Zm255.34 0H788q-35-66-93-112t-129-68q27 41 44.5 86.5t28.84 93.5Z"/></svg>](https://huggingface.co/spaces/tylermullen/Gemma4) |
| :---: | :---: |
| [Desktop](https://ai.google.dev/edge/litert-lm/cli)| [Web](https://huggingface.co/spaces/tylermullen/Gemma4) |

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

Desktop benchmarks were taken using 8192 prefill tokens and 512 decode tokens with a context length of 16384 tokens via LiteRT-LM CLI. Model size is the size of the file on disk.

**Linux**

| Device &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;| Backend | Prefill (tokens/sec) | Decode (tokens/sec) | Init. time (sec) | Model size (MB) |
| :---- | :---- | :---- | :---- | :---- | :---- |
| NVidia 4090 24GB  | GPU | 4487 | 86 | 27.89 | 16392 |


**macOS**

| Device &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;| Backend | Prefill (tokens/sec) | Decode (tokens/sec) | Init. time (sec) | Model size (MB) | GPU Memory (MB) |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| MacBook Pro 2024 (M4 Max) 48GB  | GPU | 1430 | 77 | 8.83 | 16392 | ~16190 |


**Windows**

| Device &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;| Backend | Prefill (tokens/sec) | Decode (tokens/sec) | Init. time (sec) | Model size (MB) |
| :---- | :---- | :---- | :---- | :---- | :---- |
| NVidia 5080 16GB  | GPU | 1676 | 76 | 35.40 | 16392 |

**Web**

Web benchmarks were taken in Chrome using 1024 prefill tokens and 256 decode tokens with a context length of 1280 tokens. The model can support up to 256k context length.

| Device &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;| Backend | Quantization | Prefill (tokens/sec) | Decode (tokens/sec) | <span style="white-space: nowrap;">Time-to-first</span>-token (sec) | Model size (MB) | GPU Memory (MB) | Peak CPU Memory (MB) |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| MacBook Pro 2024 (M4 Max) 48GB | GPU | Q4_0 | 968 | 51 | 14.0 | 16392 | ~15000 | ~3600 |

## Build with Gemma 4 26B (A4B) and LiteRT-LM

Ready to integrate this into your product? Get started [with LiteRT-LM documentation](https://ai.google.dev/edge/litert-lm/overview).

For sample apps, see [google-ai-edge/litert-samples](https://github.com/google-ai-edge/litert-samples).