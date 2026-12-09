---
license: apache-2.0
base_model:
  - master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored
  - google/gemma-4-26B-A4B-it
base_model_relation: quantized
library_name: basalt
pipeline_tag: image-text-to-text
language:
  - en
  - zh
tags:
  - basalt
  - nvfp4
  - gemma4
  - gemma-4-26b-a4b
  - moe
  - uncensored
  - abliterated
  - post-trained
  - coding
  - tool-calling
  - multimodal
  - jumping
  - master-is-six
---

# Jumping-Omni-Gemma-4-26B-A4B-Uncensored-NVFP4-Basalt

> 👑 **实力杯型：`跨生态新旗舰 · 26B-A4B 超大杯上 · Tier S+`** — Self-contained **`16.77 GiB`** [Basalt](https://github.com/jesdga95/basalt) v2 native **Blackwell (`sm_120`)** pack built from [**`Jumping-Omni-Gemma-4-26B-A4B-Uncensored`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored) (**26B total / 4B active MoE + native `gemma4v` Vision** · `HumanEval 96.3%` `+1.2 pp` · `Tool-Call +10%` · `0/12` refusal · `0` slop).

<p align="center">
  <img src="https://img.shields.io/badge/Format-Blackwell_NVFP4_Basalt_v2-76b900?style=flat-square&logo=nvidia" alt="NVFP4 Basalt"/>
  <img src="https://img.shields.io/badge/Pack_Size-16.77_GiB_(4B_Active)-2979ff?style=flat-square" alt="Pack Size"/>
  <img src="https://img.shields.io/badge/HumanEval_Base-96.3%25_(+1.2_pp)-00c853?style=flat-square" alt="HE 96.3%"/>
  <img src="https://img.shields.io/badge/VLM_Vision-Native_gemma4v-f472b6?style=flat-square" alt="Vision"/>
  <img src="https://img.shields.io/badge/License-Apache--2.0-00bfa5?style=flat-square" alt="Apache-2.0"/>
</p>

> ❤️ **Running Blackwell NVFP4 on RTX 5090 / 5080? Click Like on this repo!**

---

<!-- CROSS_FORMAT_SWITCHER_START -->
## 🔀 Switch Format for Your Hardware (`Jumping-Omni-Gemma-4-26B-A4B` 5-Format Grand Slam)

| Your Hardware / Runtime | Format | Repository | Size / Notes |
| :--- | :--- | :--- | :--- |
| **Windows / Linux / Mac (`llama.cpp`, LM Studio, Ollama)** | **GGUF (`imatrix`)** | [**`Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF) | `11.5–25.0 GiB` · 12GB–32GB GPUs (4B active!) |
| **RTX 5090 / 5080 / Blackwell (`Basalt` + Vision)** | **NVFP4 Basalt v2** | **You are here (`NVFP4-Basalt`)** | `16.77 GiB` · Native Blackwell + `gemma4v` |
| **Apple Silicon Mac (32GB–64GB+ Unified RAM)** | **MLX 6-bit** | [**`Jumping-Omni-Gemma-4-26B-A4B-Uncensored-MLX-6bit`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-MLX-6bit) | `20.16 GiB` · Near-lossless MoE (4B active!) |
| **Apple Silicon Mac (24GB+ Unified RAM)** | **MLX 4-bit** | [**`Jumping-Omni-Gemma-4-26B-A4B-Uncensored-MLX-4bit`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-MLX-4bit) | `14.29 GiB` · Blazing 100+ tok/s on 24GB MacBook Pro |
| **Fine-tuning / Merging / Full Audit** | **BF16 Safetensors** | [**`Jumping-Omni-Gemma-4-26B-A4B-Uncensored`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored) | `48.07 GiB` · Full weights + 164 raw JSONL traces |
<!-- CROSS_FORMAT_SWITCHER_END -->

---

## 🚀 Quick Start (NVIDIA Blackwell · Basalt)

- **Direct Download**: [**`BASE.basalt`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-NVFP4-Basalt/resolve/main/BASE.basalt) (`16.77 GiB`, SHA-256 verified in [`SHA256SUMS.txt`](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-NVFP4-Basalt/blob/main/SHA256SUMS.txt))

```bash
hf download master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-NVFP4-Basalt BASE.basalt --local-dir models
bin/basalt serve models/BASE.basalt --kv int8 --vision dynamic
```

*Parent benchmarks & 164 raw evalplus JSONL traces: [`master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored`](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored) · [`MODEL_MANIFEST.json`](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-NVFP4-Basalt/blob/main/MODEL_MANIFEST.json)*
