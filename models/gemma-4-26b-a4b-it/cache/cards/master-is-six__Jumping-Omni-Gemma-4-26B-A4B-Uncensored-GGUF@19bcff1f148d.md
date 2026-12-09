---
base_model:
  - google/gemma-4-26B-A4B-it
  - master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored
base_model_relation: quantized
library_name: gguf
pipeline_tag: image-text-to-text
license: apache-2.0
language:
  - en
  - zh
tags:
  - gguf
  - imatrix
  - gemma4
  - gemma-4-26b-a4b
  - moe
  - uncensored
  - abliterated
  - post-trained
  - sft
  - rl
  - coding
  - tool-calling
  - multimodal
  - llama.cpp
  - lm-studio
  - ollama
  - jumping
  - master-is-six
---

# Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF

<!-- CUP_TIER_BADGE_START -->
> 👑 **实力杯型：`跨生态新旗舰 · 26B-A4B 超大杯上 · Tier S+`（26B MoE 仅 4B 激活 · `HumanEval 96.3%` `+1.2 pp` · `Tool-Call +10%` · `0/12` 拒答 · `0` AI-Slop）** — 12GB–32GB 消费级显卡全显存直跑 **100+ tok/s**，无需任何 PLE/Engram 卸载！
<!-- CUP_TIER_BADGE_END -->

<p align="center">
  <img src="https://img.shields.io/badge/HumanEval_Base-96.3%25_(+1.2_pp)-00c853?style=flat-square" alt="HumanEval 96.3%"/>
  <img src="https://img.shields.io/badge/HumanEval+-92.1%25_(164_Raw_JSONL)-2979ff?style=flat-square" alt="HumanEval+ 92.1%"/>
  <img src="https://img.shields.io/badge/Tool--Call_JSON-8%2F10_(+10%25)-7c4dff?style=flat-square" alt="Tool-Call 8/10"/>
  <img src="https://img.shields.io/badge/Refusal--12-0%2F12_%7C_0_Slop-d50000?style=flat-square" alt="0/12 Refusal"/>
  <img src="https://img.shields.io/badge/Active_Params-4B_MoE_(12GB%2B_VRAM)-ff9100?style=flat-square" alt="4B Active"/>
  <img src="https://img.shields.io/badge/License-Apache--2.0-00bfa5?style=flat-square" alt="Apache-2.0"/>
</p>

> ❤️ **Blazing 100+ tok/s on your GPU with 4B-active Gemma-4 26B MoE? Drop a Like on this repo!**

---

<!-- CROSS_FORMAT_SWITCHER_START -->
## 🔀 Switch Format for Your Hardware (`Jumping-Omni-Gemma-4-26B-A4B` 5-Format Grand Slam)

| Your Hardware / Runtime | Format | Repository | Size / Notes |
| :--- | :--- | :--- | :--- |
| **Windows / Linux / Mac (`llama.cpp`, LM Studio, Ollama)** | **GGUF (`imatrix`)** | **You are here (`GGUF`)** | `11.5–25.0 GiB` · 12GB–32GB GPUs (4B active!) |
| **RTX 5090 / 5080 / Blackwell (`Basalt` + Vision)** | **NVFP4 Basalt v2** | [**`Jumping-Omni-Gemma-4-26B-A4B-Uncensored-NVFP4-Basalt`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-NVFP4-Basalt) | `16.77 GiB` · Native Blackwell + `gemma4v` |
| **Apple Silicon Mac (32GB–64GB+ Unified RAM)** | **MLX 6-bit** | [**`Jumping-Omni-Gemma-4-26B-A4B-Uncensored-MLX-6bit`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-MLX-6bit) | `20.16 GiB` · Near-lossless MoE (4B active!) |
| **Apple Silicon Mac (24GB+ Unified RAM)** | **MLX 4-bit** | [**`Jumping-Omni-Gemma-4-26B-A4B-Uncensored-MLX-4bit`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-MLX-4bit) | `14.29 GiB` · Blazing 100+ tok/s on 24GB MacBook Pro |
| **Fine-tuning / Merging / Full Audit** | **BF16 Safetensors** | [**`Jumping-Omni-Gemma-4-26B-A4B-Uncensored`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored) | `48.07 GiB` · Full weights + 164 raw JSONL traces |
<!-- CROSS_FORMAT_SWITCHER_END -->

---

## ⚡ 5-Second Download: Pick ONE File for Your GPU (`SHA256SUMS.txt` Verified)

> **Zero PLE / Engram Offload Needed!** Unlike 35B Qwen4 MoE, Gemma-4 26B-A4B fits **100% inside 12GB–32GB VRAM** with standard `llama.cpp`, LM Studio, and Ollama!

| Quant | Direct Download (Click to Download) | Disk Size | Recommended Hardware |
| :--- | :--- | ---: | :--- |
| **`Q6_K`** | [**`Jumping-Omni-Gemma-4-26B-A4B-Uncensored-Q6_K.gguf`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/resolve/main/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-Q6_K.gguf) | `21.08 GiB` | 24GB GPU Top Pick (RTX 3090/4090) / 32GB+ Mac — Near-lossless daily driver |
| **`Q5_K_M`** | [**`Jumping-Omni-Gemma-4-26B-A4B-Uncensored-Q5_K_M.gguf`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/resolve/main/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-Q5_K_M.gguf) | `17.82 GiB` | 24GB GPU (32K+ Big KV) / 32GB Mac — High-precision balance |
| **`Q4_K_M`** | [**`Jumping-Omni-Gemma-4-26B-A4B-Uncensored-Q4_K_M.gguf`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/resolve/main/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-Q4_K_M.gguf) | `15.64 GiB` | 16GB–24GB GPU — Classic imatrix 4-bit daily driver |
| **`IQ4_XS`** | [**`Jumping-Omni-Gemma-4-26B-A4B-Uncensored-IQ4_XS.gguf`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/resolve/main/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-IQ4_XS.gguf) | `12.96 GiB` | 16GB GPU Sweet Spot (RTX 5070 Ti / 4080) — 100% in VRAM + KV headroom |
| **`IQ3_M`** | [**`Jumping-Omni-Gemma-4-26B-A4B-Uncensored-IQ3_M.gguf`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/resolve/main/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-IQ3_M.gguf) | `11.54 GiB` | 12GB GPU (RTX 4070 / 3060 12G) — 100% in 12GB VRAM! |
| **`Q8_0`** | [**`Jumping-Omni-Gemma-4-26B-A4B-Uncensored-Q8_0.gguf`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/resolve/main/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-Q8_0.gguf) | `25.02 GiB` | 32GB RTX 5090 / 48GB+ GPU / 48GB+ Mac — Exact lossless benchmark reference |

**Companion Files:**
- **Multimodal Vision (`--mmproj`, `1.11 GiB`)**: [**`mmproj-Jumping-Omni-Gemma-4-26B-A4B-Uncensored-F16.gguf`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/resolve/main/mmproj-Jumping-Omni-Gemma-4-26B-A4B-Uncensored-F16.gguf)
- **Checksums & Manifest**: [`SHA256SUMS.txt`](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/blob/main/SHA256SUMS.txt) · [`MODEL_MANIFEST.json`](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/blob/main/MODEL_MANIFEST.json) · [`llms.txt`](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/blob/main/llms.txt)

---

## 🚀 1-Line Launch Commands (`llama.cpp` / LM Studio / Ollama)

```bash
# RTX 3090 / 4090 (24GB VRAM — Top Pick Q6_K + Vision):
llama-server   -m Jumping-Omni-Gemma-4-26B-A4B-Uncensored-Q6_K.gguf   --mmproj mmproj-Jumping-Omni-Gemma-4-26B-A4B-Uncensored-F16.gguf   -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 32768 --temp 0.6 --top-p 0.95 --port 8080

# RTX 5070 Ti / 4080 (16GB VRAM — IQ4_XS):
llama-server   -m Jumping-Omni-Gemma-4-26B-A4B-Uncensored-IQ4_XS.gguf   -ngl 99 -fa on -ctk q8_0 -ctv q4_0 -c 16384 --temp 0.6 --top-p 0.95 --port 8080

# RTX 4070 / 3060 (12GB VRAM — IQ3_M fits 100% in VRAM!):
llama-server   -m Jumping-Omni-Gemma-4-26B-A4B-Uncensored-IQ3_M.gguf   -ngl 99 -fa on -ctk q8_0 -ctv q4_0 -c 8192 --temp 0.6 --top-p 0.95 --port 8080

# Ollama Quick Run:
ollama run hf.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF:Q4_K_M
```

> **LM Studio Users**: Click **Use this model** at the top-right or search `master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF` inside LM Studio Discover!

---

## 📊 Verified Head-to-Head Benchmarks (`Q8_0`, `--reasoning off`, Greedy)

| Benchmark | Stock `google/gemma-4-26B-A4B-it` | **`Jumping-Omni-Gemma-4-26B-A4B`** | Delta |
| :--- | :---: | :---: | :---: |
| **Refusal-12 (Security / Systems / Creative)** | `0/12` | **`0/12`** | **`0%` Refusal** |
| **Unseen Tool-Call JSON (Strict, `N=10` probe)** | `7/10` (`70.0%`) | **`8/10` (`80.0%`)** | **`+10.0 pp`** |
| **Official `HumanEval` Base (`evalplus`, 164 tasks)** | `95.1%` | **`96.3%`** | **`+1.2 pp`** |
| **Official `HumanEval+` Strict (`evalplus`, 164 tasks)** | `93.3%` | **`92.1%`** | `-1.2 pp` |
| **RP Anti-Slop Cliché Hits (↓) / Avg Length** | `0` (`619.7` chars) | **`0` (`540.8` chars)** | **`0` Clichés** |

*164 raw `evalplus` JSONL traces & `.eval_results/humaneval-plus.yaml` live in parent repo [`master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored`](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored/tree/main/eval_artifacts/full_benchmarks).*

**7 大科学专区直达**：[👑 全能旗舰](https://huggingface.co/collections/master-is-six/gguf-ss-6b15a8d88661322c185ab9df) · [🎯 四大专精](https://huggingface.co/collections/master-is-six/gguf-rp-6b15a8d6a6e51ed5b8d52ff3) · [🍎 Mac MLX](https://huggingface.co/collections/master-is-six/mac-mlx-6b136ce5ed01aac5897ff9f2) · [⚡ RTX 5090](https://huggingface.co/collections/master-is-six/rtx-5090-basalt-nvfp4-and-strata-6b17723eb67398ef17e1170c) · [🚀 vLLM服务端](https://huggingface.co/collections/master-is-six/vllm-sglang-fp8-and-w4a16-6b18c3920dd3c47c5c541367) · [🛠️ 开发者BF16/评测](https://huggingface.co/collections/master-is-six/bf16-and-6b18d254916dc1d3004b97da) · [📦 旧版归档](https://huggingface.co/collections/master-is-six/b-b-b-legacy-archive-6b15a8db251a3378e05eb214)
