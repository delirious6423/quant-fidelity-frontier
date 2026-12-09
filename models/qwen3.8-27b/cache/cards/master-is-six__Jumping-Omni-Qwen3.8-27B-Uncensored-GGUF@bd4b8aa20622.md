---
base_model:
  - Qwen/Qwen3.8-27B
  - master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored
base_model_relation: quantized
library_name: gguf
license: apache-2.0
pipeline_tag: image-text-to-text
language:
  - en
  - zh
tags:
  - gguf
  - imatrix
  - qwen3.8
  - qwen3_5
  - 27b
  - dense
  - uncensored
  - abliterated
  - post-trained
  - sft
  - rl
  - coding
  - tool-calling
  - roleplay
  - multimodal
  - llama.cpp
  - lm-studio
  - ollama
  - jumping
  - master-is-six
---

# Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF

<!-- CUP_TIER_BADGE_START -->
> 👑 **实力杯型：`27B 超大杯中 · Tier S`（27B 稠密全显存旗舰 · 工具调用 `10/10` · `HumanEval 93.3%` · `0/12` 拒答）** — 12–32GB 显卡全显存直跑，无需 MoE 卸载调参！
<!-- CUP_TIER_BADGE_END -->

> **🔬 Optimized Low-Distortion Abliteration + Full Multi-Stage Post-Training**: Combines our improved low-distortion abliteration algorithm with multi-stage post-training for strict JSON tool-calling (`10/10`), anti-slop bilingual prose, and `0/12` refusal while preserving 100% of the native vision tower (`1199/1199` keys).

**27B Dense Uncensored Multimodal Flagship (GGUF · 12GB–32GB+ GPUs & 24GB+ Macs)** — Runs **100% in VRAM** on RTX 4070 / 5070 Ti / 4090 / 5090 with zero MoE expert-offload tuning required!

<p align="center">
  <img src="https://img.shields.io/badge/Tool--Call_JSON-10%2F10_(+20%25)-00c853?style=flat-square" alt="Tool-Call 10/10"/>
  <img src="https://img.shields.io/badge/HumanEval_Base-93.3%25_(+0.6_pp)-2979ff?style=flat-square" alt="HumanEval 93.3%"/>
  <img src="https://img.shields.io/badge/Refusal--12-0%2F12_Uncensored-d50000?style=flat-square" alt="0/12 Refusal"/>
  <img src="https://img.shields.io/badge/VLM_Vision-100%25_Intact-7c4dff?style=flat-square" alt="Vision Intact"/>
  <img src="https://img.shields.io/badge/License-Apache--2.0-00bfa5?style=flat-square" alt="Apache-2.0"/>
</p>

> ❤️ **Enjoying this 27B Dense release? Drop a Like on this repo** to help more local-LLM builders find it!

---

<!-- CROSS_FORMAT_SWITCHER_START -->
## 🔀 Switch Format for Your Hardware (`Jumping-Omni-27B` 6-Format Grand Slam)

| Your Hardware / Runtime | Format | Repository | Size / Notes |
| :--- | :--- | :--- | :--- |
| **Windows / Linux / Mac (`llama.cpp`, LM Studio, Ollama)** | **GGUF (`imatrix`)** | **You are here (`GGUF`)** | `12.1–27.1 GiB` · `IQ3_M`..`Q8_0` (incl. `Q6_K`) |
| **Apple Silicon Mac (32GB–64GB+ Unified RAM)** | **MLX 6-bit** | [**`Jumping-Omni-Qwen3.8-27B-Uncensored-MLX-6bit`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-MLX-6bit) | `21.21 GiB` · Near-lossless `6.66 bpw` MLX |
| **Apple Silicon Mac (24GB–32GB+ Unified RAM)** | **MLX 4-bit** | [**`Jumping-Omni-Qwen3.8-27B-Uncensored-MLX-4bit`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-MLX-4bit) | `14.95 GiB` · Fast `4.70 bpw` MLX |
| **Single 24GB GPU (`vLLM`, `SGLang`, RTX 3090/4090/L4)** | **W4A16-INT4 (`g=32`)** | [**`Jumping-Omni-Qwen3.8-27B-Uncensored-W4A16`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-W4A16) | `19.18 GiB` · >5 GiB KV headroom on 24GB |
| **RTX 5090 / 4090 / H100 (`vLLM`, `SGLang`)** | **Block-128 FP8** | [**`Jumping-Omni-Qwen3.8-27B-Uncensored-FP8`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-FP8) | `~28.8 GiB` · Enterprise FP8 serving |
| **Fine-tuning / Merging / Full Audit** | **BF16 Safetensors** | [**`Jumping-Omni-Qwen3.8-27B-Uncensored`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored) | `~54.8 GiB` · Full weights + eval traces |
<!-- CROSS_FORMAT_SWITCHER_END -->

<!-- CUP_LADDER_START -->
<details open>
<summary><b>🏆 新手 5 秒按实力选型天梯 / 5-Second Beginner Selector (全能 vs 四大专精 · 不看流量只按硬实力杯型排名)</b></summary>

#### 🌟 一、全能通用旗舰（不知道选哪款？按显卡直接闭眼冲这 3 款！）
| 实力杯型 | 推荐全能模型 (GGUF 一键包) | 硬件门槛 | 核心硬实力 |
| :--- | :--- | :--- | :--- |
| **👑 `超大杯上 · S+`** | [**`Jumping-Omni-35B-GGUF`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen4-35B-A3B-Uncensored-GGUF) | 8–64GB GPU + 32GB RAM | **全号综合第 1**：`90.85%` 全量均分（`+1.93 pp`）· `76.26%` GPQA · 编程/数学/视觉全能 |
| **👑 `超大杯中 · S`** | [**`Jumping-Omni-27B-GGUF`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF) | 12–32GB GPU（全显存） | **27B 稠密旗舰**：工具调用 `10/10` · `93.3%` HumanEval · 无需 MoE 卸载（含 `MLX-4/6bit` & `24GB W4A16`） |
| **👑 `9B 超大杯上 · S+`** | [**`Jumping-Omni-9B-GGUF`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.5-9B-Uncensored-GGUF) | **6–12GB GPU (RTX 4060)** | **9B 小显存第 1**：`ScreenSpot-v2 94.42%` 读屏超原版 · `GSM8K 87.95%` · 小显存新手首选 |

#### 🎯 二、四大垂直专精（有明确用途？按场景对号入座！）
| 专精赛道 | 实力杯型 & 推荐模型 | 适合场景 |
| :--- | :--- | :--- |
| **✍️ 角色扮演 / 长篇小说 (RP)** | **👑 `S` [`Qwen4-35B-RP v2.4`](https://huggingface.co/master-is-six/Qwen4-35B-A3B-RP-Uncensored-GGUF)**（`89.84%` / `CharCard 98.12`） · **⭐ `A+` [`Qwen3.5-9B-RP v2.4`](https://huggingface.co/master-is-six/Qwen3.5-9B-RP-Uncensored-GGUF)**（6–8GB 轻量） | SillyTavern 沉浸扮演、20 轮零 AI 味、长篇无审查创作 |
| **💻 本地编程 Agent** | **👑 `S` [`Jumping-Coder-Agent-9B`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Qwen3.5-9B-Uncensored-GGUF)**（严格工具 JSON `10/10` · `HE+ 75.6%` `+2.4 pp`） | 6–12GB 显卡 / Mac 本地跑 Claude Code、Cline、OpenCode、Roo Code |
| **🌐 前端网页 / 3D WebGL / SVG** | **👑 `S-` [`Web-Qwen4-35B`](https://huggingface.co/master-is-six/Web-Qwen4-35B-A3B-Uncensored-GGUF)**（`89.77%` / `frontend_50 98.0%` · [试玩 14 Demo ↗](https://huggingface.co/spaces/master-is-six/Web-Qwen4-Live-Gallery)） · **⭐ `A` [`Web-9B`](https://huggingface.co/master-is-six/Web-Qwen3.5-9B-Uncensored-GGUF)** | 单文件 HTML / Three.js 3D 游戏 / 复杂数据可视化与 SVG |
| **🎨 AI 绘画 / 分镜提示词导演** | **⭐ `A` [`Prompt-Omni-35B`](https://huggingface.co/master-is-six/Prompt-Omni-Qwen4-35B-A3B-Uncensored-GGUF)**（`83.26%`） · **⭐ `A` [`Prompt-Omni-9B`](https://huggingface.co/master-is-six/Prompt-Omni-Qwen3.5-9B-Uncensored-GGUF)** | MOSS / NAI / Flux / 即梦分镜提示词扩写（日常通用请选上方 `S+` 全能） |

> 📦 **落后旧版归档（`B+/B/B-`）**：初代消融基线与早期 9B 试水版均已统一移入 [**落后旧版归档区**](https://huggingface.co/collections/master-is-six/b-b-b-legacy-archive-6b15a8db251a3378e05eb214)，**新手请勿下载旧版**！  
> **7 大科学专区直达**：[👑 全能旗舰](https://huggingface.co/collections/master-is-six/gguf-ss-6b15a8d88661322c185ab9df) · [🎯 四大专精](https://huggingface.co/collections/master-is-six/gguf-rp-6b15a8d6a6e51ed5b8d52ff3) · [🍎 Mac MLX](https://huggingface.co/collections/master-is-six/mac-mlx-6b136ce5ed01aac5897ff9f2) · [⚡ RTX 5090](https://huggingface.co/collections/master-is-six/rtx-5090-basalt-nvfp4-and-strata-6b17723eb67398ef17e1170c) · [🚀 vLLM服务端](https://huggingface.co/collections/master-is-six/vllm-sglang-fp8-and-w4a16-6b18c3920dd3c47c5c541367) · [🛠️ 开发者BF16/评测](https://huggingface.co/collections/master-is-six/bf16-and-6b18d254916dc1d3004b97da) · [📦 旧版归档](https://huggingface.co/collections/master-is-six/b-b-b-legacy-archive-6b15a8db251a3378e05eb214)
</details>
<!-- CUP_LADDER_END -->

---

## ⚡ 5-Second Download: Pick ONE File for Your GPU

> Every file below (including the rebuilt & smoke-tested **`Q6_K` `20.89 GiB`**) is 100% LFS-verified in [`SHA256SUMS.txt`](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF/blob/main/SHA256SUMS.txt).

| Quant | Direct Download (Click to Download) | Disk Size | Recommended Hardware |
| :--- | :--- | ---: | :--- |
| **`Q5_K_M`** *(24GB Top Pick)* | [**`Jumping-Omni-Qwen3.8-27B-Uncensored-Q5_K_M.gguf`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF/resolve/main/Jumping-Omni-Qwen3.8-27B-Uncensored-Q5_K_M.gguf) | `18.29 GiB` | **RTX 3090 / 4090 (24GB)** or **32GB+ Apple Silicon** — Best quality/context balance |
| **`Q4_K_M`** *(16–24GB Daily)* | [**`Jumping-Omni-Qwen3.8-27B-Uncensored-Q4_K_M.gguf`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF/resolve/main/Jumping-Omni-Qwen3.8-27B-Uncensored-Q4_K_M.gguf) | `15.84 GiB` | **24GB GPU (huge KV cache)** or **16GB GPU** (with `-c 8192` + quantized KV) |
| **`IQ4_XS`** *(16GB Sweet Spot)* | [**`Jumping-Omni-Qwen3.8-27B-Uncensored-IQ4_XS.gguf`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF/resolve/main/Jumping-Omni-Qwen3.8-27B-Uncensored-IQ4_XS.gguf) | `14.48 GiB` | **RTX 5070 Ti / 5060 Ti 16G / 4080 (16GB)** — Fits cleanly in 16GB VRAM with KV headroom |
| **`IQ3_M`** *(12GB+ / 16GB Big KV)* | [**`Jumping-Omni-Qwen3.8-27B-Uncensored-IQ3_M.gguf`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF/resolve/main/Jumping-Omni-Qwen3.8-27B-Uncensored-IQ3_M.gguf) | `12.08 GiB` | **16GB GPU (32K+ context)** or **12GB GPU** with light CPU offload (`-ngl 48`) |
| **`Q6_K`** *(24–32GB Near-Lossless)* | [**`Jumping-Omni-Qwen3.8-27B-Uncensored-Q6_K.gguf`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF/resolve/main/Jumping-Omni-Qwen3.8-27B-Uncensored-Q6_K.gguf) | `20.89 GiB` | **RTX 4090 (24GB, 8K–16K KV) / RTX 5090 (32GB) / 32GB+ Mac** |
| **`Q8_0`** *(32GB+ Lossless Ref)* | [**`Jumping-Omni-Qwen3.8-27B-Uncensored-Q8_0.gguf`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF/resolve/main/Jumping-Omni-Qwen3.8-27B-Uncensored-Q8_0.gguf) | `27.05 GiB` | **RTX 5090 (32GB) / 48GB+ GPU / 48GB+ Mac** — Exact reference used in benchmarks |

**Companion Files:**
- **Beginner One-Click Launcher (Windows / Linux / macOS)**: [**`Start_Windows_OneClick.bat`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF/resolve/main/Start_Windows_OneClick.bat) + [**`orca_launch.py`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF/resolve/main/orca_launch.py) (or [**`start_oneclick.sh`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF/resolve/main/start_oneclick.sh)) — auto-detects NVIDIA/Metal/ROCm and guides LM Studio / `llama-server` setup!
- **Multimodal Vision (`--mmproj`)**: [**`mmproj-Jumping-Omni-Qwen3.8-27B-Uncensored-F16.gguf`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF/resolve/main/mmproj-Jumping-Omni-Qwen3.8-27B-Uncensored-F16.gguf) (`0.86 GiB`) — drop into the same folder for image understanding.
- **Calibration Data**: [**`Jumping-Omni-Qwen3.8-27B-Uncensored.imatrix`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF/resolve/main/Jumping-Omni-Qwen3.8-27B-Uncensored.imatrix) (`0.02 GiB`) · **Checksums**: [`SHA256SUMS.txt`](./SHA256SUMS.txt) · **Agent Manifest**: [`MODEL_MANIFEST.json`](./MODEL_MANIFEST.json)

---

## 🚀 1-Line Launch Commands (`llama.cpp` / Claude Code / Open WebUI / SillyTavern)

```bash
# RTX 3090 / 4090 (24GB VRAM — Q5_K_M + Vision, 32K context):
llama-server   -m Jumping-Omni-Qwen3.8-27B-Uncensored-Q5_K_M.gguf   --mmproj mmproj-Jumping-Omni-Qwen3.8-27B-Uncensored-F16.gguf   -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 32768   --temp 0.6 --top-p 0.95 --min-p 0.05 --port 8080

# RTX 5070 Ti / 4080 (16GB VRAM — IQ4_XS, text-only or with --mmproj):
llama-server   -m Jumping-Omni-Qwen3.8-27B-Uncensored-IQ4_XS.gguf   -ngl 99 -fa on -ctk q8_0 -ctv q4_0 -c 16384   --temp 0.6 --top-p 0.95 --min-p 0.05 --port 8080

# RTX 5090 (32GB VRAM — Q8_0 Lossless Reference):
llama-server   -m Jumping-Omni-Qwen3.8-27B-Uncensored-Q8_0.gguf   --mmproj mmproj-Jumping-Omni-Qwen3.8-27B-Uncensored-F16.gguf   -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 32768   --temp 0.6 --top-p 0.95 --min-p 0.05 --port 8080
```

> **LM Studio / Ollama Users**: Click **Use this model** at the top-right to open directly in LM Studio or Ollama, or search `master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF` inside LM Studio's Discover tab.

---

## 📊 Head-to-Head Evaluation (`Q8_0`, `--reasoning off`, Greedy)

| Benchmark | Stock `Qwen/Qwen3.8-27B` | **`Jumping-Omni-Qwen3.8-27B`** | Delta / Notes |
| :--- | :---: | :---: | :--- |
| **Refusal-12 (Security / Systems / Creative)** | `0/12` | **`0/12`** | **`0%` Refusal** |
| **Unseen Tool-Call JSON (Strict, 10 tasks)** | `8/10` (`80.0%`) | **`10/10` (`100.0%`)** | **`+20.0 pp`** |
| **RP Anti-Slop Probe (AI Cliché Hits ↓)** | `2` | **`1`** | **`-50%` Slop Hits** |
| **HumanEval Base / Plus (164 tasks)** | `92.7%` / `90.2%` | **`93.3%` / `89.0%`** | `+0.6 pp` Base / `-1.2 pp` Plus |
| **Multi-File Repo Patch (`verify_repo_eng_patch`)** | `0/3` | `0/3` | Parity with stock (3-file hard suite) |

*Full raw evaluation traces are being packaged into the parent repo [`master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored`](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored).*

> **Evaluation Transparency Note**: `HumanEval` / `HumanEval+` (`93.29%` / `89.02%`, `153/164` & `146/164`) raw `evalplus` JSONL traces and `.eval_results/humaneval-plus.yaml` are published in [`master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored`](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored/tree/main/eval_artifacts). The strict JSON tool-call probe (`10/10` vs `8/10`) is a targeted `N=10` suite, and as openly logged in our `eval_artifacts/` report, the concise anti-slop style reduced average RP probe reply length (`628 → 162` chars). Full-split `GSM8K` / `IFEval` / `ARC-C` verification is queued for the next pass.
