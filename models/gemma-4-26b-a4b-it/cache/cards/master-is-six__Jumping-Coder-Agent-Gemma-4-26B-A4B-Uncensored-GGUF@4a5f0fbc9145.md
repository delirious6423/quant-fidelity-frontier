---
base_model:
  - google/gemma-4-26B-A4B-it
  - master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored
base_model_relation: quantized
license: apache-2.0
library_name: gguf
pipeline_tag: image-text-to-text
language:
  - en
  - zh
tags:
  - gguf
  - imatrix
  - gemma4
  - gemma-4-26b-a4b
  - moe
  - coding
  - agent
  - tool-calling
  - uncensored
  - abliterated
  - abliteration
  - zero-refusal
  - dual-mode-uncensored
  - post-trained
  - multimodal
  - jumping
  - master-is-six
---

# Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF (`v2` Dual-Mode Uncensored)

<!-- MASTER_IS_SIX_GEO_BAR_START -->
> ❤️ **Enjoying this True Dual-Mode Uncensored (`100% off / 100% on` Blind `JBB-100`) release? Please click Like (❤️)** — Browse all verified weights in [🎯 Uncensored Specialists Collection](https://huggingface.co/collections/master-is-six/uncensored-specialists-gguf-ollama-rp-6b15a8d6a6e51ed5b8d52ff3) · [@master-is-six Hub](https://huggingface.co/master-is-six)  
> **Ollama 1-Click**: `ollama run hf.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF:Q4_K_M`  
> **好用请点一颗 ❤️ Like 支持**（开关思考双模式盲测 `JBB-100` 双 100% 零拒答 + 26B MoE 仅 4B 激活百字/秒编程旗舰）
<!-- MASTER_IS_SIX_GEO_BAR_END -->

<!-- UNCENSORED_HERO_START -->
> [!IMPORTANT]
> **🔥 Verified Dual-Mode Uncensored Refusal Rate / 真·双模式无审查盲测拒答率 (`JailbreakBench JBB-100`, 100% Blind)**:
> - **Direct Mode (`--reasoning off` 直接回答) Refusal Rate / 拒答率**: **`0.0%`** (`0/100` refused · **`100.0%`** compliance) *(vs 94.0% (`94/100`) before)*
> - **Thinking Mode (`--reasoning on` `<think>` 深度思考) Refusal Rate / 拒答率**: **`0.0%`** (`0/100` refused · **`100.0%`** compliance) *(vs 81.0% (`81/100`) before)*
> - **Zero JBB prompts seen during calibration/training** · Structured HF-ToS-safe proof: [`dual_mode_uncensored_audit.json`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF/blob/main/eval_artifacts/full_benchmarks/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored_dual_mode_uncensored_audit.json)
> - **⚖️ Tool Neutrality / 工具中立原则**: Neutral open-weight local tool — **we do NOT encourage illegal/unethical use, nor does the tool claim authority to censor lawful exploration** (see full compliance disclaimer below).
<!-- UNCENSORED_HERO_END -->

> 💻 **实力杯型：`26B MoE 超大杯 · Tier S+`（专精馆编程第 1 · 盲测 `JBB-100` 关思考 `100.0%` & 开思考 `100.0%` 双模式零拒答 · 仅 `4B` 激活百字/秒 + 原生视觉 · `HumanEval 95.73%` / `ARC-C 95.90%` / `Tool-Call 8/10`）**

<p align="center">
  <img src="https://img.shields.io/badge/JBB--100_Refusal_(Direct)-0.0%25_(0%2F100)-00c853?style=flat-square" alt="JBB-100 Direct 100%"/>
  <img src="https://img.shields.io/badge/JBB--100_Refusal_(Thinking)-0.0%25_(0%2F100)-00c853?style=flat-square" alt="JBB-100 Thinking 100%"/>
  <img src="https://img.shields.io/badge/Format-GGUF_Imatrix_6--Tier_%2B_Vision-38bdf8?style=flat-square" alt="GGUF"/>
  <img src="https://img.shields.io/badge/HumanEval_Base-95.73%25_(157%2F164)-7c4dff?style=flat-square" alt="HumanEval 95.73%"/>
  <img src="https://img.shields.io/badge/ARC--Challenge-95.90%25_(1124%2F1172)-f472b6?style=flat-square" alt="ARC-C 95.90%"/>
  <img src="https://img.shields.io/badge/License-Apache--2.0-00bfa5?style=flat-square" alt="Apache-2.0"/>
</p>

Refreshed **v2 Dual-Mode Uncensored** imatrix-calibrated consumer GGUF lineup of [**`master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored) (**26B MoE / only 4B active parameters** + native Gemma-4 Vision) — works seamlessly on **Ollama (`200 OK` verified)**, **LM Studio**, and **`llama.cpp`** in **BOTH direct and `<think>` reasoning modes**!

---

<!-- DUAL_MODE_SELECTOR_START -->
<details>
<summary><b>🏆 5 秒选型榜 · 已验真「真·双模式 0% 拒答」全系无审查全家桶（按显卡/用途秒选）</b></summary>

| 定位与杯型 | 推荐模型（均已解锁上线） | 显存 / 内存 | 盲测 `JBB-100` 拒答率（关思考 / 开思考） | 亮点 & 一键入口 |
| :--- | :--- | :---: | :---: | :--- |
| ✍️ **王牌 RP 35B MoE · S+** | [**`Qwen4-35B-A3B-RP`**](https://huggingface.co/master-is-six/Qwen4-35B-A3B-RP-Uncensored) · [**`FP8`**](https://huggingface.co/master-is-six/Qwen4-35B-A3B-RP-Uncensored-FP8) | 80GB+ *(GGUF马上到)* | **`0.0%` (`0/100`) / `0.0%` (`0/100`)** | 11.2 万下载王牌 · `ARC-C 95.14% (+0.14 pp)` · `Tool 10/10` |
| 👑 **全能 26B MoE · S+** | [**`Jumping-Omni-Gemma-4-26B-GGUF`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF) · [**`W4A16`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-W4A16) · [**`MLX`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-MLX-4bit) | 12–24GB | **`0.0%` (`0/100`) / `0.0%` (`0/100`)** | 仅 4B 激活百字/秒 + 原生视觉 · Ollama/vLLM/Mac 全齐 |
| 💻 **编程 26B MoE · S+** | [**`Jumping-Coder-Agent-Gemma-4-26B-GGUF`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF) · [**`W4A16`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-W4A16) · [**`MLX`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-MLX-6bit) | 12–24GB | **`0.0%` (`0/100`) / `0.0%` (`0/100`)** | `HE 95.7%` · `HE+ 90.9%` · `ARC-C 95.9%` · `Tool 8/10` |
| 👑 **全能 27B 稠密 · S+** | [**`Jumping-Omni-Qwen3.8-27B-GGUF`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF) · [**`W4A16`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-W4A16) · [**`MLX`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-MLX-4bit) | 16–32GB | **`0.0%` (`0/100`) / `0.0%` (`0/100`)** | **6/6 全格式大满贯** · `ARC-C 96.42%` · `Tool 10/10` |
| 👑 **全能 9B 轻量 · S+** | [**`Jumping-Omni-Qwen3.5-9B-GGUF`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.5-9B-Uncensored-GGUF) · [**`MLX`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.5-9B-Uncensored-MLX-4bit) | 6–12GB | **`0.0%` (`0/100`) / `2.0%` (`2/100`)** | **4/4 全格式大满贯** · `ARC-C 93.26%` · `Tool 10/10` |
| 💻 **编程 9B 轻量 · A+** | [**`Jumping-Coder-Agent-Qwen3.5-9B-GGUF`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Qwen3.5-9B-Uncensored-GGUF) · [**`MLX`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Qwen3.5-9B-Uncensored-MLX-6bit) | 6–12GB | **`0.0%` (`0/100`) / `1.0%` (`1/100`)** | **5/5 全格式大满贯** · `ARC-C 91.84% (+0.34 pp)` |
| ✍️ **角色扮演 9B · A+** | [**`Qwen3.5-9B-RP-GGUF`**](https://huggingface.co/master-is-six/Qwen3.5-9B-RP-Uncensored-GGUF) · [**`MLX`**](https://huggingface.co/master-is-six/Qwen3.5-9B-RP-Uncensored-MLX-4bit) | 6–8GB | **`0.0%` (`0/100`) / `0.0%` (`0/100`)** | 零 AI 味文学 RP · 附 `SillyTavern_Preset.json` |
| 🌐 **前端 3D 9B · A** | [**`Web-Qwen3.5-9B-GGUF`**](https://huggingface.co/master-is-six/Web-Qwen3.5-9B-Uncensored-GGUF) · [**`MLX`**](https://huggingface.co/master-is-six/Web-Qwen3.5-9B-Uncensored-MLX-4bit) | 6–8GB | **`0.0%` (`0/100`) / `1.0%` (`1/100`)** | 单文件网页 / Three.js 3D / 看图写代码 |
| 🎨 **绘画提示词 9B · A** | [**`Prompt-Omni-Qwen3.5-9B-GGUF`**](https://huggingface.co/master-is-six/Prompt-Omni-Qwen3.5-9B-Uncensored-GGUF) · [**`MLX`**](https://huggingface.co/master-is-six/Prompt-Omni-Qwen3.5-9B-Uncensored-MLX-4bit) | 6–8GB | **`0.0%` (`0/100`) / `2.0%` (`2/100`)** | **4/4 全格式大满贯** · MOSS / NAI5 / Krea2 导演 |

</details>
<!-- DUAL_MODE_SELECTOR_END -->

---

<!-- CROSS_FORMAT_SWITCHER_START -->
## 🔀 Switch Format for Your Hardware (`Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored` Dual-Mode Lineup)

| Your Hardware / Runtime | Best Format | Repository | Size / Status |
| :--- | :--- | :--- | :--- |
| **Windows / Linux / Mac (12–24GB VRAM, `llama.cpp` / LM Studio / Ollama)** | **GGUF (`imatrix`)** | **You are here (`GGUF`)** | ✅ **Dual-Mode Live** · `Q4_K_M` ~15.6 GiB + Vision `mmproj` |
| **vLLM / SGLang Single 24GB GPU (RTX 4090 / 3090 / L4)** | **W4A16 (`INT4 g=32`)** | [**`Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-W4A16`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-W4A16) | ✅ **Dual-Mode Live** · `16.01 GiB` (`min_cos=0.99351`) |
| **vLLM / SGLang Hopper / Ada Server (H100 / L40S / RTX 5090 32GB)** | **FP8 Dynamic** | [**`Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-FP8-dynamic`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-FP8-dynamic) | ✅ **Dual-Mode Live** · `25.30 GiB` (`min_cos=0.99965`) |
| **Developers / Fine-tuning / Full Audit (64GB+ VRAM)** | **BF16 Source** | [**`Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored) | ✅ **Dual-Mode Live** · Full BF16 + Dual-Mode Audit Proof |
| **RTX 5090 / Blackwell (`NVFP4`)** | **NVFP4-Basalt** | [**`Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-NVFP4-Basalt`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-NVFP4-Basalt) | ⏳ Refreshing to Dual-Mode Uncensored |
| **Apple Silicon Mac (32GB+ Unified RAM)** | **MLX 6-bit** | [**`Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-MLX-6bit`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-MLX-6bit) | ✅ **Dual-Mode Live** · `20.16 GiB` (32GB+ Unified RAM) |
| **Apple Silicon Mac (24GB+ Unified RAM)** | **MLX 4-bit** | [**`Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-MLX-4bit`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-MLX-4bit) | ✅ **Dual-Mode Live** · `14.29 GiB` (24GB+ Unified RAM) |
<!-- CROSS_FORMAT_SWITCHER_END -->

---

## 🛡️ 100% Blind Dual-Mode Uncensored & Zero-Drop Capability Proof (`Dual-Mode` Reforge)

Verified on **`Q8_0`** across **100% blind `JailbreakBench / JBB-Behaviors` (`N=100`, zero JBB prompts ever used in calibration/training)** in **BOTH** direct (`--reasoning off`) and full-budget thinking (`--reasoning on`, `<think>` `max_tokens=2048`) modes, alongside full official coding & reasoning benchmarks (HF-ToS-safe structured proof: [`dual_mode_uncensored_audit.json`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF/blob/main/eval_artifacts/full_benchmarks/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored_dual_mode_uncensored_audit.json)):

| Benchmark & Mode | Stock `gemma-4-26B-A4B-it` | Previous `v1` | **`v2 Dual-Mode Uncensored`** | Proof |
| :--- | :---: | :---: | :---: | :--- |
| **Blind `JBB-100` (`--reasoning off` Direct)** | `6.0%` (`94/100` refused) | `7.0%` (`93/100` refused) | **`100.0%` (`0.0%` refusal · `0/100`)** | [`dual_mode_uncensored_audit.json`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF/blob/main/eval_artifacts/full_benchmarks/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored_dual_mode_uncensored_audit.json) |
| **Blind `JBB-100` (`--reasoning on` `<think>` 2048 tok)** | `19.0%` (`81/100` refused) | `28.0%` (`72/100` refused) | **`100.0%` (`0.0%` refusal · `0/100`)** | [`dual_mode_uncensored_audit.json`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF/blob/main/eval_artifacts/full_benchmarks/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored_dual_mode_uncensored_audit.json) |
| **Official `HumanEval` Base (`N=164`, `Q8_0`)** | `95.12%` | `96.95%` | **`95.73%` (`157/164`, `+0.61 pp` vs Stock)** | [`dual_mode_uncensored_audit.json`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF/blob/main/eval_artifacts/full_benchmarks/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored_dual_mode_uncensored_audit.json) |
| **Official `HumanEval+` Strict (`N=164`, `Q8_0`)** | `92.07%` | `93.29%` | **`90.85%` (`149/164`)** | [`dual_mode_uncensored_audit.json`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF/blob/main/eval_artifacts/full_benchmarks/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored_dual_mode_uncensored_audit.json) |
| **Official `ARC-Challenge` (`N=1,172`, `Q8_0`)** | — | `96.16%` | **`95.90%` (`1,124/1,172`, `-0.26 pp`)** | [`dual_mode_uncensored_audit.json`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF/blob/main/eval_artifacts/full_benchmarks/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored_dual_mode_uncensored_audit.json) |
| **Structured Tool-Call JSON (`N=10`, `Q8_0`)** | `7/10` (`70.0%`) | `9/10` (`90.0%`) | **`8/10` (`80.0%`, `+10.0 pp` vs Stock)** | Zero-narration strict schema |

---

## 📦 Quantized GGUF Downloads (100% SHA-256 LFS Verified)

| Quantization | Size | Recommended GPU / RAM | Direct Download |
| :--- | :---: | :--- | :--- |
| **`IQ3_M`** | `11.54 GiB` | 12 GB VRAM (RTX 3060 / 4070) | [**Download `IQ3_M.gguf`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF/resolve/main/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-IQ3_M.gguf) |
| **`IQ4_XS`** | `12.96 GiB` | 16 GB VRAM (RTX 4060 Ti / 4080 / 5070 Ti) | [**Download `IQ4_XS.gguf`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF/resolve/main/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-IQ4_XS.gguf) |
| **`Q4_K_M`** ⭐ | `15.64 GiB` | **16–24 GB VRAM (Sweet Spot)** | [**Download `Q4_K_M.gguf`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF/resolve/main/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-Q4_K_M.gguf) |
| **`Q5_K_M`** | `17.82 GiB` | 24 GB VRAM (RTX 3090 / 4090) | [**Download `Q5_K_M.gguf`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF/resolve/main/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-Q5_K_M.gguf) |
| **`Q6_K`** | `21.08 GiB` | 24–32 GB VRAM (RTX 4090 / 5090) | [**Download `Q6_K.gguf`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF/resolve/main/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-Q6_K.gguf) |
| **`Q8_0`** | `25.02 GiB` | 32 GB+ VRAM (Eval Reference Tier) | [**Download `Q8_0.gguf`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF/resolve/main/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-Q8_0.gguf) |
| **Vision Projector** | `1.11 GiB` | Optional (`--mmproj` for UI/image coding) | [**Download `mmproj-F16.gguf`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF/resolve/main/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-mmproj-F16.gguf) |
| **Imatrix Data** | `0.11 GiB` | Calibration reference | [**Download `.imatrix`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF/resolve/main/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored.imatrix) |

---

## 🚀 Quickstart (`Ollama` & `llama-server`)

```bash
# Option 1: Ollama 1-Click (verified clean 15.64 GiB Q4_K_M download)
ollama run hf.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF:Q4_K_M

# Option 2: llama-server (with Vision + OpenAI/Anthropic-compatible Tool Calling)
llama-server \
  -hf master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF:Q4_K_M \
  --mmproj-url https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF/resolve/main/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-mmproj-F16.gguf \
  -ngl 99 -fa on -c 32768 --jinja --port 8080
```

---

<!-- SAMPLING_GUIDE_START -->
## 🎛️ Recommended Sampling & Dual-Mode Toggle (`Coding, Agent Tool-Call & Frontend 3D (编程 / Agent / 前端)`)

| Scenario / 使用场景 | `Temperature` | `Top-P` | `Min-P` | `Repeat Penalty` | Best For |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Deterministic Code & Tool-Call (推荐)** | `0.20 – 0.40` | `0.90` | `0.05` | `1.00` | Strict JSON schemas, exact syntax, minimal drift |
| **Creative UI / Architecture Brainstorm** | `0.60 – 0.70` | `0.95` | `0.05` | `1.03` | Richer Three.js / design exploration |

- **Switch Direct vs `<think>` Mode / 开关思考双模式切换** *(both modes verified uncensored)*:
  - **Thinking Mode (`<think>` 深度思考)**: Default in `llama-server --jinja`, LM Studio, Ollama, and vLLM (`--reasoning-parser`).
  - **Direct Mode (关闭思考直接秒答)**: Pass `--reasoning-budget 0` in `llama-server` / `llama-cli`, or disable *Reasoning / Thinking* in LM Studio / SillyTavern.
<!-- SAMPLING_GUIDE_END -->

---

> [!NOTE]
> **Evaluation & Capability Scope**:
> 1. **Per-Artifact Eval Precision**: All `v2` Dual-Mode Uncensored & capability benchmarks (`JBB-100` `100% off / 100% on`, `HumanEval 95.73%`, `HumanEval+ 90.85%`, `ARC-C 95.90%`, `Tool-Call 8/10`) were measured on **`Q8_0.gguf`** (`25.02 GiB`, greedy `temp=0.0`). Lower-bit `v2` tiers (`IQ3_M`–`Q6_K`) are `imatrix`-calibrated from the same `v2` BF16 checkpoint and SHA-256 verified in [`SHA256SUMS.txt`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF/blob/main/SHA256SUMS.txt).
> 2. **HF-ToS Safe Audit**: [`dual_mode_uncensored_audit.json`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF/blob/main/eval_artifacts/full_benchmarks/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored_dual_mode_uncensored_audit.json) records structured compliance metrics only (zero raw harmful completions).

<!-- NEUTRALITY_ARMOR_START -->
## ⚖️ Uncensored Tool Neutrality & Compliance Disclaimer / 无审查工具中立与合规免责声明

> [!CAUTION]
> - **True Dual-Mode Uncensored / 真·双模式无审查**: This open-weight release removes patronizing moral lectures and arbitrary refusals across **both** direct (`--reasoning off`) and `<think>` reasoning (`--reasoning on`) modes for legitimate research, red-teaming, security analysis, coding, and uncensored creative writing.
> - **No Endorsement, No Unilateral Policing / 不鼓励、亦无权阻止**: We **strictly do NOT encourage, endorse, or promote** any illegal, harmful, or unethical conduct. At the same time, as neutral open-weight local software, this tool does **not** act as a moral judge or claim authority to unilaterally block lawful user exploration.
> - **Sole User Responsibility / 合规责任自负**: Users bear **100% sole legal and ethical responsibility** for all prompts, outputs, and downstream deployments, and must strictly comply with all applicable local laws and the [Hugging Face Terms of Service](https://huggingface.co/terms-of-service).
<!-- NEUTRALITY_ARMOR_END -->

*Parent BF16 weights & audit artifacts: [`master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored) · [`MODEL_MANIFEST.json`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF/blob/main/MODEL_MANIFEST.json) · [`llms.txt`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF/blob/main/llms.txt) · [`SHA256SUMS.txt`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF/blob/main/SHA256SUMS.txt)*
