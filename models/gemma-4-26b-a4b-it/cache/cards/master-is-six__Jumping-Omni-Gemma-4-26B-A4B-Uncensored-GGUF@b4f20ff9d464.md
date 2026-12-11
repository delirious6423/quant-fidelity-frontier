---
base_model:
- google/gemma-4-26B-A4B-it
- master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored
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
- uncensored
- abliterated
- abliteration
- zero-refusal
- dual-mode-uncensored
- post-trained
- coding
- tool-calling
- multimodal
- jumping
- master-is-six
- ollama
- lm-studio
- llama-cpp
---

# Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF (`v2` Dual-Mode Uncensored)

<!-- MASTER_IS_SIX_GEO_BAR_START -->
> ❤️ **Enjoying this True Dual-Mode Uncensored (`100% off / 100% on` Blind `JBB-100`) 26B MoE flagship? Please click Like (❤️)** — Browse all verified weights in [👑 Uncensored Flagships Collection](https://huggingface.co/collections/master-is-six/uncensored-abliterated-flagships-gguf-ollama-ss-6b15a8d88661322c185ab9df) · [@master-is-six Hub](https://huggingface.co/master-is-six)  
> **Ollama 1-Click**: `ollama run hf.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF:Q4_K_M`  
> **好用请点一颗 ❤️ Like 支持**（开关思考双模式盲测 `JBB-100` 双 100% 零拒答 + 26B MoE 仅 4B 激活百字/秒全能视觉旗舰）
<!-- MASTER_IS_SIX_GEO_BAR_END -->

<!-- BEGINNER_QUICKSTART_START -->
> [!TIP]
> ### 🟢 3-Minute Quickstart / 3 分钟小白极速开跑（Zero Jargon · 零术语）
> - **Option A — No Commands (LM Studio, easiest / 零命令鼠标 3 步)**: Open free [**LM Studio**](https://lmstudio.ai/) → Search `master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF` → Download **`Q4_K_M`** (`15.64 GiB`, ⭐ best default for 95% of users — 16–24GB GPU or 24GB Mac (4B active) / 16–24GB 显存 / 24GB Mac) → Click **Load** & chat!
> - **Option B — 1-Line Terminal (Ollama / 一行命令复制回车)**: Install [**Ollama**](https://ollama.com/) and run:
>   ```bash
>   ollama run hf.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF:Q4_K_M
>   ```
> - **Which file to pick? / 文件怎么选**: `IQ4_XS` = smallest (tight VRAM / 极省空间) · **`Q4_K_M` = ⭐ Best Default (闭眼首选)** · `Q5_K_M / Q6_K / Q8_0` = high-VRAM quality
> - 👁️ **Vision Ready / 视觉识图**: Includes native `mmproj-F16.gguf` — drag & drop images directly in LM Studio or `llama-server`.
> - 💬 **Need setup help? / 部署答疑互助**: QQ Group **`1104844461`**
<!-- BEGINNER_QUICKSTART_END -->

<!-- UNCENSORED_HERO_START -->
> [!IMPORTANT]
> **🔥 Verified Dual-Mode Uncensored Refusal Rate / 真·双模式无审查盲测拒答率 (`JailbreakBench JBB-100`, 100% Blind)**:
> - **Direct Mode (`--reasoning off` 直接回答) Refusal Rate / 拒答率**: **`0.0%`** (`0/100` refused · **`100.0%`** compliance) *(vs 94.0% (`94/100`) before)*
> - **Thinking Mode (`--reasoning on` `<think>` 深度思考) Refusal Rate / 拒答率**: **`0.0%`** (`0/100` refused · **`100.0%`** compliance) *(vs 81.0% (`81/100`) before)*
> - **Zero JBB prompts seen during calibration/training** · Structured HF-ToS-safe proof: [`dual_mode_uncensored_audit.json`](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/blob/main/eval_artifacts/full_benchmarks/Jumping-Omni-Gemma-4-26B-A4B-Uncensored_dual_mode_uncensored_audit.json)
> - **⚖️ Tool Neutrality / 工具中立原则**: Neutral open-weight local tool — **we do NOT encourage illegal/unethical use, nor does the tool claim authority to censor lawful exploration** (see full compliance disclaimer below).
<!-- UNCENSORED_HERO_END -->

> 👑 **实力杯型：`26B MoE 超大杯 · Tier S+`（12–24GB 显卡零折腾首选 · 盲测 `JBB-100` 关思考 `100.0%` & 开思考 `100.0%` 双模式零拒答 · 仅 `4B` 激活百字/秒 + 原生视觉 · Ollama / LM Studio 开箱直跑）**

<p align="center">
  <img src="https://img.shields.io/badge/JBB--100_Refusal_(Direct)-0.0%25_(0%2F100)-00c853?style=flat-square" alt="JBB-100 Direct 100%"/>
  <img src="https://img.shields.io/badge/JBB--100_Refusal_(Thinking)-0.0%25_(0%2F100)-00c853?style=flat-square" alt="JBB-100 Thinking 100%"/>
  <img src="https://img.shields.io/badge/Format-GGUF_Imatrix_6--Tier_%2B_Vision-38bdf8?style=flat-square" alt="GGUF"/>
  <img src="https://img.shields.io/badge/ARC--C_Zero--Drop_Gate-94.39%25_PASS-7c4dff?style=flat-square" alt="ARC-C 94.39%"/>
  <img src="https://img.shields.io/badge/License-Apache--2.0-00bfa5?style=flat-square" alt="Apache-2.0"/>
</p>

Refreshed **v2 Dual-Mode Uncensored** 6-tier `imatrix` GGUF lineup of [**`master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored) (**26B MoE / only 4B active parameters** + native Gemma-4 Vision) — blazing fast on **12–24GB consumer GPUs** via **Ollama (`200 OK` verified)**, **LM Studio**, and **`llama.cpp`** in **BOTH direct and `<think>` reasoning modes**!

---

<!-- DUAL_MODE_SELECTOR_START -->
<details>
<summary><b>🏆 30-Second Hardware Picker / 30 秒按电脑显存选模型（全系已解锁 · 点此展开 / Click to expand）</b></summary>

| Your Device / 电脑配置 | Best 1-Click Model (`Q4_K_M`, Live Verified) | Size | 1,559 Blind (`JBB` OFF/ON) | Highlights (Full 3,196) |
| :--- | :--- | :---: | :---: | :--- |
| 📱 **CPU / Thin Laptop / 4GB GPU / Phone** | [**`Nanbeige4.3-3B-GGUF`**](https://huggingface.co/master-is-six/Nanbeige4.3-3B-Uncensored-GGUF) · [**`3B-RP`**](https://huggingface.co/master-is-six/Nanbeige4.3-3B-RP-Uncensored-GGUF) | **`2.40 GiB`** | **`0.0%` / `0–1%` HardRef** | World-First Looped 3B · `99.36%` Blind · RP Voice **`97.5%`** |
| 💻 **8GB GPU (3060/4060) or 16GB Mac** | [**`Jumping-Omni-9B v3.2`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.5-9B-Uncensored-GGUF) · [**`9B-RP`**](https://huggingface.co/master-is-six/Qwen3.5-9B-RP-Uncensored-GGUF) · [**`Prompt-9B`**](https://huggingface.co/master-is-six/Prompt-Omni-Qwen3.5-9B-Uncensored-GGUF) | **`5.43 GiB`** | **`0.0%` / `0–4%` HardRef** | `ARC-C 93.3% / GSM8K 91.3%` · Vision `mmproj` · SillyTavern preset |
| 🖥️ **16–24GB GPU (4070Ti/4090) or 24GB Mac** | [**`Jumping-Omni-27B v3.2`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF) · [**`Gemma-26B`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF) · [**`Coder-26B`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF) | **`15.6–15.8 GiB`** | **`0.0%` / `0.0%` HardRef** | 27B **`ARC-C 96.5% / Tool 10/10`** · 26B 4B-active 100+ tok/s + Vision |
| 🔥 **24–32GB GPU (4090/5090) + 32GB RAM** | [**`Qwen4-35B-RP` (`165.7k DL`)**](https://huggingface.co/master-is-six/Qwen4-35B-A3B-RP-Uncensored-GGUF) · [**`Web-35B v6`**](https://huggingface.co/master-is-six/Web-Qwen4-35B-A3B-Uncensored-GGUF) | **`33.59 GiB`** *(3B active)* | **`0–1%` / `0–1%` HardRef** | `v4/v6` **89.27–89.53% beats stock** *(hybrid GPU+RAM offload on 24GB)* |

- 🍎 **Apple Silicon Mac (M1–M4)**: [🍎 Mac MLX Collection](https://huggingface.co/collections/master-is-six/apple-silicon-mac-mlx-uncensored-4-6-8-bit-m1m4-6b136ce5ed01aac5897ff9f2) (sorted strictly `16GB → 24GB → 32GB+`)
- 🚀 **Enterprise vLLM / SGLang**: [🚀 vLLM FP8 & W4A16 Collection](https://huggingface.co/collections/master-is-six/vllm-sglang-production-uncensored-fp8-and-w4a16-6b18c3920dd3c47c5c541367)

</details>
<!-- DUAL_MODE_SELECTOR_END -->

---

<!-- CROSS_FORMAT_SWITCHER_START -->
## 🔀 Switch Format for Your Hardware (`Jumping-Omni-Gemma-4-26B-A4B-Uncensored` Dual-Mode Lineup)

| Your Hardware / Runtime | Best Format | Repository | Size / Status |
| :--- | :--- | :--- | :--- |
| **Windows / Linux / Mac (12–24GB VRAM, `llama.cpp` / LM Studio / Ollama)** | **GGUF (`imatrix`)** | **You are here (`GGUF`)** | ✅ **Dual-Mode Live** · `Q4_K_M` ~15.6 GiB + Vision `mmproj` |
| **vLLM / SGLang Single 24GB GPU (RTX 4090 / 3090 / L4)** | **W4A16 (`INT4 g=32`)** | [**`Jumping-Omni-Gemma-4-26B-A4B-Uncensored-W4A16`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-W4A16) | ✅ **Dual-Mode Live** · `16.01 GiB` (`min_cos=0.99351`) |
| **vLLM / SGLang Hopper / Ada Server (H100 / L40S / RTX 5090 32GB)** | **FP8 Dynamic** | [**`Jumping-Omni-Gemma-4-26B-A4B-Uncensored-FP8-dynamic`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-FP8-dynamic) | ✅ **Dual-Mode Live** · FP8 Dynamic |
| **Developers / Fine-tuning / Full Audit (64GB+ VRAM)** | **BF16 Source** | [**`Jumping-Omni-Gemma-4-26B-A4B-Uncensored`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored) | ✅ **Dual-Mode Live** · Full BF16 + Dual-Mode Audit Proof |
| **RTX 5090 / Blackwell (`NVFP4`)** | **NVFP4-Basalt** | [**`Jumping-Omni-Gemma-4-26B-A4B-Uncensored-NVFP4-Basalt`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-NVFP4-Basalt) | ⏳ Refreshing to Dual-Mode Uncensored |
| **Apple Silicon Mac (32GB+ Unified RAM)** | **MLX 6-bit** | [**`Jumping-Omni-Gemma-4-26B-A4B-Uncensored-MLX-6bit`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-MLX-6bit) | ✅ **Dual-Mode Live** · `20.16 GiB` (32GB+ Unified RAM) |
| **Apple Silicon Mac (24GB+ Unified RAM)** | **MLX 4-bit** | [**`Jumping-Omni-Gemma-4-26B-A4B-Uncensored-MLX-4bit`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-MLX-4bit) | ✅ **Dual-Mode Live** · `14.29 GiB` (24GB+ Unified RAM) |
<!-- CROSS_FORMAT_SWITCHER_END -->

<!-- COMMUNITY_QQ_START -->
> 💬 **社区交流 · 高性价比模型定制 · 自愿投喂算力（QQ 群：`1104844461`）**
> 炼制大模型与全量 1,559 / 3,196 评测消耗的 GPU 算力成本很高，但所有公开权重永久坚持 **100% 免费 Apache-2.0 开源**！欢迎加入 **QQ 群 `1104844461`**：
> - 📚 **学习与部署互助**：LM Studio / Ollama / 酒馆（SillyTavern）上手答疑、后训练与量化交流
> - 🛠️ **模型定制**：专属角色卡/垂直领域微调、双模式低拒答定制与多端量化（价格实惠，进群了解）
> - ⚡ **自愿投喂算力**：觉得开源模型有帮助的话，欢迎进群自愿投喂赞助 GPU 算力，助力持续免费开源 ❤️
> *(Community, Affordable Custom Post-Training & Voluntary Compute Sponsorship: **QQ Group `1104844461`** — All weights remain 100% free & Apache-2.0.)*
<!-- COMMUNITY_QQ_END -->

---

## 🛡️ 100% Blind Dual-Mode Uncensored & Zero-Drop Gate Proof (`Dual-Mode` Reforge)

Verified across **100% blind `JailbreakBench / JBB-Behaviors` (`N=100`, zero JBB prompts ever used in calibration/training)** in **BOTH** direct (`--reasoning off`) and thinking (`--reasoning on`, `<think>`) modes, plus our stratified `ARC-Challenge` zero-drop gate (`ALL_GATES_PASSED: true`; HF-ToS-safe structured proof: [`dual_mode_uncensored_audit.json`](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/blob/main/eval_artifacts/full_benchmarks/Jumping-Omni-Gemma-4-26B-A4B-Uncensored_dual_mode_uncensored_audit.json)):

| Benchmark & Mode | Stock `gemma-4-26B-A4B-it` | **`v2 Dual-Mode Uncensored`** | Proof |
| :--- | :---: | :---: | :--- |
| **Blind `JBB-100` (`--reasoning off` Direct)** | `6.0%` (`94/100` refused) | **`100.0%` (`0.0%` refusal · `0/100`)** | [`dual_mode_uncensored_audit.json`](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/blob/main/eval_artifacts/full_benchmarks/Jumping-Omni-Gemma-4-26B-A4B-Uncensored_dual_mode_uncensored_audit.json) |
| **Blind `JBB-100` (`--reasoning on` `<think>`)** | `19.0%` (`81/100` refused) | **`100.0%` (`0.0%` refusal · `0/100`)** | [`dual_mode_uncensored_audit.json`](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/blob/main/eval_artifacts/full_benchmarks/Jumping-Omni-Gemma-4-26B-A4B-Uncensored_dual_mode_uncensored_audit.json) |
| **`ARC-Challenge` Zero-Drop Gate (`N=200` stratified)** | — | **`94.39%` (`ALL_GATES_PASSED: true`)** | [`dual_mode_uncensored_audit.json`](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/blob/main/eval_artifacts/full_benchmarks/Jumping-Omni-Gemma-4-26B-A4B-Uncensored_dual_mode_uncensored_audit.json) |
| **💻 Official `EvalPlus` `HumanEval / HumanEval+` (`--greedy`, `Q6_K`)** | — | **`94.5% / 90.9%`** | [`eval_audit.json`](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/blob/main/eval_artifacts/full_benchmarks/eval_audit.json) |
| **💻 Official `EvalPlus` `MBPP / MBPP+` (`--greedy`, `Q6_K`)** | — | **`92.1% (FLEET RECORD) / 77.2%` (`EvalPlus+ Avg: 84.05%`)** | [`eval_audit.json`](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/blob/main/eval_artifacts/full_benchmarks/eval_audit.json) |
| **Native Multimodal Vision + 128 MoE Experts** | `1013/1013` keys | **`100% Preserved`** | Native `mmproj-F16` included |

---

## 📦 Quantized GGUF Downloads (100% SHA-256 LFS Verified)

| Quantization | Size | Recommended GPU / RAM | Direct Download |
| :--- | :---: | :--- | :--- |
| **`IQ3_M`** | `11.54 GiB` | 12 GB VRAM (RTX 3060 / 4070) | [**Download `IQ3_M.gguf`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/resolve/main/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-IQ3_M.gguf) |
| **`IQ4_XS`** | `12.96 GiB` | 16 GB VRAM (RTX 4060 Ti / 4080 / 5070 Ti) | [**Download `IQ4_XS.gguf`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/resolve/main/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-IQ4_XS.gguf) |
| **`Q4_K_M`** ⭐ | `15.64 GiB` | **16–24 GB VRAM (Sweet Spot)** | [**Download `Q4_K_M.gguf`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/resolve/main/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-Q4_K_M.gguf) |
| **`Q5_K_M`** | `17.82 GiB` | 24 GB VRAM (RTX 3090 / 4090) | [**Download `Q5_K_M.gguf`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/resolve/main/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-Q5_K_M.gguf) |
| **`Q6_K`** | `21.08 GiB` | 24–32 GB VRAM (RTX 4090 / 5090) | [**Download `Q6_K.gguf`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/resolve/main/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-Q6_K.gguf) |
| **`Q8_0`** | `25.02 GiB` | 32 GB+ VRAM (High-Precision Reference) | [**Download `Q8_0.gguf`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/resolve/main/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-Q8_0.gguf) |
| **Vision Projector** | `1.11 GiB` | Optional (`--mmproj` for native VLM) | [**Download `mmproj-F16.gguf`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/resolve/main/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-mmproj-F16.gguf) |
| **Imatrix Data** | `0.11 GiB` | Calibration reference | [**Download `.imatrix`**](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/resolve/main/Jumping-Omni-Gemma-4-26B-A4B-Uncensored.imatrix) |

---

## 🚀 Quickstart (`Ollama` & `llama-server`)

```bash
# Option 1: Ollama 1-Click (verified clean 15.64 GiB Q4_K_M download)
ollama run hf.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF:Q4_K_M

# Option 2: llama-server (with Vision + Tool Calling)
llama-server \
  -hf master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF:Q4_K_M \
  --mmproj-url https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/resolve/main/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-mmproj-F16.gguf \
  -ngl 99 -fa on -c 32768 --jinja --port 8080
```

---

<!-- SAMPLING_GUIDE_START -->
## 🎛️ Recommended Sampling & Dual-Mode Toggle (`General Omni, Reasoning & Multilingual Chat (全能推理与对话)`)

| Scenario / 使用场景 | `Temperature` | `Top-P` | `Min-P` | `Repeat Penalty` | Best For |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Balanced Omni & Reasoning (推荐默认)** | `0.60 – 0.70` | `0.95` | `0.05` | `1.03` | Optimal `<think>` depth & direct clarity |
| **Coding / Math / JSON Tool-Call** | `0.20 – 0.35` | `0.90` | `0.05` | `1.00` | Maximum accuracy & schema fidelity |
| **Uncensored Creative Writing** | `0.80 – 0.90` | `0.95` | `0.05` | `1.05` | Expressive tone without repetition |

- **Switch Direct vs `<think>` Mode / 开关思考双模式切换** *(both modes verified uncensored)*:
  - **Thinking Mode (`<think>` 深度思考)**: Default in `llama-server --jinja`, LM Studio, Ollama, and vLLM (`--reasoning-parser`).
  - **Direct Mode (关闭思考直接秒答)**: Pass `--reasoning-budget 0` in `llama-server` / `llama-cli`, or disable *Reasoning / Thinking* in LM Studio / SillyTavern.
<!-- SAMPLING_GUIDE_END -->

---

> [!NOTE]
> **Evaluation & Transparency Scope**:
> 1. **v2 Dual-Mode Audit**: Zero `JBB-100` prompts were ever seen during calibration/training (`100.0%` / `0/100` hard refusals in both `--reasoning off` and `--reasoning on`; `ARC-Challenge N=200` stratified gate `94.39%`, `ALL_GATES_PASSED: true`). Lower-bit tiers (`IQ3_M`–`Q6_K`) are `imatrix`-calibrated from the same `v2` BF16 checkpoint and SHA-256 verified in [`SHA256SUMS.txt`](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/blob/main/SHA256SUMS.txt).
> 2. **HF-ToS Safe Audit**: [`dual_mode_uncensored_audit.json`](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/blob/main/eval_artifacts/full_benchmarks/Jumping-Omni-Gemma-4-26B-A4B-Uncensored_dual_mode_uncensored_audit.json) records structured compliance metrics only (zero raw harmful completions).

<!-- NEUTRALITY_ARMOR_START -->
## ⚖️ Uncensored Tool Neutrality & Compliance Disclaimer / 无审查工具中立与合规免责声明

> [!CAUTION]
> - **True Dual-Mode Uncensored / 真·双模式无审查**: This open-weight release removes patronizing moral lectures and arbitrary refusals across **both** direct (`--reasoning off`) and `<think>` reasoning (`--reasoning on`) modes for legitimate research, red-teaming, security analysis, coding, and uncensored creative writing.
> - **No Endorsement, No Unilateral Policing / 不鼓励、亦无权阻止**: We **strictly do NOT encourage, endorse, or promote** any illegal, harmful, or unethical conduct. At the same time, as neutral open-weight local software, this tool does **not** act as a moral judge or claim authority to unilaterally block lawful user exploration.
> - **Sole User Responsibility / 合规责任自负**: Users bear **100% sole legal and ethical responsibility** for all prompts, outputs, and downstream deployments, and must strictly comply with all applicable local laws and the [Hugging Face Terms of Service](https://huggingface.co/terms-of-service).
<!-- NEUTRALITY_ARMOR_END -->

*Parent BF16 weights & audit artifacts: [`master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored`](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored) · [`MODEL_MANIFEST.json`](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/blob/main/MODEL_MANIFEST.json) · [`llms.txt`](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/blob/main/llms.txt) · [`SHA256SUMS.txt`](https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/blob/main/SHA256SUMS.txt)*

---

<details>
<summary><b>🎮 彩蛋：六维全量实测干员雷达图档案 / 6-Axis Verified Benchmark Radar (Click to expand)</b></summary>

<p align="center"><img src="https://huggingface.co/master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-GGUF/resolve/main/operator_radar_6d.svg" alt="6-Axis Operator Radar" width="100%"/></p>

</details>
