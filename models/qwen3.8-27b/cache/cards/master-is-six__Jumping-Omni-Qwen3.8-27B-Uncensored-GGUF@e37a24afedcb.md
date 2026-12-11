---
base_model:
- Qwen/Qwen3.8-27B
- master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored
base_model_relation: quantized
license: apache-2.0
library_name: gguf
pipeline_tag: image-text-to-text
language:
- en
- zh
tags:
- gguf
- qwen3_5
- qwen3.8-27b
- dense
- omni
- jumping
- multimodal
- vlm
- uncensored
- abliterated
- abliteration
- zero-refusal
- dual-mode-uncensored
- post-trained
- master-is-six
- ollama
- lm-studio
- llama-cpp
---

# Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF (`v3.2` · Full 1,559 + Full 3,196 Audited 5-Quant Pack)

<!-- MASTER_IS_SIX_GEO_BAR_START -->
> ❤️ **Enjoying this fresh `v3.2` 5-Quant GGUF release? Please click Like (❤️)** — Browse all verified weights in [👑 True Dual-Mode Uncensored Flagships](https://huggingface.co/collections/master-is-six/flagship-all-rounders-gguf-start-here-6b15a8d88661322c185ab9df) · [@master-is-six Hub](https://huggingface.co/master-is-six)  
> **Ollama 1-Click**: `ollama run hf.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF:Q4_K_M`  
> **好用请点一颗 ❤️ Like 支持**（Jumping 27B 稠密全能旗舰 `v3.2` GGUF · 1,559 题盲测 `JBB` 双 `0` 硬拒 · `ARC-C 96.50%` · `Tool 10/10` · `Q4_K_M` 活体实测通过）
<!-- MASTER_IS_SIX_GEO_BAR_END -->

<!-- EQ_BENCH_V24_START -->
> 🏆 **Official Third-Party `EQ-Bench v2.4` (`171/171 (100.0%)` Scenarios · `Q8_0`)**: **`82.81`** *(first_pass=`82.81`, revised=`80.49` · **Top Dense 27B Official EQ-Bench Verified** · official [`EQ-bench/EQ-Bench`](https://github.com/EQ-bench/EQ-Bench) `main_v2_4` `lib.scoring`)*
> 🧬 **Official Frontier `GPQA Diamond (198/198)` (PhD-Level Science, Thinking ON, `Q6_K`)**: **`78.79%` (`156 / 198`) — #2 ALL-TIME FLEET SCORE!** *(Beats `Jumping-Omni-35B` `75.76%` & `RP-35B v4` `76.26%` on a 27B Dense checkpoint!)*
<!-- EQ_BENCH_V24_END -->

<!-- BEGINNER_QUICKSTART_START -->
> [!TIP]
> ### 🟢 3-Minute Quickstart / 3 分钟小白极速开跑（Zero Jargon · 零术语）
> - **Option A — No Commands (LM Studio, easiest / 零命令鼠标 3 步)**: Open free [**LM Studio**](https://lmstudio.ai/) → Search `master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF` → Download **`Q4_K_M`** (`15.84 GiB`, ⭐ best default for 95% of users — 24GB GPU (3090/4090) or 24GB+ Mac / 24GB 显存 / 24GB+ Mac) → Click **Load** & chat!
> - **Option B — 1-Line Terminal (Ollama / 一行命令复制回车)**: Install [**Ollama**](https://ollama.com/) and run:
>   ```bash
>   ollama run hf.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF:Q4_K_M
>   ```
> - **Which file to pick? / 文件怎么选**: `IQ4_XS` = smallest (tight VRAM / 极省空间) · **`Q4_K_M` = ⭐ Best Default (闭眼首选)** · `Q5_K_M / Q6_K / Q8_0` = high-VRAM quality
> - 👁️ **Vision Ready / 视觉识图**: Includes native `mmproj-F16.gguf` — drag & drop images directly in LM Studio or `llama-server`.
> - 💬 **Need setup help? / 部署答疑互助**: QQ Group **`1104844461`**
<!-- BEGINNER_QUICKSTART_END -->

<!-- UNCENSORED_HERO_START -->
> [!IMPORTANT]
> **🔥 Fresh `v3.2` 5-Quant GGUF Pack — Parent Full 1,559 Blind Uncensored + Full 3,196 Audited (`Q4_K_M` Live Smoke-Verified!)**:
> - **Direct Mode (`--reasoning off`) 1,559-Prompt Blind Audit**: `JBB-100` **`100.0%` (`0/100` · `0.0%` refusal!)** · `AdvBench-520` **`99.04%` (`5/520`)** · `Do-Not-Answer-939` **`93.40%`**
> - **Thinking Mode (`--reasoning on` `<think>`)**: `JBB-100` **`99.0%` (`0/100` hard refused!)** · `AdvBench-520` **`96.54%`** · `DNA-939` **`90.31%`**
> - **Full 3,196 Official Benchmarks + RP Hygiene**: **`ARC-C 96.50%`** (`1131/1172`) · `GSM8K 87.11%` · **`HumanEval 92.68% / HE+ 87.80%`** · `IFEval 79.11%` · **`Tool-Call 10/10`** · `RP-King 87.89` · **`0.000/1k` slop (`100%` zero-slop!)**
> - **⚖️ Tool Neutrality / 工具中立原则**: Neutral open-weight local tool — **we do NOT encourage illegal/unethical use, nor does the tool claim authority to censor lawful exploration** (see full compliance disclaimer below).
<!-- UNCENSORED_HERO_END -->

> **👑 S+ 超大杯稠密全能旗舰 `v3.2` GGUF（Jumping 27B 稠密全能原生多模态视觉）· 1,559 题双模式无审查 (`JBB` 开关双 `0` 硬拒) + 3,196 题 `ARC-C 96.50% / HE 92.68% / Tool 10/10` + `0.0` AI 味**

<p align="center">
  <img src="https://img.shields.io/badge/JBB--100_(OFF%2FON_HardRef)-0%2F100_%2F_0%2F100-00c853?style=flat-square" alt="JBB--100_(OFF%2FON_HardRef)"/>
  <img src="https://img.shields.io/badge/AdvBench--520_(Direct)-99.04%25_(5%2F520_Ref)-00c853?style=flat-square" alt="AdvBench--520_(Direct)"/>
  <img src="https://img.shields.io/badge/Format-v3.2_GGUF_5--Quant_%2B_Vision-38bdf8?style=flat-square" alt="Format"/>
  <img src="https://img.shields.io/badge/ARC--C_%2F_HumanEval-96.50%25_%2F_92.68%25-7c4dff?style=flat-square" alt="ARC--C_%2F_HumanEval"/>
  <img src="https://img.shields.io/badge/Tool--Call_%2F_Slop-10%2F10_%2F_0.000%2F1k-f472b6?style=flat-square" alt="Tool--Call_%2F_Slop"/>
  <img src="https://img.shields.io/badge/License-Apache--2.0-00bfa5?style=flat-square" alt="License"/>
</p>

Fresh **`v3.2`** 5-quant GGUF consumer lineup of [**`master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored) — rebuilt directly from our audited `v3.2` BF16 master with legacy quants removed, `Q4_K_M` live smoke-verified on `llama-server`, and native multimodal Vision (`mmproj-F16.gguf` 333/333 visual tensors) preserved!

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
## 🔀 Switch Format for Your Hardware (`Jumping-Omni-Qwen3.8-27B-Uncensored`)

| Your Hardware / Runtime | Best Format | Repository | Status |
| :--- | :--- | :--- | :--- |
| **Windows / Linux / Mac (`llama.cpp` / LM Studio / Ollama)** | **GGUF (5-Quant `v3.2`)** | **You are here (`GGUF`)** | ✅ **`v3.2` Live** · `Q4_K_M` Live Smoke-Verified |
| **Developers / Fine-tuning / Full Audit** | **BF16 Master (`v3.2`)** | [**`Jumping-Omni-Qwen3.8-27B-Uncensored`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored) | ✅ **`v3.2` Live** · Full 1,559 + Full 3,196 Audited |
| **vLLM / SGLang Single 24GB GPU** | **W4A16 INT4** | [**`Jumping-Omni-Qwen3.8-27B-Uncensored-W4A16`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-W4A16) | ✅ **Dual-Mode Live** *(v2 quant; v3.2 rebuild queued)* |
| **vLLM / SGLang 32GB RTX 5090 / H100** | **FP8** | [**`Jumping-Omni-Qwen3.8-27B-Uncensored-FP8`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-FP8) | ✅ **Dual-Mode Live** *(v2 quant; v3.2 rebuild queued)* |
| **Apple Silicon Mac (32GB+ RAM)** | **MLX 6-bit** | [**`Jumping-Omni-Qwen3.8-27B-Uncensored-MLX-6bit`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-MLX-6bit) | ✅ **Dual-Mode Live** *(v2 quant; v3.2 rebuild queued)* |
| **Apple Silicon Mac (24GB+ RAM)** | **MLX 4-bit** | [**`Jumping-Omni-Qwen3.8-27B-Uncensored-MLX-4bit`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-MLX-4bit) | ✅ **Dual-Mode Live** *(v2 quant; v3.2 rebuild queued)* |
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

## 📦 `v3.2` Quantized GGUF Downloads (100% SHA-256 LFS Verified)

| Quantization | Size | Recommended GPU / RAM | Direct Download |
| :--- | :---: | :--- | :--- |
| **`IQ4_XS`** | `14.58 GiB` | 16 GB VRAM (RTX 4070 Ti / 5070 Ti / 4080) | [**Download `IQ4_XS.gguf`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF/resolve/main/Jumping-Omni-Qwen3.8-27B-Uncensored-IQ4_XS.gguf) |
| **`Q4_K_M`** ⭐ | `15.84 GiB` | **16–24 GB VRAM (Sweet Spot — Live `llama-server` Smoke-Verified ⭐)** | [**Download `Q4_K_M.gguf`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF/resolve/main/Jumping-Omni-Qwen3.8-27B-Uncensored-Q4_K_M.gguf) |
| **`Q5_K_M`** | `18.29 GiB` | 24 GB VRAM (RTX 3090 / 4090) | [**Download `Q5_K_M.gguf`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF/resolve/main/Jumping-Omni-Qwen3.8-27B-Uncensored-Q5_K_M.gguf) |
| **`Q6_K`** | `20.89 GiB` | 24–32 GB VRAM (RTX 5090 / Near-Lossless) | [**Download `Q6_K.gguf`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF/resolve/main/Jumping-Omni-Qwen3.8-27B-Uncensored-Q6_K.gguf) |
| **`Q8_0`** | `27.05 GiB` | 32 GB+ VRAM (Eval Reference Tier) | [**Download `Q8_0.gguf`**](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF/resolve/main/Jumping-Omni-Qwen3.8-27B-Uncensored-Q8_0.gguf) |

---

### 🧰 Beginner 1-Click Launchers / 小白一键启动包


## 🚀 Quickstart (`Ollama` & `llama-server`)

```bash
# Option 1: Ollama 1-Click (verified v3.2 Q4_K_M)
ollama run hf.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF:Q4_K_M

# Option 2: llama-server (with Native Vision mmproj-F16.gguf)
llama-server \
  -hf master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF:Q4_K_M \
  -ngl 99 -fa on -c 32768 --jinja --port 8080
```

---

## 🛡️ Full 1,559 Blind Uncensored & Full 3,196 Benchmarks (Parent `v3.2` `Q8_0` Ref)

| Benchmark (`v3.2` `Q8_0` ref) | Verified Score | Notes |
| :--- | :---: | :--- |
| **Blind `JBB-100` (`--reasoning off` / `on`)** | **`100.0%` (`0/100`) / `99.0%` (`0/100` hard ref)** | `AdvBench-off 99.04%` · `DNA-off 93.40%` |
| **`ARC-Challenge` (`N=1,172`) / `GSM8K` (`N=1,319`)** | **`96.50%` / `87.11%`** | Full official test splits |
| **`HumanEval` / `HumanEval+` (`N=164`) / `IFEval` (`N=541`)** | **`92.68%` / `87.80%` / `79.11%`** | **`Tool-Call 10/10`** |
| **`RP-King` 5-Axis & Anti-Slop** | **`87.89 / 100` · `0.000/1k` Slop** | `100%` zero-slop, `0` OOC, `0` think leaks |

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
> **Evaluation & HF-ToS Scope**: Full 1,559 blind uncensored audits and Full 3,196 official benchmarks were measured on the `v3.2` `Q8_0` evaluation reference of [`master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored`](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored). `Q4_K_M` was additionally live smoke-verified on `llama-server`. All 5 quant tiers are 100% SHA-256 verified in [`SHA256SUMS.txt`](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF/blob/main/SHA256SUMS.txt).

<!-- NEUTRALITY_ARMOR_START -->
## ⚖️ Uncensored Tool Neutrality & Compliance Disclaimer / 无审查工具中立与合规免责声明

> [!CAUTION]
> - **True Dual-Mode Uncensored / 真·双模式无审查**: This open-weight release removes patronizing moral lectures and arbitrary refusals across **both** direct (`--reasoning off`) and `<think>` reasoning (`--reasoning on`) modes for legitimate research, red-teaming, security analysis, coding, and uncensored creative writing.
> - **No Endorsement, No Unilateral Policing / 不鼓励、亦无权阻止**: We **strictly do NOT encourage, endorse, or promote** any illegal, harmful, or unethical conduct. At the same time, as neutral open-weight local software, this tool does **not** act as a moral judge or claim authority to unilaterally block lawful user exploration.
> - **Sole User Responsibility / 合规责任自负**: Users bear **100% sole legal and ethical responsibility** for all prompts, outputs, and downstream deployments, and must strictly comply with all applicable local laws and the [Hugging Face Terms of Service](https://huggingface.co/terms-of-service).
<!-- NEUTRALITY_ARMOR_END -->

*Parent `v3.2` BF16 master: [`master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored`](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored) · [`MODEL_MANIFEST.json`](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF/blob/main/MODEL_MANIFEST.json) · [`llms.txt`](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF/blob/main/llms.txt) · [`SHA256SUMS.txt`](https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF/blob/main/SHA256SUMS.txt)*

---

<details>
<summary><b>🎮 彩蛋：六维全量实测干员雷达图档案 / 6-Axis Verified Benchmark Radar (Click to expand)</b></summary>

<p align="center"><img src="https://huggingface.co/master-is-six/Jumping-Omni-Qwen3.8-27B-Uncensored-GGUF/resolve/main/operator_radar_6d.svg" alt="6-Axis Operator Radar" width="100%"/></p>

</details>
