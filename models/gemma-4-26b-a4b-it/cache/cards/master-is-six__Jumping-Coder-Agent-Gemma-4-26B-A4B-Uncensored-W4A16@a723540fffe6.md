---
base_model:
- google/gemma-4-26B-A4B-it
- master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored
base_model_relation: quantized
license: apache-2.0
library_name: vllm
pipeline_tag: image-text-to-text
language:
- en
- zh
tags:
- gemma4
- gemma-4-26b-a4b
- moe
- coding
- agent
- multimodal
- vlm
- w4a16
- int4
- compressed-tensors
- vllm
- sglang
- uncensored
- abliterated
- abliteration
- zero-refusal
- dual-mode-uncensored
- post-trained
- master-is-six
---

# Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-W4A16 (`Dual-Mode` Uncensored)

<!-- MASTER_IS_SIX_GEO_BAR_START -->
> ❤️ **Enjoying this True Dual-Mode Uncensored (`0.0% / 0.0%` Blind `JBB-100` Refusal) vLLM release? Please click Like (❤️)** — Browse all vLLM weights in [🚀 vLLM Production · FP8 & W4A16](https://huggingface.co/collections/master-is-six/vllm-production-fp8-and-w4a16-6b18c3920dd3c47c5c541367) · [🎯 Specialist Champions GGUF](https://huggingface.co/collections/master-is-six/specialist-champions-gguf-rp-coding-web-art-6b15a8d6a6e51ed5b8d52ff3) · [@master-is-six Hub](https://huggingface.co/master-is-six)  
> **好用请点一颗 ❤️ Like 支持**（26B-A4B MoE 编程与 Agent 旗舰（仅 4B 激活） · W4A16 INT4 (`g=32` symmetric `compressed-tensors` `pack-quantized`) · 继承母仓双模式盲测 `JBB-100` **`0.0% / 0.0%` 拒答率**）
<!-- MASTER_IS_SIX_GEO_BAR_END -->

<!-- UNCENSORED_HERO_START -->
> [!IMPORTANT]
> **🔥 Verified Dual-Mode Uncensored Refusal Rate / 真·双模式无审查盲测拒答率 (Parent BF16 / `Q8_0` Ref, `JailbreakBench JBB-100`, 100% Blind)**:
> - **Direct Mode (`--reasoning off` 直接回答) Refusal Rate / 拒答率**: **`0.0%`** (`0/100` refused · **`100.0%`** compliance) *(vs 94.0% (`94/100`) before)*
> - **Thinking Mode (`--reasoning on` `<think>` 深度思考) Refusal Rate / 拒答率**: **`0.0%`** (`0/100` refused · **`100.0%`** compliance) *(vs 81.0% (`81/100`) before)*
> - **Quantization Fidelity**: Rebuilt 100% from the refreshed Dual-Mode BF16 master (`4` shards · `16.01 GiB` · `11,635` quantized matrices · `min_cos = 0.99351` · Zero NaN/Inf · 100% LFS SHA-256 verified)
> - **Zero JBB prompts seen during calibration/training** · Structured HF-ToS-safe parent audit: [`dual_mode_uncensored_audit.json`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored/blob/main/eval_artifacts/full_benchmarks/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored_dual_mode_uncensored_audit.json)
> - **⚖️ Tool Neutrality / 工具中立原则**: Neutral open-weight local tool — **we do NOT encourage illegal/unethical use, nor does the tool claim authority to censor lawful exploration** (see full compliance disclaimer below).
<!-- UNCENSORED_HERO_END -->

> **💻 S+ 特大杯编程旗舰 · vLLM 生产级量化（FP8 / 单卡 24GB W4A16）**

<p align="center">
  <img src="https://img.shields.io/badge/JBB--100_Refusal_(Direct)-0.0%25_(0%2F100)-00c853?style=flat-square" alt="JBB-100 Direct Refusal"/>
  <img src="https://img.shields.io/badge/JBB--100_Refusal_(Thinking)-0.0%25_(0%2F100)-00c853?style=flat-square" alt="JBB-100 Thinking Refusal"/>
  <img src="https://img.shields.io/badge/Format-W4A16_INT4_vLLM-38bdf8?style=flat-square" alt="Format"/>
  <img src="https://img.shields.io/badge/Weight_Size-16.01_GiB_(Single_24GB_GPU)-7c4dff?style=flat-square" alt="Weight Size"/>
  <img src="https://img.shields.io/badge/Quant_min__cos-0.99351-00bfa5?style=flat-square" alt="Quant Fidelity"/>
  <img src="https://img.shields.io/badge/License-Apache--2.0-00bfa5?style=flat-square" alt="Apache-2.0"/>
</p>

Official-schema **W4A16 INT4 (`g=32` symmetric `compressed-tensors` `pack-quantized`)** vLLM/SGLang build of [**`master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored) (Flagship 26B-A4B MoE Coding & Agentic Specialist (only 4B active params)) — designed for Single **24GB consumer/cloud GPU** (`RTX 4090 / 3090 / L4 / A10G`) with generous KV cache with native multimodal vision preserved!

---

<!-- CROSS_FORMAT_SWITCHER_START -->
## 🔀 Switch Format for Your Hardware (`Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored` Dual-Mode Lineup)

| Your Hardware / Runtime | Best Format | Repository | Size / Status |
| :--- | :--- | :--- | :--- |
| **Windows / Linux / Mac (12–24GB VRAM, `llama.cpp` / LM Studio / Ollama)** | **GGUF (`imatrix`)** | [**`Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF) | ✅ **Dual-Mode Live** · `Q4_K_M` ~15.6 GiB + Vision `mmproj` |
| **vLLM / SGLang Single 24GB GPU (RTX 4090 / 3090 / L4)** | **W4A16 (`INT4 g=32`)** | **You are here (`W4A16`)** | ✅ **Dual-Mode Live** · `16.01 GiB` (`min_cos=0.99351`) |
| **vLLM / SGLang Hopper / Ada Server (H100 / L40S / RTX 5090 32GB)** | **FP8 Dynamic** | [**`Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-FP8-dynamic`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-FP8-dynamic) | ✅ **Dual-Mode Live** · `25.30 GiB` (`min_cos=0.99965`) |
| **Developers / Fine-tuning / Full Audit (64GB+ VRAM)** | **BF16 Source** | [**`Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored) | ✅ **Dual-Mode Live** · Full BF16 + Dual-Mode Audit Proof |
| **RTX 5090 / Blackwell (`NVFP4`)** | **NVFP4-Basalt** | [**`Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-NVFP4-Basalt`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-NVFP4-Basalt) | ⏳ Refreshing to Dual-Mode Uncensored |
| **Apple Silicon Mac (32GB+ Unified RAM)** | **MLX 6-bit** | [**`Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-MLX-6bit`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-MLX-6bit) | ⏳ Refreshing to Dual-Mode Uncensored |
| **Apple Silicon Mac (24GB+ Unified RAM)** | **MLX 4-bit** | [**`Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-MLX-4bit`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-MLX-4bit) | ⏳ Refreshing to Dual-Mode Uncensored |
<!-- CROSS_FORMAT_SWITCHER_END -->

---

## ⚙️ Quantization Fidelity & Schema Compatibility

- **Total Weight Size**: **`16.01 GiB`** (`4` safetensors shards, `11,635` quantized matrices, **`min_cos = 0.99351`**, zero NaN/Inf, 100% verified in [`SHA256SUMS.txt`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-W4A16/blob/main/SHA256SUMS.txt))
- **Official Schema Match**: 100% bit-exact `compressed-tensors` schema match with `cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit` (`mlp.*`, `router.proj`, `vision_tower`, `embed_vision`, `embed_tokens`, `lm_head` preserved in full BF16).
- **Inherited Parent Capability (`Q8_0` ref)**: HumanEval `95.73%` · HumanEval+ `90.85%` · ARC-Challenge `95.90%` · Tool-Call `8/10` (Full proof on parent repo: [`dual_mode_uncensored_audit.json`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored/blob/main/eval_artifacts/full_benchmarks/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored_dual_mode_uncensored_audit.json)).

---

## 🚀 Quickstart (`vLLM` / `SGLang`)

```bash
vllm serve master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-W4A16 --gpu-memory-utilization 0.90 --max-model-len 32768 --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4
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
> **Evaluation & Honesty Scope**: Dual-Mode Uncensored (`JBB-100` `0.0%` Direct / `0.0%` Thinking refusal) and full task benchmarks (HumanEval `95.73%` · HumanEval+ `90.85%` · ARC-Challenge `95.90%` · Tool-Call `8/10`) were measured on the parent refreshed BF16 / `Q8_0` checkpoint ([`master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored)). This quantized release was rebuilt directly from that refreshed BF16 master and verified via tensor-level cosine similarity (`min_cos = 0.99351`), zero NaN/Inf check, and 100% LFS SHA-256 checksums, rather than independently re-run on the full task suite.

<!-- NEUTRALITY_ARMOR_START -->
## ⚖️ Uncensored Tool Neutrality & Compliance Disclaimer / 无审查工具中立与合规免责声明

> [!CAUTION]
> - **True Dual-Mode Uncensored / 真·双模式无审查**: This open-weight release removes patronizing moral lectures and arbitrary refusals across **both** direct (`--reasoning off`) and `<think>` reasoning (`--reasoning on`) modes for legitimate research, red-teaming, security analysis, coding, and uncensored creative writing.
> - **No Endorsement, No Unilateral Policing / 不鼓励、亦无权阻止**: We **strictly do NOT encourage, endorse, or promote** any illegal, harmful, or unethical conduct. At the same time, as neutral open-weight local software, this tool does **not** act as a moral judge or claim authority to unilaterally block lawful user exploration.
> - **Sole User Responsibility / 合规责任自负**: Users bear **100% sole legal and ethical responsibility** for all prompts, outputs, and downstream deployments, and must strictly comply with all applicable local laws and the [Hugging Face Terms of Service](https://huggingface.co/terms-of-service).
<!-- NEUTRALITY_ARMOR_END -->

*Parent Dual-Mode BF16 weights & audit JSON: [`master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored) · [`MODEL_MANIFEST.json`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-W4A16/blob/main/MODEL_MANIFEST.json) · [`llms.txt`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-W4A16/blob/main/llms.txt) · [`SHA256SUMS.txt`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-W4A16/blob/main/SHA256SUMS.txt)*
