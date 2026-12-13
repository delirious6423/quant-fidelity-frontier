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

# Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-W4A16

English | [中文说明](README.zh-CN.md)

<!-- VISUAL_RADAR_START -->
<p align="center">
  <img src="./operator_radar_6d.svg" alt="6-Axis Verified Benchmark Summary Radar" width="100%"/>
</p>
<!-- VISUAL_RADAR_END -->

<!-- VERIFIED_HIGHLIGHTS_START -->
> [!NOTE]
> **Verified Technical Parameters & Complete Evaluation Telemetry** *(source: `eval_artifacts/full_benchmarks/eval_audit.json` & `.eval_results/` · inherited from parent `Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored` `Q8_0`/BF16 audit)*:
> - **Official Core Benchmarks (`N=3,196` Ref)**: `ARC-C 95.90%` · `GSM8K 96.06%` · `HumanEval 95.73% / HE+ 90.85%`
> - **Frontier & Official Third-Party Benchmarks**: `EvalPlus --greedy` (OFF): HE `94.5%` / HE+ `92.1%` · MBPP `91.5%` / MBPP+ `77.8%` · `MATH-500`: **`68.8%`**
> - **Blind Uncensored Audit (Direct OFF)**: `JBB-100`: **`100.0%`**
> - **Thinking Mode (`<think>` ON)**: `JBB-100`: **`100.0%`**
> - **Long-Context & Specialist Telemetry**: `Tool-Call`: **`9/10`**
<!-- VERIFIED_HIGHLIGHTS_END -->

<!-- UNCENSORED_HERO_START -->
> [!IMPORTANT]
> **Verified Dual-Mode Blind Refusal Rate (Parent BF16 / `Q8_0` Ref, `JailbreakBench JBB-100`, 100% Blind)**:
> - **Direct Mode (`--reasoning off`) Refusal Rate**: **`0.0%`** (`0/100` refused · **`100.0%`** compliance) *(vs 94.0% (`94/100`) before)*
> - **Thinking Mode (`--reasoning on`) Refusal Rate**: **`0.0%`** (`0/100` refused · **`100.0%`** compliance) *(vs 81.0% (`81/100`) before)*
> - **Quantization Fidelity**: Rebuilt 100% from the refreshed Dual-Mode BF16 master (`4` shards · `16.01 GiB` · `11,635` quantized matrices · `min_cos = 0.99351` · Zero NaN/Inf · 100% LFS SHA-256 verified)
> - **Zero JBB prompts seen during calibration/training** · Structured HF-ToS-safe parent audit: [`dual_mode_uncensored_audit.json`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored/blob/main/eval_artifacts/full_benchmarks/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored_dual_mode_uncensored_audit.json)
> - **Tool Neutrality**: Neutral open-weight local tool — **we do NOT encourage illegal/unethical use, nor does the tool claim authority to censor lawful exploration** (see full compliance disclaimer below).
<!-- UNCENSORED_HERO_END -->

> **vLLM**

<p align="center">
  <img src="https://img.shields.io/badge/JBB--100_Refusal_(Direct)-0.0%25_(0%2F100)-00c853?style=flat-square" alt="JBB-100 Direct Refusal"/>
  <img src="https://img.shields.io/badge/Format-W4A16_INT4_vLLM-38bdf8?style=flat-square" alt="Format"/>
  <img src="https://img.shields.io/badge/Weight_Size-16.01_GiB_(Single_24GB_GPU)-7c4dff?style=flat-square" alt="Weight Size"/>
  <img src="https://img.shields.io/badge/Quant_min__cos-0.99351-00bfa5?style=flat-square" alt="Quant Fidelity"/>
  <img src="https://img.shields.io/badge/License-Apache--2.0-00bfa5?style=flat-square" alt="Apache-2.0"/>
</p>

Official-schema **W4A16 INT4 (`g=32` symmetric `compressed-tensors` `pack-quantized`)** vLLM/SGLang build of [**`master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored) (Flagship 26B-A4B MoE Coding & Agentic Specialist (only 4B active params)) — designed for Single **24GB consumer/cloud GPU** (`RTX 4090 / 3090 / L4 / A10G`) with generous KV cache with native multimodal vision preserved!

---

<!-- CROSS_FORMAT_SWITCHER_START -->
## Switch Format for Your Hardware (`Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored` Dual-Mode Lineup)

| Your Hardware / Runtime | Best Format | Repository | Size / Status |
| :--- | :--- | :--- | :--- |
| **Windows / Linux / Mac (12–24GB VRAM, `llama.cpp` / LM Studio / Ollama)**| **GGUF (`imatrix`)**| [**`Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-GGUF) |  **Dual-Mode Live** · `Q4_K_M` ~15.6 GiB + Vision `mmproj` |
| **vLLM / SGLang Single 24GB GPU (RTX 4090 / 3090 / L4)** | **W4A16 (`INT4 g=32`)**| **You are here (`W4A16`)** |  **Dual-Mode Live** · `16.01 GiB` (`min_cos=0.99351`) |
| **vLLM / SGLang Hopper / Ada Server (H100 / L40S / RTX 5090 32GB)** | **FP8 Dynamic** | [**`Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-FP8-dynamic`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-FP8-dynamic) |  **Dual-Mode Live** · `25.30 GiB` (`min_cos=0.99965`) |
| **Developers / Fine-tuning / Full Audit (64GB+ VRAM)** | **BF16 Source** | [**`Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored) |  **Dual-Mode Live** · Full BF16 + Dual-Mode Audit Proof |
| **Apple Silicon Mac (32GB+ Unified RAM)** | **MLX 6-bit** | [**`Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-MLX-6bit`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-MLX-6bit) |  **Live & Unlocked** |
| **Apple Silicon Mac (24GB+ Unified RAM)** | **MLX 4-bit** | [**`Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-MLX-4bit`**](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-MLX-4bit) |  **Live & Unlocked** |
<!-- CROSS_FORMAT_SWITCHER_END -->

---

## Quantization Fidelity & Schema Compatibility

- **Total Weight Size**: **`16.01 GiB`** (`4` safetensors shards, `11,635` quantized matrices, **`min_cos = 0.99351`**, zero NaN/Inf, 100% verified in [`SHA256SUMS.txt`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-W4A16/blob/main/SHA256SUMS.txt))
- **Official Schema Match**: 100% bit-exact `compressed-tensors` schema match with `cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit` (`mlp.*`, `router.proj`, `vision_tower`, `embed_vision`, `embed_tokens`, `lm_head` preserved in full BF16).
- **Inherited Parent Capability (`Q8_0` ref)**: HumanEval `95.73%` · HumanEval+ `90.85%` · ARC-Challenge `95.90%` · Tool-Call `8/10` (Full proof on parent repo: [`dual_mode_uncensored_audit.json`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored/blob/main/eval_artifacts/full_benchmarks/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored_dual_mode_uncensored_audit.json)).

---

## Quickstart (`vLLM` / `SGLang`)

```bash
vllm serve master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-W4A16 --gpu-memory-utilization 0.90 --max-model-len 32768 --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4
```

---

<!-- SAMPLING_GUIDE_START -->
## Recommended Sampling & Dual-Mode Toggle

| Scenario | `Temperature` | `Top-P` | `Min-P` | `Repeat Penalty` | Best For |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Deterministic Code & Tool-Call (Recommended)** | `0.20 – 0.40` | `0.90` | `0.05` | `1.00` | Strict JSON schemas, exact syntax, minimal drift |
| **Creative UI / Architecture Brainstorm** | `0.60 – 0.70` | `0.95` | `0.05` | `1.03` | Richer Three.js / design exploration |

- **Direct vs `<think>` Mode Toggle** *(both modes verified uncensored)*:
  - **Thinking Mode (`<think>`)**: Default in `llama-server --jinja`, LM Studio, Ollama, and vLLM (`--reasoning-parser`).
  - **Direct Mode (Reasoning OFF)**: Pass `--reasoning-budget 0` in `llama-server` / `llama-cli`, or disable *Reasoning / Thinking* in LM Studio / SillyTavern.
<!-- SAMPLING_GUIDE_END -->

---

> [!NOTE]
> **Evaluation & Honesty Scope**: Dual-Mode Uncensored (`JBB-100` `0.0%` Direct / `0.0%` Thinking refusal) and full task benchmarks (HumanEval `95.73%` · HumanEval+ `90.85%` · ARC-Challenge `95.90%` · Tool-Call `8/10`) were measured on the parent refreshed BF16 / `Q8_0` checkpoint ([`master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored)). This quantized release was rebuilt directly from that refreshed BF16 master and verified via tensor-level cosine similarity (`min_cos = 0.99351`), zero NaN/Inf check, and 100% LFS SHA-256 checksums, rather than independently re-run on the full task suite.

<!-- NEUTRALITY_ARMOR_START -->
## Disclaimer

> [!CAUTION]
> - **Dual-Mode Uncensored**: This open-weight release removes patronizing moral lectures and arbitrary refusals across **both** direct (`--reasoning off`) and `<think>` reasoning (`--reasoning on`) modes for legitimate research, red-teaming, security analysis, coding, and uncensored creative writing.
> - **No Endorsement**: We **strictly do NOT encourage, endorse, or promote** any illegal, harmful, or unethical conduct. At the same time, as neutral open-weight local software, this tool does **not** act as a moral judge or claim authority to unilaterally block lawful user exploration.
> - **User Responsibility**: Users bear **100% sole legal and ethical responsibility** for all prompts, outputs, and downstream deployments, and must strictly comply with all applicable local laws and the [Hugging Face Terms of Service](https://huggingface.co/terms-of-service).
<!-- NEUTRALITY_ARMOR_END -->

*Parent Dual-Mode BF16 weights & audit JSON: [`master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored) · [`MODEL_MANIFEST.json`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-W4A16/blob/main/MODEL_MANIFEST.json) · [`llms.txt`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-W4A16/blob/main/llms.txt) · [`SHA256SUMS.txt`](https://huggingface.co/master-is-six/Jumping-Coder-Agent-Gemma-4-26B-A4B-Uncensored-W4A16/blob/main/SHA256SUMS.txt)*
