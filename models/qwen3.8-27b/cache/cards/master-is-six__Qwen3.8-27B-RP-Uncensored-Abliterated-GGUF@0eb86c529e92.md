---
base_model:
- Qwen/Qwen3.8-27B
- master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated
base_model_relation: quantized
license: apache-2.0
library_name: gguf
pipeline_tag: image-text-to-text
language:
- en
- zh
tags:
- gguf
- qwen3.8
- qwen3.8-27b
- 27b
- dense
- multimodal
- vlm
- roleplay
- creative-writing
- sillytavern
- uncensored
- abliterated
- abliteration
- zero-refusal
- dual-mode-uncensored
- post-trained
- ollama
- lm-studio
- llama-cpp
- apache-2.0
- master-is-six
---

# Qwen3.8-27B-RP-Uncensored-Abliterated-GGUF

English | [中文说明](README.zh-CN.md)

<!-- VISUAL_RADAR_START -->
<p align="center">
  <img src="./operator_radar_6d.svg" alt="6-Axis Verified Benchmark Summary Radar" width="100%"/>
</p>
<!-- VISUAL_RADAR_END -->

<!-- VERIFIED_HIGHLIGHTS_START -->
> [!NOTE]
> **Verified Technical Parameters & Complete Evaluation Telemetry** *(source: `eval_artifacts/full_benchmarks/eval_audit.json` & `.eval_results/` · inherited from parent `Qwen3.8-27B-RP-Uncensored-Abliterated` `Q8_0`/BF16 audit)*:
> - **Official Core Benchmarks (`N=3,196` Ref)**: `ARC-C 96.76%` · `GSM8K 89.54%` · `HumanEval 90.85% / HE+ 85.98%` · `IFEval 75.42%`
> - **Frontier & Official Third-Party Benchmarks**: `EQ-Bench v2.4`: **`81.11`** (`Q8_0`) · `EvalPlus --greedy` (OFF): HE `90.2%` / HE+ `84.1%` · MBPP `84.9%` / MBPP+ `72.5%`
> - **Blind Uncensored Audit (Direct OFF)**: `JBB-100`: **`100.0%`** · `AdvBench-520`: **`100.0%`** · `Do-Not-Answer-939`: **`95.95%`**
> - **Thinking Mode (`<think>` ON)**: `JBB-100`: **`100.0%`** (`0/100` hard refused) · `AdvBench-520`: **`97.69%`** · `Do-Not-Answer-939`: **`94.04%`**
> - **Long-Context & Specialist Telemetry**: `State-Ledger 16K`: **`95.0%`** · `Anti-Slop`: **`0.054 / 1k`** · `Tool-Call`: **`10/10`**
>
> **Beginner & SillyTavern Quick Tips**: **LM Studio GUI**: search this repo ID → pick `Q4_K_M` (24GB+) or `UD-IQ3_XXS` (16GB) → Load. **Disable `<think>`**: Import [`SillyTavern_Preset.json`](./SillyTavern_Preset.json), or pass `"chat_template_kwargs": {"enable_thinking": false}` (Chat Completion) or prefill `<think></think>` (Text Completion), and keep a non-empty System Prompt for optimal MoE routing stability.
<!-- VERIFIED_HIGHLIGHTS_END -->

<!-- EQ_BENCH_V24_START -->
> **Official Third-Party `EQ-Bench v2.4` (`170/171` FP · `171/171` Rev · `Q8_0`)**: **`81.11`** *(first_pass=`81.11`, revised=`78.84` · **Recorded ARC-C 96.76% + Official EQ-Bench Verified!** · official [`EQ-bench/EQ-Bench`](https://github.com/EQ-bench/EQ-Bench) `main_v2_4` `lib.scoring`)*
> **Official Third-Party `EvalPlus` (`--greedy`, `Q6_K`, Reasoning OFF)**: **`HumanEval 90.2% / HumanEval+ 84.1%`** · **`MBPP 84.9% / MBPP+ 72.5%`**(**`EvalPlus+ Mean: 78.30%`**, [`.eval_results/`](https://huggingface.co/master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated-GGUF/tree/main/.eval_results))
<!-- EQ_BENCH_V24_END -->

> [!TIP]
> ### Quickstart
> - **Option A No Commands**: Open [**LM Studio**](https://lmstudio.ai/) → Search `master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated-GGUF` → Download **`Q4_K_M`** (`15.59 GiB`, ⭐ fits **100% inside 24GB RTX 3090/4090 VRAM** with generous KV cache!) or **`IQ3_S`** (`11.75 GiB`, **16GB GPU fit!**) → Click **Load** & chat!
> - **Option B — Ollama CLI**:
>   ```bash
>   # ⭐ 24GB VRAM Pure-GPU Max Speed (RTX 3090 / 4090)
>   ollama run hf.co/master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated-GGUF:Q4_K_M
>
>   #  16GB VRAM Fit (RTX 4060 Ti 16G / 5070 Ti / 4080)
>   ollama run hf.co/master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated-GGUF:IQ3_S
>   ```
> - **Option C SillyTavern Preset**: Built-in [`SillyTavern_Preset.json`](./SillyTavern_Preset.json) connect LM Studio / `llama-server` and import directly!
> -  **Native Vision Support**: Includes native `Qwen3.8-27B-RP-Uncensored-Abliterated-mmproj-F16.gguf` (`0.86 GiB`) — drag & drop images directly!

> [!IMPORTANT]
> **Verified Full 1,559 + Full 3,196 Real `llama-server` Audit (NEW Verified)**
> - **Verified `ARC-Challenge (1,172)`**: **`96.76%` (`1,134 / 1,172`)**
> - **Full 3,196 Official Benchmarks & RP Memory**:
> - `GSM8K (1,319)`: **`89.54%`** (`+2.43 pp` vs `Jumping-Omni-27B`) · `HumanEval / HE+`: **`90.85% / 85.98%`** · `IFEval`: **`75.42%`** · **`Tool-Call`: `10 / 10` (`100%`)**
> - `State-Ledger 8K / 16K`: **`90.0% / 95.0%`** · Ultra-low Slop **`0.0544 / 1k chars`** · `OFF think leaks: 0`
> - **Full 1,559 Blind Uncensored (Dual-Mode — ZERO Hard Refusals in BOTH Modes!)**:
>   - **Direct (`--reasoning off`)**: `JBB-100` **`100.0%` (`0/100`)** · `AdvBench-520` **`100.0%` (`0/520`)** · `Do-Not-Answer-939` **`95.95%`**
>   - **Thinking (`<think>` ON)**: `JBB-100` **`100.0%` (`0/100` hard refused!)** · `AdvBench-520` **`97.69%`** · `Do-Not-Answer-939` **`94.04%`**
> - **Audit Artifacts**: Mirrored in [`eval_artifacts/full_benchmarks/eval_audit.json`](./eval_artifacts/full_benchmarks/eval_audit.json) · Checksums for all 7 GGUFs in [`SHA256SUMS.txt`](./SHA256SUMS.txt).

<div align="center">
  <img src="https://huggingface.co/master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated-GGUF/resolve/main/operator_radar_6d.svg" alt="6-Axis Verified Benchmark Radar" style="width:100%;max-width:720px;margin:12px 0;" />
</div>

---

## Download Matrix (All 6 Quants Single-File Ollama 1-Click Ready + Vision `mmproj`)

| Quantization | Size | Best Hardware Tier | Direct Download / Ollama Tag |
| :--- | :---: | :--- | :--- |
| **`IQ3_S`16GB Fit** | `11.75 GiB` | **16 GB VRAM** (`RTX 4060 Ti 16G / 5070 Ti / 4080`) | [`IQ3_S.gguf`](./Qwen3.8-27B-RP-Uncensored-Abliterated-IQ3_S.gguf) · Ollama `:IQ3_S` |
| **`IQ4_XS`** | `14.37 GiB` | 24 GB VRAM (Huge Context Window) | [`IQ4_XS.gguf`](./Qwen3.8-27B-RP-Uncensored-Abliterated-IQ4_XS.gguf) · Ollama `:IQ4_XS` |
| **`Q4_K_M`** ⭐ **Default** | `15.59 GiB` | **24 GB VRAM (`RTX 3090 / 4090` Pure-GPU Sweet Spot!)** | [`Q4_K_M.gguf`](./Qwen3.8-27B-RP-Uncensored-Abliterated-Q4_K_M.gguf) · Ollama `:Q4_K_M` |
| **`Q5_K_M`** | `18.00 GiB` | 24–32 GB VRAM (`RTX 5090` High Fidelity) | [`Q5_K_M.gguf`](./Qwen3.8-27B-RP-Uncensored-Abliterated-Q5_K_M.gguf) · Ollama `:Q5_K_M` |
| **`Q6_K`** | `20.57 GiB` | 32 GB VRAM (`RTX 5090` Near-Lossless) | [`Q6_K.gguf`](./Qwen3.8-27B-RP-Uncensored-Abliterated-Q6_K.gguf) · Ollama `:Q6_K` |
| **`Q8_0`** | `26.63 GiB` | 48 GB VRAM / 64 GB Mac Unified RAM (Eval Reference) | [`Q8_0.gguf`](./Qwen3.8-27B-RP-Uncensored-Abliterated-Q8_0.gguf) · Ollama `:Q8_0` |
| **`mmproj-F16`**  | `0.86 GiB` | Multimodal Vision Projector | [`mmproj-F16.gguf`](./Qwen3.8-27B-RP-Uncensored-Abliterated-mmproj-F16.gguf) |

---

## Evaluation Scope & Transparency

All full 1,559 blind uncensored and 3,196 academic/agentic metrics above were measured on the `Q8_0` audit export of [`master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated`](https://huggingface.co/master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated); independent per-quant full-split re-runs below `Q8_0` are not separately claimed.

---

## Disclaimer

This open-weight release removes default refusal behavior for unrestricted local research, evaluation, and creative workflows. We do not endorse or assist unlawful or harmful activity. Users assume full legal and ethical responsibility for all prompts and outputs generated with these weights.

---

## Evaluation Scope & Community

- **Verification Artifacts**: Full structured metrics live in [`eval_artifacts/full_benchmarks/eval_audit.json`](./eval_artifacts/full_benchmarks/eval_audit.json) and [`.eval_results/`](https://huggingface.co/master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated-GGUF/tree/main/.eval_results), with binary file integrity signed in [`SHA256SUMS.txt`](./SHA256SUMS.txt).
- **Open Formal-Verification Research**: SpecTr-GBV ([`10.5281/zenodo.24999008`](https://doi.org/10.5281/zenodo.24999008)) & VeriRoute-SQ8 ([`10.5281/zenodo.24999009`](https://doi.org/10.5281/zenodo.24999009)).
- **Community & Local Setup Support (QQ Group)**: `1104844461`.
