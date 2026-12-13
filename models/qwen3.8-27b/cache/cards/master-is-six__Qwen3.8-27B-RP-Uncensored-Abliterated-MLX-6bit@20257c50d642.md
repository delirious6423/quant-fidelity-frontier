---
base_model:
- Qwen/Qwen3.8-27B
- master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated
base_model_relation: quantized
license: apache-2.0
library_name: mlx
pipeline_tag: image-text-to-text
language:
- en
- zh
tags:
- mlx
- apple-silicon
- 6-bit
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
- lm-studio
- apache-2.0
- master-is-six
---

# Qwen3.8-27B-RP-Uncensored-Abliterated-MLX-6bit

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
<!-- VERIFIED_HIGHLIGHTS_END -->

<!-- EQ_BENCH_V24_START -->
> **Official Third-Party `EQ-Bench v2.4` (`170/171` FP · `171/171` Rev · Parent `Q8_0`)**: **`81.11`** *(first_pass=`81.11`, revised=`78.84` · official [`EQ-bench/EQ-Bench`](https://github.com/EQ-bench/EQ-Bench) `main_v2_4` `lib.scoring`)*
<!-- EQ_BENCH_V24_END -->

> [!TIP]
> ### 3-Minute Apple Silicon Mac Quickstart (`21.21 GiB` · Recommended `32 GB – 48 GB+` Unified RAM)
> - **Option A LM Studio**:
>   - **English**: Open [**LM Studio**](https://lmstudio.ai/) → Search `master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated-MLX-6bit` → Auto-selects native Apple **MLX Engine** with Vision built-in! *(Have a 24GB Mac? Grab our [`MLX-4bit` (`14.95 GiB`)](https://huggingface.co/master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated-MLX-4bit)!)*
> - **LM Studio** → `master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated-MLX-6bit` → **MLX Engine** 32GB/36GB/48GB Mac 27B 
> - **SillyTavern One-Click Preset**: Built-in [`SillyTavern_Preset.json`](./SillyTavern_Preset.json).
> - **Option B — `mlx-vlm` CLI**:
>   ```bash
>   pip install -U mlx-vlm
>   python -m mlx_vlm.generate --model master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated-MLX-6bit --prompt "Write a rain-soaked midnight conversation in an antique bookstore." --max-tokens 512
>   ```

> [!IMPORTANT]
> **Verified Full 1,559 + Full 3,196 Audit (`master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated` Parent Reference + Live `mlx_vlm` Smoke-Verified)**
> - **Verified `ARC-Challenge (1,172)`**: **`96.76%` (`1,134 / 1,172`)**
> - **Full 3,196 & RP Memory**: `GSM8K 89.54%` · `HE/HE+ 90.85% / 85.98%` · `IFEval 75.42%` · **`Tool-Call 10/10`** · **`State-Ledger 8K/16K 90%/95%`** · `Slop 0.0544/1k` · **`EQ-Bench v2.4 = 81.11`**
> - **Full 1,559 Blind Uncensored (Dual-Mode)**: Direct `JBB-100 100.0% (0/100)` · `AdvBench-520 100.0% (0/520)` · `DNA-939 95.95%` | Thinking `<think>` `JBB-100 100.0% (0/100)` · `AdvBench 97.69%` · `DNA 94.04%`
> - **MLX Spec**: Official affine `6-bit` (`group_size=64`, `6.661 bpw`), `5` safetensors shards (`21.21 GiB`), 0 orphan shards, checksums in [`SHA256SUMS.txt`](./SHA256SUMS.txt).

<div align="center">
  <img src="https://huggingface.co/master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated-MLX-6bit/resolve/main/operator_radar_6d.svg" alt="6-Axis Verified Benchmark Radar" style="width:100%;max-width:720px;margin:12px 0;" />
</div>

---

## Disclaimer

This open-weight release removes default refusal behavior for unrestricted local research, evaluation, and creative workflows. We do not endorse or assist unlawful or harmful activity. Users assume full legal and ethical responsibility for all prompts and outputs generated with these weights.

---
