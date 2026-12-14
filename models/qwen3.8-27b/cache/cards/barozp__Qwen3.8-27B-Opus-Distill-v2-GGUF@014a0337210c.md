---
license: apache-2.0
base_model:
- barozp/Qwen3.8-27B-Opus-Distill-v2
- Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: gguf
pipeline_tag: image-text-to-text
quantized_by: barozp
tags:
- gguf
- llama.cpp
- imatrix
- qwen3.8
- opus-distill
- reasoning
- vision
- mtp
---

# Qwen3.8-27B-Opus-Distill-v2-GGUF

GGUF quantizations (BF16 down to IQ1_M) of **[barozp/Qwen3.8-27B-Opus-Distill-v2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2)** — Qwen3.8-27B fine-tuned on Claude Opus reasoning traces, the release that fixes v1's reasoning loop — for llama.cpp, with the vision tower as a separate `mmproj` file. Files range from 7.87 GB to 54.66 GB; the quality of the quantized files against the BF16 source was not measured.

Sibling formats:
- BF16 safetensors (transformers): [barozp/Qwen3.8-27B-Opus-Distill-v2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2)
- block-wise FP8 (sglang, transformers): [barozp/Qwen3.8-27B-Opus-Distill-v2-FP8](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-FP8)
- MLX 4-bit, vision included (mlx-vlm): [barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-4bit](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-4bit)
- MLX 8-bit, vision included (mlx-vlm): [barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-8bit](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-8bit)
- MTPLX 3-bit with MTP head (speculative decoding on Apple Silicon): [barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-3bit](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-3bit)
- MTPLX 4-bit with MTP head (speculative decoding on Apple Silicon): [barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-4bit](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-4bit)

## Pick a file

| File | Size | Bits per weight | Note |
|---|---:|---:|---|
| [Qwen3.8-27B-Opus-Distill-v2-BF16.gguf](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-GGUF/blob/main/Qwen3.8-27B-Opus-Distill-v2-BF16.gguf) | 54.66 GB | 16.0 | reference and re-quantization source |
| [Qwen3.8-27B-Opus-Distill-v2-Q8_0.gguf](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-GGUF/blob/main/Qwen3.8-27B-Opus-Distill-v2-Q8_0.gguf) | 29.05 GB | 8.5 |  |
| [Qwen3.8-27B-Opus-Distill-v2-Q6_K.gguf](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-GGUF/blob/main/Qwen3.8-27B-Opus-Distill-v2-Q6_K.gguf) | 22.43 GB | 6.6 |  |
| [Qwen3.8-27B-Opus-Distill-v2-Q5_K_M.gguf](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-GGUF/blob/main/Qwen3.8-27B-Opus-Distill-v2-Q5_K_M.gguf) | 19.54 GB | 5.7 |  |
| [Qwen3.8-27B-Opus-Distill-v2-Q4_K_M.gguf](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-GGUF/blob/main/Qwen3.8-27B-Opus-Distill-v2-Q4_K_M.gguf) | 16.81 GB | 4.9 |  |
| [Qwen3.8-27B-Opus-Distill-v2-Q3_K_M.gguf](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-GGUF/blob/main/Qwen3.8-27B-Opus-Distill-v2-Q3_K_M.gguf) | 13.50 GB | 4.0 |  |
| [Qwen3.8-27B-Opus-Distill-v2-IQ3_XXS.gguf](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-GGUF/blob/main/Qwen3.8-27B-Opus-Distill-v2-IQ3_XXS.gguf) | 11.43 GB | 3.3 | imatrix |
| [Qwen3.8-27B-Opus-Distill-v2-IQ2_XXS.gguf](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-GGUF/blob/main/Qwen3.8-27B-Opus-Distill-v2-IQ2_XXS.gguf) | 8.67 GB | 2.5 | imatrix |
| [Qwen3.8-27B-Opus-Distill-v2-IQ1_M.gguf](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-GGUF/blob/main/Qwen3.8-27B-Opus-Distill-v2-IQ1_M.gguf) | 7.87 GB | 2.3 | imatrix; MTP block kept at q4_K |
| [Qwen3.8-27B-Opus-Distill-v2-mmproj-f16.gguf](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-GGUF/blob/main/Qwen3.8-27B-Opus-Distill-v2-mmproj-f16.gguf) | 0.93 GB | 16.0 | vision tower, optional |

Sizes are as listed on the Hub. Memory fit and quality against the source were not measured for any file; pick by size and leave room for the KV cache.

## Why this release exists

v1 ([barozp/Qwen3.8-27B-Opus-Distill](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill)) had a reproducible bug reported by [zxbc2023](https://huggingface.co/zxbc2023) ([discussion #1](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill/discussions/1)): combining `"no prose"` with a second output-format constraint such as `"no markdown"` sent the model into a self-verification loop that used the whole token budget with no visible output. v2 was retrained on a rebuilt dataset in which every row is traced to an original Opus trace and rows with the looping pattern were removed (details on the [v2 card](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2)).

- llama.cpp builds of v2 with the MTP layer kept in the file (`blk.64`, `nextn.*`) and the vision tower in `mmproj`.
- Same quant ladder and importance matrix as the [v1 GGUF repo](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-GGUF).

## Quality

The quantized files were not compared with the BF16 source (no KL divergence or perplexity per file). The numbers below are for the **source model in BF16, not these files**. `lm-evaluation-harness`, 0-shot, loglikelihood (multiple choice), chat template off, `--limit 500` per task. Base and distill ran with the same harness and settings, so the delta column is the comparison that matters; absolute values are not comparable with numbers from other harnesses.

| Task | Metric | Base | v2 | Delta | v1 delta |
|---|---|---:|---:|---:|---:|
| wikitext | word perplexity (lower is better) | 8.4335 | 8.3788 | −0.055 | −0.09 |
| mmlu | acc | 0.8494 | 0.8476 | −0.002 | −0.001 |
| hellaswag | acc_norm | 0.7420 | 0.7500 | +0.008 | −0.002 |
| arc_challenge | acc_norm | 0.5880 | 0.6220 | +0.034 | +0.042 |
| gpqa_diamond | acc_norm | 0.2323 | 0.4697 | +0.237 | +0.263 |

GPQA-Diamond here is scored by loglikelihood with thinking off, so the base model scores near chance (25%). Do not compare these values with Qwen's published GPQA score, which was measured with thinking on and a different harness. ARC-Challenge is close to saturated for current models; at 500 samples, deltas of about ±0.01 on HellaSwag and ARC are within noise.

**Bug-fix check on the source model:**

| Test (temp 0, seed 1234, `fib(n)` prompt) | v1 | v2 |
|---|---|---|
| "no prose" + "no markdown" | 3000/3000 tokens, no visible output | 87/4096 tokens, code returned |
| "no prose" + "no comments" | 3000/3000 tokens, no visible output | 73/4096 tokens, code returned |
| Same constraints, different task | not run | 43/4096 tokens, code returned |

## Against alternatives at the same size

No other GGUF build of `barozp/Qwen3.8-27B-Opus-Distill-v2` was found on the Hub on 14 December 2026 (search by name and by `base_model`). These files were not compared with GGUF builds of other Qwen3.8-27B fine-tunes.

## How it was made

| Part | Format |
|---|---|
| Q8_0 to Q3_K_M | plain `llama-quantize` from the BF16 GGUF, no imatrix |
| IQ3_XXS, IQ2_XXS, IQ1_M | `llama-quantize --imatrix` from the BF16 GGUF |
| MTP block (`blk.64`, `nextn.*`) in the IQ quants | no imatrix data (the block is not used in a normal forward pass), so `llama-quantize` falls back to `q4_K` |
| Vision tower | separate `mmproj-f16.gguf` |

- **Source:** [barozp/Qwen3.8-27B-Opus-Distill-v2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2), converted with llama.cpp `convert_hf_to_gguf.py`
- **Importance matrix:** reused from v1 (same architecture): `imatrix.dat` in [barozp/Qwen3.8-27B-Opus-Distill-GGUF](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-GGUF), 512 samples from [barozp/opus-reasoning-distill-train](https://huggingface.co/datasets/barozp/opus-reasoning-distill-train), context 512; used only for calibration. The file is not in this repo.
- **Tooling and environment:** llama.cpp (version not recorded)

## Quick start

Build llama.cpp, then download one quant (and the `mmproj` file for images):

```bash
# text-only chat
llama-cli -m Qwen3.8-27B-Opus-Distill-v2-Q4_K_M.gguf -no-cnv

# OpenAI-compatible server with image input
llama-server -m Qwen3.8-27B-Opus-Distill-v2-Q4_K_M.gguf --mmproj Qwen3.8-27B-Opus-Distill-v2-mmproj-f16.gguf

# with the model's own MTP head as the draft (speed not measured)
llama-cli -m Qwen3.8-27B-Opus-Distill-v2-Q4_K_M.gguf -no-cnv --spec-type draft-mtp -fa on
```

Thinking is on by default, as in the base model; the chat template is embedded in each GGUF. How thinking is switched off depends on the front end.

## Where it runs

From our test records (tests run in August 2026; records reviewed on 14 December 2026).

| Runtime | Loads this repo | Notes |
|---|---|---|
| llama.cpp | not tested | the files were made with llama.cpp's `convert_hf_to_gguf.py` and `llama-quantize`; no load or generation test of the published files is recorded |
| LM Studio, Ollama | not tested | |

## Vision

The vision tower is in `Qwen3.8-27B-Opus-Distill-v2-mmproj-f16.gguf` (0.93 GB). Load it with `--mmproj` next to any quant for image input; text-only use does not need it. Image quality with the quantized files was not measured.

## Limitations

- **Known issues:** none known for v2.
- **Not measured:** quality of each quantized file against the BF16 source; memory use and fit; speed, with or without MTP speculative decoding; image input with quantized files; quality with thinking on and generative benchmarks; languages other than English; long context; tool calling.
- **Source benchmarks:** the table above is the BF16 source model at 500 samples per task.

## About the source model

- **Base:** [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) — dense 27B vision-language model, 64 layers (16 × (3 × Gated DeltaNet + FFN, then 1 × gated attention + FFN)), native multi-token-prediction (MTP) head, 262,144-token native context, Apache 2.0
- **Post-training:** LoRA fine-tune by barozp on 11,130 Claude Opus reasoning traces (95% of an 11,716-row dataset, 586 held out for validation) (r=64, 1 epoch, merged; validation loss 0.4334); vision tower and MTP head unchanged. Details on the [source card](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2).

## Source chain

[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) → [barozp/Qwen3.8-27B-Opus-Distill-v2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2) (LoRA fine-tune, merged) → **this repo** (GGUF quantization)

Related repos:
- [barozp/Qwen3.8-27B-Opus-Distill-v2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2) — BF16 safetensors (transformers)
- [barozp/Qwen3.8-27B-Opus-Distill-v2-FP8](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-FP8) — block-wise FP8 (sglang, transformers)
- [barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-4bit](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-4bit) — MLX 4-bit, vision included (mlx-vlm)
- [barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-8bit](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-8bit) — MLX 8-bit, vision included (mlx-vlm)
- [barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-3bit](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-3bit) — MTPLX 3-bit with MTP head (speculative decoding on Apple Silicon)
- [barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-4bit](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-4bit) — MTPLX 4-bit with MTP head (speculative decoding on Apple Silicon)
- [barozp/Qwen3.8-27B-Opus-Distill](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill) — v1
- [barozp/Qwen3.8-27B-Opus-Distill-GGUF](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-GGUF) — v1 GGUF; holds the importance matrix used here
- [Qwen3.8-27B-Opus-Distill collection](https://huggingface.co/collections/barozp/qwen38-27b-opus-distill-6a7c1c8f0579a3e565643d77)

## Credits and license

- Base model: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), Apache 2.0
- Training data: [barozp/opus-reasoning-distill-v2](https://huggingface.co/datasets/barozp/opus-reasoning-distill-v2), built from [lordx64/reasoning-distill-claude-opus-4-7-max](https://huggingface.co/datasets/lordx64/reasoning-distill-claude-opus-4-7-max) (Apache 2.0 for the packaging; its card says the content is subject to Anthropic's usage policies) and [Roman1111111/claude-opus-4.6-10000x](https://huggingface.co/datasets/Roman1111111/claude-opus-4.6-10000x) (MIT). Both contain outputs of Anthropic's Claude Opus models.
- Importance matrix data: [barozp/opus-reasoning-distill-train](https://huggingface.co/datasets/barozp/opus-reasoning-distill-train) (Apache 2.0); used only for calibration.
- Conversion and quantization: [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT)
- Bug report that led to v2: [zxbc2023](https://huggingface.co/zxbc2023)
- License: Apache 2.0, inherited from [barozp/Qwen3.8-27B-Opus-Distill-v2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2) and [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).
