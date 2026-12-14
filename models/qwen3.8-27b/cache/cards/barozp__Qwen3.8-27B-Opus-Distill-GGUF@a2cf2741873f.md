---
license: apache-2.0
base_model:
- barozp/Qwen3.8-27B-Opus-Distill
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

# Qwen3.8-27B-Opus-Distill-GGUF

GGUF quantizations (BF16 down to IQ1_M) of **[barozp/Qwen3.8-27B-Opus-Distill](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill)** — Qwen3.8-27B fine-tuned on Claude Opus reasoning traces — for llama.cpp, with the vision tower as a separate `mmproj` file. Files range from 7.87 GB to 54.66 GB; the quality of the quantized files against the BF16 source was not measured. This is v1; [v2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-GGUF) fixes a reasoning-loop bug found in this version.

Sibling formats:
- v1 BF16 safetensors: [barozp/Qwen3.8-27B-Opus-Distill](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill)
- v2 GGUF (recommended): [barozp/Qwen3.8-27B-Opus-Distill-v2-GGUF](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-GGUF)

## Pick a file

| File | Size | Bits per weight | Note |
|---|---:|---:|---|
| [Qwen3.8-27B-Opus-Distill-BF16.gguf](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-GGUF/blob/main/Qwen3.8-27B-Opus-Distill-BF16.gguf) | 54.66 GB | 16.0 | reference and re-quantization source |
| [Qwen3.8-27B-Opus-Distill-Q8_0.gguf](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-GGUF/blob/main/Qwen3.8-27B-Opus-Distill-Q8_0.gguf) | 29.05 GB | 8.5 |  |
| [Qwen3.8-27B-Opus-Distill-Q6_K.gguf](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-GGUF/blob/main/Qwen3.8-27B-Opus-Distill-Q6_K.gguf) | 22.43 GB | 6.6 |  |
| [Qwen3.8-27B-Opus-Distill-Q5_K_M.gguf](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-GGUF/blob/main/Qwen3.8-27B-Opus-Distill-Q5_K_M.gguf) | 19.54 GB | 5.7 |  |
| [Qwen3.8-27B-Opus-Distill-Q4_K_M.gguf](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-GGUF/blob/main/Qwen3.8-27B-Opus-Distill-Q4_K_M.gguf) | 16.81 GB | 4.9 |  |
| [Qwen3.8-27B-Opus-Distill-Q3_K_M.gguf](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-GGUF/blob/main/Qwen3.8-27B-Opus-Distill-Q3_K_M.gguf) | 13.50 GB | 4.0 |  |
| [Qwen3.8-27B-Opus-Distill-IQ3_XXS.gguf](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-GGUF/blob/main/Qwen3.8-27B-Opus-Distill-IQ3_XXS.gguf) | 11.43 GB | 3.3 | imatrix |
| [Qwen3.8-27B-Opus-Distill-IQ2_XXS.gguf](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-GGUF/blob/main/Qwen3.8-27B-Opus-Distill-IQ2_XXS.gguf) | 8.67 GB | 2.5 | imatrix |
| [Qwen3.8-27B-Opus-Distill-IQ1_M.gguf](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-GGUF/blob/main/Qwen3.8-27B-Opus-Distill-IQ1_M.gguf) | 7.87 GB | 2.3 | imatrix; MTP block kept at q4_K |
| [Qwen3.8-27B-Opus-Distill-mmproj-f16.gguf](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-GGUF/blob/main/Qwen3.8-27B-Opus-Distill-mmproj-f16.gguf) | 0.93 GB | 16.0 | vision tower, optional |

Sizes are as listed on the Hub. Memory fit and quality against the source were not measured for any file; pick by size and leave room for the KV cache.

## Why this release exists

- llama.cpp builds of the v1 fine-tune, with the MTP layer kept in the file (`blk.64`, `nextn.*`) and the vision tower in `mmproj`.
- The IQ quants use an importance matrix computed on the model's own training data (512 samples from `barozp/opus-reasoning-distill-train`).
- Every quant was made directly from the BF16 GGUF, not from another quant.

## Quality

The quantized files were not compared with the BF16 source (no KL divergence or perplexity per file). The numbers below are for the **source model in BF16, not these files**. `lm-evaluation-harness`, 0-shot, loglikelihood (multiple choice), chat template off, `--limit 500` per task. Base and distill ran with the same harness and settings, so the delta column is the comparison that matters; absolute values are not comparable with numbers from other harnesses.

| Task | Metric | Base | v1 | Delta |
|---|---|---:|---:|---:|
| wikitext | word perplexity (lower is better) | 8.434 | 8.344 | −0.09 |
| mmlu | acc | 0.849 | 0.849 | −0.001 |
| hellaswag | acc_norm | 0.742 | 0.740 | −0.002 |
| arc_challenge | acc_norm | 0.588 | 0.630 | +0.042 |
| gpqa_diamond | acc_norm | 0.232 | 0.495 | +0.263 |

GPQA-Diamond here is scored by loglikelihood with thinking off, so the base model scores near chance (25%). Do not compare these values with Qwen's published GPQA score, which was measured with thinking on and a different harness. ARC-Challenge is close to saturated for current models; at 500 samples, deltas of about ±0.01 on HellaSwag and ARC are within noise.

## Against alternatives at the same size

No other GGUF build of `barozp/Qwen3.8-27B-Opus-Distill` was found on the Hub on 14 December 2026 (search by name and by `base_model`). These files were not compared with GGUF builds of other Qwen3.8-27B fine-tunes.

## How it was made

| Part | Format |
|---|---|
| Q8_0 to Q3_K_M | plain `llama-quantize` from the BF16 GGUF, no imatrix |
| IQ3_XXS, IQ2_XXS, IQ1_M | `llama-quantize --imatrix imatrix.dat` from the BF16 GGUF |
| MTP block (`blk.64`, `nextn.*`) in the IQ quants | no imatrix data (the block is not used in a normal forward pass), so `llama-quantize` falls back to `q4_K`; this is why IQ1_M is 2.3 bits per weight rather than about 1.8 |
| Vision tower | separate `mmproj-f16.gguf` |

- **Source:** [barozp/Qwen3.8-27B-Opus-Distill](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill), converted with llama.cpp `convert_hf_to_gguf.py` from the multimodal config (nested `text_config` + `vision_config`)
- **Importance matrix:** `imatrix.dat` in this repo, 512 samples from [barozp/opus-reasoning-distill-train](https://huggingface.co/datasets/barozp/opus-reasoning-distill-train), context 512; used only for calibration. It applies to any GGUF of this architecture, including the base model:

```bash
llama-quantize --imatrix imatrix.dat model-BF16.gguf model-IQ4_XS.gguf IQ4_XS
```

- **Tooling and environment:** llama.cpp (version not recorded)

## Quick start

Build llama.cpp, then download one quant (and the `mmproj` file for images):

```bash
# text-only chat
llama-cli -m Qwen3.8-27B-Opus-Distill-Q4_K_M.gguf -no-cnv

# OpenAI-compatible server with image input
llama-server -m Qwen3.8-27B-Opus-Distill-Q4_K_M.gguf --mmproj Qwen3.8-27B-Opus-Distill-mmproj-f16.gguf

# with the model's own MTP head as the draft (speed not measured)
llama-cli -m Qwen3.8-27B-Opus-Distill-Q4_K_M.gguf -no-cnv --spec-type draft-mtp -fa on
```

Thinking is on by default, as in the base model; the chat template is embedded in each GGUF. How thinking is switched off depends on the front end.

## Where it runs

From our test records (tests run in August 2026; records reviewed on 14 December 2026).

| Runtime | Loads this repo | Notes |
|---|---|---|
| llama.cpp | not tested | the files were made with llama.cpp's `convert_hf_to_gguf.py` and `llama-quantize`; no load or generation test of the published files is recorded |
| LM Studio, Ollama | not tested | |

## Vision

The vision tower is in `Qwen3.8-27B-Opus-Distill-mmproj-f16.gguf` (0.93 GB). Load it with `--mmproj` next to any quant for image input; text-only use does not need it. Image quality with the quantized files was not measured.

## Limitations

- **Known issues:**
  - **Reasoning loop under stacked format constraints (fixed in [v2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2)).** Reported by [zxbc2023](https://huggingface.co/zxbc2023) in [discussion #1](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill/discussions/1). Combining `"no prose"` with a second output-format constraint (for example `"no markdown"` or `"no comments"`) can send this model into a self-verification loop that uses the whole token budget with no visible output; deterministic at temperature 0. Cause: part of the v1 training data was reconstructed rather than original Opus traces (see the v2 card). Workaround on v1: avoid combining `"no prose"` with another format constraint, or raise the token budget to at least 4096 for constrained code tasks.
- **Not measured:** quality of each quantized file against the BF16 source; memory use and fit; speed, with or without MTP speculative decoding; image input with quantized files; quality with thinking on; languages other than English; long context; tool calling.
- **Source benchmarks:** the table above is the BF16 source model at 500 samples per task.

## About the source model

- **Base:** [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) — dense 27B vision-language model, 64 layers (16 × (3 × Gated DeltaNet + FFN, then 1 × gated attention + FFN)), native multi-token-prediction (MTP) head, 262,144-token native context, Apache 2.0
- **Post-training:** LoRA fine-tune on 14,250 Claude Opus reasoning traces by barozp (r=64, 1 epoch, merged; validation loss 0.4647); vision tower and MTP head unchanged. Details on the [source card](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill).

## Source chain

[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) → [barozp/Qwen3.8-27B-Opus-Distill](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill) (LoRA fine-tune, merged) → **this repo** (GGUF quantization)

Related repos:
- [barozp/Qwen3.8-27B-Opus-Distill](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill) — v1, BF16 safetensors (transformers)
- [barozp/Qwen3.8-27B-Opus-Distill-v2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2) — v2, retrained on rebuilt data; fixes the reasoning loop
- [barozp/Qwen3.8-27B-Opus-Distill-v2-GGUF](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-GGUF) — v2, GGUF
- [Qwen3.8-27B-Opus-Distill collection](https://huggingface.co/collections/barozp/qwen38-27b-opus-distill-6a7c1c8f0579a3e565643d77)

## Credits and license

- Base model: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), Apache 2.0
- Training data: [barozp/opus-reasoning-distill-train](https://huggingface.co/datasets/barozp/opus-reasoning-distill-train) (Apache 2.0), pooled from [Roman1111111/claude-opus-4.6-10000x](https://huggingface.co/datasets/Roman1111111/claude-opus-4.6-10000x) (MIT), [nohurry/Opus-4.6-Reasoning-3000x-filtered](https://huggingface.co/datasets/nohurry/Opus-4.6-Reasoning-3000x-filtered) (Apache 2.0), [Jackrong/Qwen3.5-reasoning-700x](https://huggingface.co/datasets/Jackrong/Qwen3.5-reasoning-700x) (Apache 2.0) and [lordx64/reasoning-distill-opus-4-7-max-sft](https://huggingface.co/datasets/lordx64/reasoning-distill-opus-4-7-max-sft) (Apache 2.0; its source card says the content is subject to Anthropic's usage policies). The reconstructed traces found in the later review come from Jackrong's `TraceInversion` datasets (the ones on the Hub are Apache 2.0). The traces are outputs of Anthropic's Claude models (Opus 4.6/4.7; the dataset card also lists manual Claude Fable 5 traces).
- Bug report: [zxbc2023](https://huggingface.co/zxbc2023)
- Importance matrix data: [barozp/opus-reasoning-distill-train](https://huggingface.co/datasets/barozp/opus-reasoning-distill-train) (Apache 2.0); used only for calibration.
- Conversion and quantization: [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT)
- License: Apache 2.0, inherited from [barozp/Qwen3.8-27B-Opus-Distill](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill) and [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).
