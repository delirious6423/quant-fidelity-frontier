---
license: apache-2.0
base_model:
- barozp/Qwen3.8-27B-Opus-Distill-v2
- Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: mlx
pipeline_tag: image-text-to-text
quantized_by: barozp
tags:
- mtplx
- mlx
- 4-bit
- qwen3.8
- opus-distill
- reasoning
- mtp
- speculative-decoding
- vision
---

# Qwen3.8-27B-Opus-Distill-v2-MTPLX-4bit

MTPLX 4-bit pack of **[barozp/Qwen3.8-27B-Opus-Distill-v2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2)** — the Opus reasoning fine-tune of Qwen3.8-27B (v2) — for speculative decoding on Apple Silicon with [MTPLX](https://github.com/youssofal/MTPLX): 4-bit trunk plus the model's own MTP head in BF16. The repo is 16.92 GB; on a 24 GB M5 Pro, depth 3 generated 41.6 tok/s against 17.4 tok/s without drafting (2.39×, one prompt, 512 tokens). Quality against the BF16 source was not measured.

Sibling formats:
- BF16 safetensors (transformers): [barozp/Qwen3.8-27B-Opus-Distill-v2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2)
- GGUF, BF16 to IQ1_M, with vision `mmproj` (llama.cpp): [barozp/Qwen3.8-27B-Opus-Distill-v2-GGUF](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-GGUF)
- block-wise FP8 (sglang, transformers): [barozp/Qwen3.8-27B-Opus-Distill-v2-FP8](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-FP8)
- MLX 4-bit, vision included (mlx-vlm): [barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-4bit](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-4bit)
- MLX 8-bit, vision included (mlx-vlm): [barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-8bit](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-8bit)
- MTPLX 3-bit with MTP head (speculative decoding on Apple Silicon): [barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-3bit](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-3bit)

## Why this release exists

- An MTPLX pack of [barozp/Qwen3.8-27B-Opus-Distill-v2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2): the trunk quantized to 4 bits and the model's own MTP head (unchanged from the base model) kept in BF16, so MTPLX can draft and verify tokens in one MLX process.
- Built and verified on a 24 GB Apple M5 Pro; speedups and draft acceptance are in "Speed" below.
- Converted from the BF16 safetensors, not from a GGUF quant. The vision tower is included as a separate BF16 file; image input through MTPLX was not tested.

## Quality

This pack was not compared with its BF16 source (no KL divergence or perplexity). In the speed run below, MTPLX's `forge verify` marked every depth as passing its output check. That check is syntactic, on one code prompt (for example balanced delimiters, which came back inconclusive at every depth because the output hit the 512-token cap); it is not a measure of fidelity to the source. The numbers below are for the **source model in BF16, not this repo**. `lm-evaluation-harness`, 0-shot, loglikelihood (multiple choice), chat template off, `--limit 500` per task. Base and distill ran with the same harness and settings, so the delta column is the comparison that matters; absolute values are not comparable with numbers from other harnesses.

| Task | Metric | Base | v2 | Delta | v1 delta |
|---|---|---:|---:|---:|---:|
| wikitext | word perplexity (lower is better) | 8.4335 | 8.3788 | −0.055 | −0.09 |
| mmlu | acc | 0.8494 | 0.8476 | −0.002 | −0.001 |
| hellaswag | acc_norm | 0.7420 | 0.7500 | +0.008 | −0.002 |
| arc_challenge | acc_norm | 0.5880 | 0.6220 | +0.034 | +0.042 |
| gpqa_diamond | acc_norm | 0.2323 | 0.4697 | +0.237 | +0.263 |

GPQA-Diamond here is scored by loglikelihood with thinking off, so the base model scores near chance (25%). Do not compare these values with Qwen's published GPQA score, which was measured with thinking on and a different harness. ARC-Challenge is close to saturated for current models; at 500 samples, deltas of about ±0.01 on HellaSwag and ARC are within noise.

## Against alternatives at the same size

No other MTPLX build of `barozp/Qwen3.8-27B-Opus-Distill-v2` was found on the Hub on 14 December 2026. Our [MLX 4-bit](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-4bit) (no MTP head) and the third-party [caslca/Qwen3.8-27B-Opus-Distill-v2-mlx-uniform-4bit](https://huggingface.co/caslca/Qwen3.8-27B-Opus-Distill-v2-mlx-uniform-4bit) were not compared with this repo on speed or quality.

## Speed

Apple M5 Pro (18-core CPU, 20-core GPU, 24 GB unified memory), macOS 27.0; `mtplx forge verify` from MTPLX 2.9.1. One prompt from MTPLX's `long-code-uncapped` suite, up to 512 new tokens, temperature 1.0, top-p 0.95, top-k 20, thinking off, seed 0, fans set to maximum with thermalforge. Depth is the number of tokens the MTP head drafts per step; acceptance is the share of drafted tokens kept at each draft position.

| Depth | Generation tok/s | vs depth 0 | Acceptance by draft position | Quality check |
|---|---:|---:|---|---|
| 0 (no drafting) | 17.4 | 1.00× | — | pass |
| 1 | 29.0 | 1.67× | 95.2% | pass |
| 2 | 38.1 | 2.18× | 89.4% / 76.7% | pass |
| **3** | **41.6** | **2.39×** | **85.4% / 67.2% / 55.4%** | pass |

MTPLX verdict: `mtp_depth_wins`, recommended depth 3; no depth rejected (`quality_rejected=[]`). Artifact `sha256:06854b44…`. A single prompt with sampling at temperature 1.0 is a small sample; other prompts and thinking-on output will give different numbers.

## How it was made

| Part | Format |
|---|---|
| Trunk (language model linear layers) | 4-bit affine, group 64 |
| MTP head (`mtp.safetensors`, 0.85 GB) | BF16 (`mtp_policy=keep_bf16`) |
| Vision tower (`model-vision.safetensors`, 0.92 GB, 333 tensors) | BF16 |

- **Source:** [barozp/Qwen3.8-27B-Opus-Distill-v2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2), BF16 (revision not recorded)
- **Method:** `mtplx forge build` with recipe `body_bits=4`, `body_group_size=64`, `body_mode=affine`, `mtp_policy=keep_bf16`; MTP contract `base_hidden_variant=post_norm`, `hidden_variant=post_norm`, `concat_order=embedding_hidden`, `mtp_position_mode=local`
- **Tooling:** MTPLX 2.9.1 (`forge build`, `forge verify`, `forge publish`); `mtplx_runtime.json` in this repo records the build
- **Environment:** Apple M5 Pro (18-core CPU, 20-core GPU, 24 GB), macOS 27.0, 2026-08-24 14:12 (UTC+3)
- **Calibration data:** none beyond MTPLX's built-in contract probe

## Quick start

```bash
# install (macOS on Apple Silicon only); this card was tested with MTPLX 2.9.1
pip install -U mtplx

# one completion; pass the depth explicitly, the CLI does not read the tuned value
mtplx run --model barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-4bit --depth 3 --max-tokens 512 \
  "Explain the Monty Hall problem briefly."

# OpenAI-compatible local server
mtplx serve --model barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-4bit --depth 3 --port 8080
```

The sampling defaults stored in `mtplx_runtime.json` are temperature 0.6, top-p 0.95, top-k 20, profile `sustained`; the speed run above used temperature 1.0.

## Where it runs

From our test records (tests run in August 2026; records reviewed on 14 December 2026).

| Runtime | Loads this repo | Notes |
|---|---|---|
| MTPLX 2.9.1 | yes | Apple M5 Pro, 24 GB; every number on this card |
| later MTPLX releases | not tested | |
| mlx-lm, mlx-vlm, LM Studio, oMLX | not tested | the MTPLX layout keeps the MTP head and vision tower in separate files |

## Limitations

- **Known issues:**
  - An earlier build with a 2,048-token verify budget had every MTP depth rejected by MTPLX's quality check (attributed to long-output drift, not confirmed); the published build uses the same recipe with a 512-token verify budget, where every depth passed. In the first 512-token run, depth 1 ran out of Metal memory on the 24 GB Mac; it completed after closing other memory-heavy apps.
- **Not measured:** quality against the BF16 source; peak memory; image input through MTPLX; speed on other prompts, with thinking on, or on other Macs; languages other than English; long context; tool calling.
- MTPLX runs only on macOS with Apple Silicon.

## About the source model

- **Base:** [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) — dense 27B vision-language model, 64 layers (16 × (3 × Gated DeltaNet + FFN, then 1 × gated attention + FFN)), native multi-token-prediction (MTP) head, 262,144-token native context, Apache 2.0
- **Post-training:** LoRA fine-tune by barozp on 11,130 Claude Opus reasoning traces (95% of an 11,716-row dataset, 586 held out for validation) (r=64, 1 epoch, merged; validation loss 0.4334); vision tower and MTP head unchanged. Details on the [source card](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2).

## Source chain

[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) → [barozp/Qwen3.8-27B-Opus-Distill-v2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2) (LoRA fine-tune, merged) → **this repo** (MTPLX 4-bit trunk + BF16 MTP head)

Related repos:
- [barozp/Qwen3.8-27B-Opus-Distill-v2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2) — BF16 safetensors (transformers)
- [barozp/Qwen3.8-27B-Opus-Distill-v2-GGUF](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-GGUF) — GGUF, BF16 to IQ1_M, with vision `mmproj` (llama.cpp)
- [barozp/Qwen3.8-27B-Opus-Distill-v2-FP8](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-FP8) — block-wise FP8 (sglang, transformers)
- [barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-4bit](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-4bit) — MLX 4-bit, vision included (mlx-vlm)
- [barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-8bit](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-8bit) — MLX 8-bit, vision included (mlx-vlm)
- [barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-3bit](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-3bit) — MTPLX 3-bit with MTP head (speculative decoding on Apple Silicon)
- [Qwen3.8-27B-Opus-Distill collection](https://huggingface.co/collections/barozp/qwen38-27b-opus-distill-6a7c1c8f0579a3e565643d77)

## Credits and license

- Base model: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), Apache 2.0
- Training data: [barozp/opus-reasoning-distill-v2](https://huggingface.co/datasets/barozp/opus-reasoning-distill-v2), built from [lordx64/reasoning-distill-claude-opus-4-7-max](https://huggingface.co/datasets/lordx64/reasoning-distill-claude-opus-4-7-max) (Apache 2.0 for the packaging; its card says the content is subject to Anthropic's usage policies) and [Roman1111111/claude-opus-4.6-10000x](https://huggingface.co/datasets/Roman1111111/claude-opus-4.6-10000x) (MIT). Both contain outputs of Anthropic's Claude Opus models.
- Runtime and converter: [MTPLX](https://github.com/youssofal/MTPLX), Apache 2.0
- License: Apache 2.0, inherited from [barozp/Qwen3.8-27B-Opus-Distill-v2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2) and [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).
