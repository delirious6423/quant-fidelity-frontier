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
- mlx
- mlx-vlm
- 8-bit
- qwen3.8
- opus-distill
- reasoning
- vision
---

# Qwen3.8-27B-Opus-Distill-v2-MLX-8bit

MLX 8-bit conversion (affine, group 64, 8.627 bits per weight) of **[barozp/Qwen3.8-27B-Opus-Distill-v2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2)** for Apple Silicon with mlx-vlm; the vision tower is inside the weights. The weights are 29.50 GB; quality against the BF16 source was not measured.

Sibling formats:
- BF16 safetensors (transformers): [barozp/Qwen3.8-27B-Opus-Distill-v2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2)
- GGUF, BF16 to IQ1_M, with vision `mmproj` (llama.cpp): [barozp/Qwen3.8-27B-Opus-Distill-v2-GGUF](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-GGUF)
- block-wise FP8 (sglang, transformers): [barozp/Qwen3.8-27B-Opus-Distill-v2-FP8](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-FP8)
- MLX 4-bit, vision included (mlx-vlm): [barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-4bit](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-4bit)
- MTPLX 3-bit with MTP head (speculative decoding on Apple Silicon): [barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-3bit](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-3bit)
- MTPLX 4-bit with MTP head (speculative decoding on Apple Silicon): [barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-4bit](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-4bit)

## Why this release exists

- Converted directly from the BF16 safetensors, not from a GGUF quant, so there is no dequantize-requantize step in the chain.
- Image input works without a separate projector file.
- No MTP head: mlx-vlm drops the `mtp.*` weights at conversion, so there is no speculative decoding here. For that on Apple Silicon use the MTPLX repos listed above.

## Quality

This conversion was not compared with the BF16 source (no KL divergence or perplexity). The numbers below are for the **source model in BF16, not this repo**. `lm-evaluation-harness`, 0-shot, loglikelihood (multiple choice), chat template off, `--limit 500` per task. Base and distill ran with the same harness and settings, so the delta column is the comparison that matters; absolute values are not comparable with numbers from other harnesses.

| Task | Metric | Base | v2 | Delta | v1 delta |
|---|---|---:|---:|---:|---:|
| wikitext | word perplexity (lower is better) | 8.4335 | 8.3788 | −0.055 | −0.09 |
| mmlu | acc | 0.8494 | 0.8476 | −0.002 | −0.001 |
| hellaswag | acc_norm | 0.7420 | 0.7500 | +0.008 | −0.002 |
| arc_challenge | acc_norm | 0.5880 | 0.6220 | +0.034 | +0.042 |
| gpqa_diamond | acc_norm | 0.2323 | 0.4697 | +0.237 | +0.263 |

GPQA-Diamond here is scored by loglikelihood with thinking off, so the base model scores near chance (25%). Do not compare these values with Qwen's published GPQA score, which was measured with thinking on and a different harness. ARC-Challenge is close to saturated for current models; at 500 samples, deltas of about ±0.01 on HellaSwag and ARC are within noise.

## Against alternatives at the same size

No other MLX 8-bit build of `barozp/Qwen3.8-27B-Opus-Distill-v2` was found on the Hub on 14 December 2026; a third-party 4-bit build exists ([caslca/Qwen3.8-27B-Opus-Distill-v2-mlx-uniform-4bit](https://huggingface.co/caslca/Qwen3.8-27B-Opus-Distill-v2-mlx-uniform-4bit)). Neither was compared with this repo.

## How it was made

| Part | Format |
|---|---|
| Language model linear layers | 8-bit affine, group 64 (mlx-vlm defaults for the rest; 8.627 bits per weight overall) |
| Vision tower | included (333 tensors) |
| MTP head | not included |

- **Source:** [barozp/Qwen3.8-27B-Opus-Distill-v2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2) @ `75e188fcd327`
- **Command:** `python -m mlx_vlm.convert --hf-path <source> --mlx-path <out> --quantize --q-bits 8 --q-group-size 64`
- **Tooling:** `mlx` 0.32.1, `mlx-vlm` 0.6.8, `huggingface_hub` 1.27.0
- **Environment:** Google Colab G4 (RTX PRO 6000 Blackwell, 96 GB), MLX CUDA backend, August 2026
- **Output:** 2,180 tensors in 6 safetensors shards

## Quick start

Converted and tested with `mlx-vlm` 0.6.8.

```bash
pip install -U mlx-vlm

# text
python -m mlx_vlm.generate \
  --model barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-8bit \
  --prompt "Explain the Monty Hall problem briefly." \
  --max-tokens 512

# image
python -m mlx_vlm.generate \
  --model barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-8bit \
  --prompt "Describe this image." \
  --image photo.jpg

# OpenAI-compatible local server
python -m mlx_vlm.server --model barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-8bit
```

## Where it runs

From our test records (tests run in August 2026; records reviewed on 14 December 2026).

| Runtime | Loads this repo | Notes |
|---|---|---|
| mlx-vlm 0.6.8, MLX CUDA backend (Colab RTX PRO 6000) | yes | conversion-time text and image tests |
| mlx-vlm on Apple Silicon | not tested | no Mac run is recorded for the 8-bit build |
| mlx-lm, LM Studio, oMLX | not tested | |
| MTPLX | no | no MTP head; use the MTPLX repos |

## Memory and context

- On the CUDA test, a high-resolution photo expanded to about 11.9k visual tokens and peak memory reached about 45.5 GB. On unified-memory Macs, cap image size with `--max-pixels 1003520` if needed (suggested, not measured on a Mac).
- Text-only memory use and long-context behavior were not measured.

## Limitations

- **Known issues:** none known.
- **Not measured:** quality against the BF16 source; speed; memory on a Mac; image quality after quantization; quality with thinking on and generative benchmarks; languages other than English; long context; tool calling.
- **Source benchmarks:** the table above is the BF16 source model at 500 samples per task.

## About the source model

- **Base:** [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) — dense 27B vision-language model, 64 layers (16 × (3 × Gated DeltaNet + FFN, then 1 × gated attention + FFN)), native multi-token-prediction (MTP) head, 262,144-token native context, Apache 2.0
- **Post-training:** LoRA fine-tune by barozp on 11,130 Claude Opus reasoning traces (95% of an 11,716-row dataset, 586 held out for validation) (r=64, 1 epoch, merged; validation loss 0.4334); vision tower and MTP head unchanged. Details on the [source card](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2).

## Source chain

[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) → [barozp/Qwen3.8-27B-Opus-Distill-v2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2) (LoRA fine-tune, merged) → **this repo** (MLX 8-bit)

Related repos:
- [barozp/Qwen3.8-27B-Opus-Distill-v2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2) — BF16 safetensors (transformers)
- [barozp/Qwen3.8-27B-Opus-Distill-v2-GGUF](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-GGUF) — GGUF, BF16 to IQ1_M, with vision `mmproj` (llama.cpp)
- [barozp/Qwen3.8-27B-Opus-Distill-v2-FP8](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-FP8) — block-wise FP8 (sglang, transformers)
- [barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-4bit](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-MLX-4bit) — MLX 4-bit, vision included (mlx-vlm)
- [barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-3bit](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-3bit) — MTPLX 3-bit with MTP head (speculative decoding on Apple Silicon)
- [barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-4bit](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2-MTPLX-4bit) — MTPLX 4-bit with MTP head (speculative decoding on Apple Silicon)
- [Qwen3.8-27B-Opus-Distill collection](https://huggingface.co/collections/barozp/qwen38-27b-opus-distill-6a7c1c8f0579a3e565643d77)

## Credits and license

- Base model: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), Apache 2.0
- Training data: [barozp/opus-reasoning-distill-v2](https://huggingface.co/datasets/barozp/opus-reasoning-distill-v2), built from [lordx64/reasoning-distill-claude-opus-4-7-max](https://huggingface.co/datasets/lordx64/reasoning-distill-claude-opus-4-7-max) (Apache 2.0 for the packaging; its card says the content is subject to Anthropic's usage policies) and [Roman1111111/claude-opus-4.6-10000x](https://huggingface.co/datasets/Roman1111111/claude-opus-4.6-10000x) (MIT). Both contain outputs of Anthropic's Claude Opus models.
- Conversion: [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) (MIT), [MLX](https://github.com/ml-explore/mlx) (MIT)
- License: Apache 2.0, inherited from [barozp/Qwen3.8-27B-Opus-Distill-v2](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill-v2) and [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).
