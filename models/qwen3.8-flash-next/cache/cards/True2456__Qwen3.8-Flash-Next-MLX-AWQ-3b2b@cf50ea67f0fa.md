---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
library_name: mlx
pipeline_tag: image-text-to-text
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
tags:
  - mlx
  - awq
  - qwen
  - qwen4_exp
  - apple-silicon
  - mixture-of-experts
---

# Qwen3.8-Flash-Next MLX AWQ 3b2b

A smaller MLX build of [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (`qwen4_exp`), with AWQ-calibrated experts at 3 and 2 bits. It is a memory option, not a speed one: it uses about 19 GB less memory than the [4-bit build](https://huggingface.co/True2456/Qwen3.8-Flash-Next-MLX-4bit), for slightly lower quality.

It is **not** a drop-in for stock `mlx-lm` until that package has `qwen4_exp`.

## Compared with the 4-bit build

| | AWQ 3b2b | 4-bit |
|---|---|---|
| Weights in memory | 51.4 GB | 70.3 GB |
| Perplexity, code | 2.119 (+1.7%) | 2.085 |
| Perplexity, prose | 4.440 (+1.2%) | 4.387 |
| Decode speed | 3-8% slower | baseline |

Measured in the Rindi engine on an Apple silicon Mac. Lower perplexity is better.

## Recipe

- Experts: gate and up projections **3-bit**, down projections **2-bit**, group size 64
- Dense layers: mostly **8-bit**
- AWQ calibration: 192 prompts of 1024 tokens

## Files

| path | role |
|---|---|
| `model.safetensors` | language weights |
| `model-indexer.safetensors` | QSA indexer, from the 4-bit build |
| `mtp/` | 4-bit MTP drafter for speculative decoding, from the 4-bit build |
| `vision/` | bf16 vision tower, from the 4-bit build |
| `ngram/`, `ngram_index.json` | PLE n-gram embedding table, unmodified from the official release |
| `awq-export/` | 8-bit vision tower and weight index from the original export; not needed to run the model |

Keep the files in `awq-export/` out of the top-level folder: Rindi's loader reads every top-level `.safetensors` file as language weights.

## License

Qwen Community License 1.0; see `LICENSE`. Commercial model-serving and AI work assistant products need a separate license from Qwen. Weights, architecture and tokenizer: Qwen.
