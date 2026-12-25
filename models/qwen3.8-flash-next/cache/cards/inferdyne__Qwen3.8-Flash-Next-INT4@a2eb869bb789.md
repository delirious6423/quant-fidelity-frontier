---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
inference: false
tags:
- int4
- custom-format
---
# Qwen3.8-Flash-Next INT4

> [!WARNING]
> **These weights do not work out of the box in anything: not in vLLM, SGLang, transformers or llama.cpp. Do not try to run them.**
> The format is made for inferdyne's closed-source engine, and the engine is not included in this repository.
> The model may load without an error and still produce garbage.

**Looking for a model that runs?** Use the official releases:

- [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)
- [Qwen/Qwen3.8-Flash-Next-FP8](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8)

## Status

- **Never run in an engine.** The engine cannot load this format yet. No KL, benchmark or generation test has been done on these weights.
- Accuracy is measured only as the signal-to-noise ratio of the MoE expert outputs against BF16, on texts the tuning did not see:

| Average over 48 layers | dB |
|---|---:|
| INT4, nearest rounding | 17.7 |
| **INT4, tuned rounding (these weights)** | **19.1** |
| Limit: only the INT8 inputs are quantized | 38.1 |

- 135 of 24,576 experts saw fewer than 64 tokens of the tuning texts and keep nearest rounding.
- No comparison with the official FP8 has been done. Per-layer numbers are in `quant-report.md` (in Russian).

## What is inside

126 GB in total. Source: `Qwen/Qwen3.8-Flash-Next` at `812d96e10a0dd82b69d749e68693698cf6c36daa`.

| Part | Format | Files |
|---|---|---|
| MoE experts of the 48 layers | INT4 in groups of 32, packed; inputs INT8 | `experts-int4-layer-*` |
| QSA, GDN and shared expert | INT8 per channel, inputs INT8 | `base-layer-*` |
| MTP head | same INT8, including its experts; other tensors BF16 | `mtp-int8` |
| Everything else: hyper-connections, router, norms, embeddings, `lm_head`, vision encoder | BF16, unchanged | `base-layer-*`, `base-rest` |
| N-gram table | FP8, unchanged, from `Qwen/Qwen3.8-Flash-Next-FP8` at `7fb48d708ca6cd8eeed8f4db0433be18af96984f` | `ngram-*` |

Pin the tag `v2`: `main` may change.

## Format

All INT4 and INT8 weights are stored as `W @ R`, where `R` is a rotation of the input. An engine must multiply the inputs by the same
matrix, `x @ R`, otherwise the output is garbage.

- `R` is block-diagonal, all blocks are equal: `diag(signs) @ H / sqrt(block)`, where `H` is the Hadamard matrix in Sylvester order.
- `signs` are `torch.randint(0, 2, (block,), generator=torch.Generator().manual_seed(block)) * 2 - 1`.
- Block sizes: 512 for layer inputs, 64 for `down_proj`, 256 for `o_proj` and `out_proj`.

Experts of a layer are stacked in the first dimension. For `gate_up_proj` and `down_proj` there are three tensors:

- `weight_packed`, U8: 4-bit values `q` in two's complement. In each 4 bytes, values 0-3 are the low nibbles and values 4-7 the high nibbles.
- `weight_mult`, U8: one multiplier `m` (1 to 255) per group of 32 values.
- `weight_scale`, F32: one scale per output channel.

The weight is `((q * m + 8) >> 4) * weight_scale`. The same description is in `config.json` under `ip_int4_packed`, the recipe is under `ip_int8`.

`checkpoint.sha256` lists the checksums of all weight files, `config.json` and the index.

## License

[Qwen Community License 1.0](LICENSE), Copyright (c) 2026 Qwen. These weights are a modified version of Qwen3.8-Flash-Next, quantized by inferdyne.
