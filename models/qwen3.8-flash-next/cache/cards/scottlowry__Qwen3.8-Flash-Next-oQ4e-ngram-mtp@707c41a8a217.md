---
library_name: mlx
tags:
- mlx
- oq
- quantized
- mtp
base_model:
- Qwen/Qwen3.8-Flash-Next
---

# Qwen3.8-Flash-Next-oQ4e-ngram-mtp

This model was quantized using [oQ](https://github.com/jundot/omlx) (oMLX v0.8.6rc2) mixed-precision quantization.

The effective average is 4.700 bits/weight excluding the N-gram embedding table, or 7.914 bits/weight for the complete checkpoint.

## Quantization and Bit Distribution

| Storage format | Logical weights | Share of total | Tensor storage | Effective bits/weight |
|---|---|---|---|---|
| Affine 4-bit, group 64 | 123.313B | 68.507% | 64.600 GiB | 4.50 |
| Affine 8-bit, group 128 | 0.241B | 0.134% | 0.231 GiB | 8.25 |
| Affine 8-bit, group 64 | 4.731B | 2.628% | 4.681 GiB | 8.50 |
| BF16 | 51.716B | 28.731% | 96.329 GiB | 16.00 |
| I64 | 0.000B | 0.000% | 0.000 GiB | 64.00 |
| **Total** | **180.000B** | **100%** | **165.841 GiB** | **7.914** |

## Storage Breakdown

| Component | Logical weights | Storage |
|---|---|---|
| Language model | 125.744B | 73.259 GB / 68.227 GiB |
| N-gram embedding | 51.200B | 102.400 GB / 95.368 GiB |
| Vision | 0.449B | 0.898 GB / 0.836 GiB |
| MTP head | 2.607B | 1.513 GB / 1.409 GiB |
| **Total** | **180.000B** | **178.070 GB / 165.841 GiB** |