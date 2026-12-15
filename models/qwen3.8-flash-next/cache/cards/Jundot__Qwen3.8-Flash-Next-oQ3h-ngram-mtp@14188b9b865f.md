---
library_name: mlx
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
- mlx
- oq
- oqh
- oqh-trellis
- quantized
- qwen4_exp
- mtp
---

# Qwen3.8-Flash-Next-oQ3h-ngram-mtp

> [!IMPORTANT]
> This is an oQh trellis checkpoint (oQh format v2). It needs oMLX 0.8.6rc2 or later ([latest release](https://github.com/jundot/omlx/releases/latest)). Earlier oMLX versions cannot load it.

| Loading mode | Weights in memory |
|---|---|
| SSD N-gram Offload on | 60.5 GB / 56.3 GiB |

The 102.4 GB n-gram table can stay on SSD with the SSD N-gram Offload model setting in oMLX, which reads only the rows each token needs. KV cache and runtime buffers come on top of these numbers.

This model was quantized using [oQ](https://github.com/jundot/omlx) mixed-precision quantization in the oQh trellis format ([jundot/omlx#6211](https://github.com/jundot/omlx/pull/6211)).

A mixed-precision MLX checkpoint of [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), an experimental preview of the architecture behind Qwen4: a mixture-of-experts vision-language model with 125B parameters and 6B activated, plus a 51B n-gram embedding and a 4B MTP module, that pairs Gated DeltaNet with Qwen Sparse Attention (QSA) and uses Gated Residual streams. It includes the language model, the n-gram embedding, the vision encoder and the multi-token prediction (MTP) head.

This build keeps the n-gram embedding in its original BF16 weights instead of 4-bit affine. It is larger on disk, and with SSD N-gram Offload the table stays on SSD, so it adds no resident memory.

The effective average is 3.756 bits/weight excluding the N-gram embedding table, or 7.239 bits/weight for the complete checkpoint.

## What oQh changes

oQe gives high quality and is the recommended setting in oMLX. It uses the standard MLX format, so any MLX engine that supports the model can run it. oQh is built for oMLX to push quality further at low bits.

oQh stores most weights as trellis codes instead of evenly spaced levels. A trellis code keeps more quality per bit. The oQ planner still chooses the bits for each tensor, so the file stays about the same size as oQe at the same level. Decode is a few percent slower than oQe.

## Quality vs oQe

KL divergence from the BF16 model on oMLX, lower is better. Aya is 304 documents in 7 languages and code is 64 Python documents, with thinking off. Sizes leave out the n-gram embedding and the MTP head. No oQ2e build is published, so the oQ2 row compares with oQ2.5e.

| Level | Size, oQe / oQh | Aya KL, oQe -> oQh | Code KL, oQe -> oQh |
|---|---|---|---|
| oQ2 | 48.93 GB (oQ2.5e) / 42.97 GB | 0.153 -> **0.0718** (-53%) | 0.0069 -> **0.0034** (-51%) |
| **oQ3** | 58.16 GB (oQ3e) / 58.07 GB | 0.06 -> **0.0242** (-60%) | 0.0021 -> **0.001** (-52%) |
| oQ4 | 73.26 GB (oQ4e) / 73.17 GB | 0.0178 -> **0.0159** (-11%) | 0.0007 -> **0.0004** (-43%) |

The table above uses the oQ3h-mtp build with its 4-bit n-gram table. This build differs only in the n-gram table, and on the same documents it measures Aya KL 0.0221 and code KL 0.001, against 0.0242 and 0.001 for oQ3h-mtp.

## Quantization and Bit Distribution

| Storage format | Logical weights | Share of total | Tensor storage | Effective bits/weight |
|---|---|---|---|---|
| Trellis 3-bit, row scale | 22.649B | 12.583% | 7.978 GiB | 3.03 |
| Trellis 3.5-bit, row scale | 70.464B | 39.147% | 28.924 GiB | 3.53 |
| Affine 4-bit, group 64 | 2.517B | 1.398% | 1.318 GiB | 4.50 |
| Trellis 4-bit, row scale | 27.682B | 15.379% | 12.974 GiB | 4.03 |
| Trellis 6-bit, row scale | 2.596B | 1.442% | 1.817 GiB | 6.01 |
| Affine 8-bit, group 128 | 0.005B | 0.003% | 0.005 GiB | 8.25 |
| Affine 8-bit, group 64 | 2.371B | 1.317% | 2.346 GiB | 8.50 |
| BF16 | 51.716B | 28.731% | 96.329 GiB | 16.00 |
| I64 | 0.000B | 0.000% | 0.000 GiB | 64.00 |
| **Total** | **180.000B** | **100%** | **151.691 GiB** | **7.239** |

## Storage Breakdown

| Component | Logical weights | Storage |
|---|---|---|
| Language model | 125.744B | 58.065 GB / 54.077 GiB |
| N-gram embedding | 51.200B | 102.400 GB / 95.368 GiB |
| Vision | 0.449B | 0.898 GB / 0.836 GiB |
| MTP head | 2.607B | 1.513 GB / 1.409 GiB |
| **Total** | **180.000B** | **162.876 GB / 151.691 GiB** |

## License

Qwen Community License 1.0, following the source model. See `LICENSE`.
