---
library_name: mlx
license: mit
license_link: LICENSE
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
- mlx
- oq
- oqh
- oqh-trellis
- quantized
- deepseek_v41
- mtp
---

# DeepSeek-V4.1-Flash-1017-oQ2.5h-ngram-mtp

> [!IMPORTANT]
> This is an oQh trellis checkpoint (oQh format v2). It needs oMLX 0.8.6rc2 or later ([latest release](https://github.com/jundot/omlx/releases/latest)). Earlier oMLX versions cannot load it.

| Loading mode | Weights in memory |
|---|---|
| SSD N-gram Offload on | 219.1 GB / 204.1 GiB |

The 202.8 GB of Engram tables can stay on SSD with the SSD N-gram Offload model setting in oMLX, which reads only the rows each token needs. KV cache and runtime buffers come on top of these numbers.

This model was quantized using [oQ](https://github.com/jundot/omlx) mixed-precision quantization in the oQh trellis format ([jundot/omlx#6211](https://github.com/jundot/omlx/pull/6211)).

A mixed-precision MLX checkpoint of [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), a minor update to DeepSeek-V4.1-Flash with gains in reasoning, coding, agentic and visual tasks. It is a mixture-of-experts vision-language model with 552B parameters in the language model, plus 197B of Engram n-gram tables and a 14B MTP module. It includes the language model, the Engram tables, the vision encoder and the multi-token prediction (MTP) head.

This build keeps the Engram tables in their original FP8 storage instead of 4-bit affine. It is larger on disk, and with SSD N-gram Offload the tables stay on SSD, so they add no resident memory.

The effective average is 3.094 bits/weight excluding the Engram tables, or 4.422 bits/weight for the complete checkpoint.

## What oQh changes

oQe gives high quality and is the recommended setting in oMLX. It uses the standard MLX format, so any MLX engine that supports the model can run it. oQh is built for oMLX to push quality further at low bits.

oQh stores most weights as trellis codes instead of evenly spaced levels. A trellis code keeps more quality per bit. The oQ planner still chooses the bits for each tensor, so the file stays about the same size as oQe at the same level. Decode is a few percent slower than oQe.

## Quality vs oQe

KL divergence from oQ4e-ngram-mtp, the oQ4e build with the original FP8 Engram tables, used as the high-precision reference. Lower is better. oQe and oQh at the same level are about the same size. Aya is 304 documents in 7 languages and code is 64 Python documents, with thinking off. The oQe build is [mlx-community/DeepSeek-V4.1-Flash-1017-oQ2.5e-ngram-mtp](https://huggingface.co/mlx-community/DeepSeek-V4.1-Flash-1017-oQ2.5e-ngram-mtp).

| Level | Size, oQe / oQh | Aya KL, oQe -> oQh | Code KL, oQe -> oQh |
|---|---|---|---|
| **oQ2.5** | 422.6 GB / 421.9 GB | 0.125 -> **0.0732** (-42%) | 0.00655 -> **0.00355** (-46%) |

## Quantization and Bit Distribution

| Storage format | Logical weights | Share of total | Tensor storage | Effective bits/weight |
|---|---|---|---|---|
| Trellis 2-bit, row scale | 13.590B | 1.781% | 3.179 GiB | 2.01 |
| Trellis 2.5-bit, row scale | 40.769B | 5.342% | 11.909 GiB | 2.51 |
| Trellis 3-bit, row scale | 489.224B | 64.101% | 171.380 GiB | 3.01 |
| MXFP4, group 32 | 13.590B | 1.781% | 6.724 GiB | 4.25 |
| Trellis 6-bit, row scale | 5.180B | 0.679% | 3.626 GiB | 6.01 |
| Affine 8-bit, group 64 | 0.020B | 0.003% | 0.019 GiB | 8.50 |
| MXFP8, group 32 | 0.779B | 0.102% | 0.748 GiB | 8.25 |
| BF16 | 3.399B | 0.445% | 6.332 GiB | 16.00 |
| FP32 | 0.042B | 0.006% | 0.158 GiB | 32.00 |
| Engram MXFP8, group 32 | 196.614B | 25.762% | 188.833 GiB | 8.25 |
| **Total** | **763.205B** | **100%** | **392.906 GiB** | **4.422** |

## Storage Breakdown

| Component | Logical weights | Storage |
|---|---|---|
| Language model | 551.881B | 210.104 GB / 195.675 GiB |
| Engram tables | 196.614B | 202.758 GB / 188.833 GiB |
| Vision | 0.485B | 0.971 GB / 0.904 GiB |
| MTP head | 14.225B | 8.047 GB / 7.495 GiB |
| **Total** | **763.205B** | **421.880 GB / 392.906 GiB** |

## License

MIT, following the source model. See `LICENSE`.
