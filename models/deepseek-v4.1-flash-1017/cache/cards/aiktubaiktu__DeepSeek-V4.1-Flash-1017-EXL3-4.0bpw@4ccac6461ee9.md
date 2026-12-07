---
license: mit
license_name: mit
license_link: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/LICENSE
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
library_name: exllamav3
pipeline_tag: image-text-to-text
tags: [exl3, deepseek, tensorfold, gb10, dgx-spark]
---

> **Fork / mirror.** Exact copy of [bertholomus/DeepSeek-V4.1-Flash-1017-EXL3-4.0bpw](https://huggingface.co/bertholomus/DeepSeek-V4.1-Flash-1017-EXL3-4.0bpw)
> at revision `a2f91e2794923d0beebebe0d267fb3468eaf0b65`, re-uploaded unchanged (MIT) so a TensorFold TP4 setup can be rebuilt
> if the original moves. Every weight file was sha256-checked against that revision before upload. All credit to
> bertholomus for the quantization and to DeepSeek for the model. The text below is the original model card.



# DeepSeek-V4.1-Flash-1017 — EXL3 4.0 bpw

EXL3 quant of [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (revision `1bae0e10`) by BertholomusAI. Model and weights © DeepSeek under the MIT License.

## Bits
| Part | Format |
|---|---|
| Routed experts | EXL3 4.0 bpw |
| Attention, shared experts, KV compressor, indexer | EXL3 6 bpw (hq) |
| Output head | EXL3 6 bpw |
| MTP / DSpark drafter layers | EXL3 4 bpw |
| Embeddings, vision tower, Engram tables | 16-bit, unchanged |
| Overall | 4.02 bpw over the quantized weights, about 275 GB |

Converter: ExLlamaV3 1.6.0 (codebook mul1), calibration 128 rows × 2048 tokens.

## Served
Served on four GB10 (DGX Spark class) nodes with TensorFold tensor parallel 4 over RDMA. Gates passed on that lane: exact chat 71/71, tool calls, drafted == serial, 16-request bursts == solo, vision, 1M-context needles 3/3.

| Row (HTTP, tok/s) | TP4, 4 × GB10 |
|---|---|
| decode, 1 stream: code / prose / structured | 136 / 79 / 187 |
| 2 streams / 4 streams | 102 / 142 |
| 4 streams sustained | 183 |
| prefill 8K / 128K | 2,793 / 2,679 |
| decode after a 128K prompt | 140 |

The recipe repo with the launch line follows with the release.

## Quality
KL divergence against the native 1017 model: not measured yet; this card will be updated.

## Credits
- DeepSeek for DeepSeek-V4.1-Flash-1017.
- turboderp for ExLlamaV3 and the EXL3 format.
- TensorFold (ashhart) for the engine this was served on.

Not affiliated with or endorsed by DeepSeek.
