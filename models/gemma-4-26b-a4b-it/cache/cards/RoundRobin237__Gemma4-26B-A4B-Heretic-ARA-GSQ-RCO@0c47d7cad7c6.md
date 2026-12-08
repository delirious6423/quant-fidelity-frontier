---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
tags:
- gguf
- gemma4
- mixture-of-experts
- quantized
- heretic
---

> **December 7, 2026 update**
> I accidentally left out the intended Heretic changes in the previous upload. I've reuploaded the corrected files.

# Gemma 4 26B A4B Heretic ARA GSQ-RCO

Two mixed-precision GGUF builds of [Google Gemma 4 26B A4B IT](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52). Both use the same Heretic ARA-modified checkpoint.

## Downloads

| Variant | GGUF | Average text BPW | File size (bytes) |
| --- | --- | ---: | ---: |
| IQ2_S | [Gemma4-26B-A4B-Heretic-ARA-GSQ-RCO-IQ2_S.gguf](Gemma4-26B-A4B-Heretic-ARA-GSQ-RCO-IQ2_S.gguf) | 2.749989983 | 8,689,685,440 |
| IQ3_S | [Gemma4-26B-A4B-Heretic-ARA-GSQ-RCO-IQ3_S.gguf](Gemma4-26B-A4B-Heretic-ARA-GSQ-RCO-IQ3_S.gguf) | 3.439995714 | 10,866,062,016 |

The variant names describe mixed-precision builds. Average BPW is eight times the text tensor payload in bytes divided by 25,233,142,046 stored text tensor elements. The payload includes quantization block scales and excludes GGUF metadata and external model files. The GGUF file sizes in the table include metadata.

## Quantization

This build uses a local adaptation of [GSQ](https://github.com/IST-DASLab/GSQ) to optimize low-bit expert blocks with Gumbel-Softmax search. An [RCO](https://github.com/IST-DASLab/RCO)-inspired allocation then chooses among GGUF formats under a fixed byte budget, using calibration error to prioritize more sensitive projections.

- **IQ2_S, 2.75 BPW.** Across 30 expert gate/up tensors, 26 use IQ2_XXS, one uses IQ2_XS, two use IQ2_S, and one uses Q3_K. Of the 30 expert down projections, 26 use Q2_0 and four use Q4_0. Shared projections use a mix that includes Q5_0, Q6_K and Q8_0.
- **IQ3_S, 3.44 BPW.** Across 30 expert gate/up tensors, 26 use IQ2_XXS, one uses IQ2_XS and three use IQ3_S. Of the 30 expert down projections, 27 use Q4_0 and three use IQ4_NL. The larger budget also increases the number of Q8_0 tensors.
- Both builds keep the token embeddings in Q8_0, eight sensitive shared down projections in BF16, and 392 tensors in F32, including normalization and auxiliary tensors.

| Tensor format | IQ2_S build | IQ3_S build |
| --- | ---: | ---: |
| IQ2_XXS | 26 | 26 |
| IQ2_XS | 1 | 1 |
| IQ2_S | 2 | 0 |
| Q2_0 | 26 | 0 |
| Q3_K | 1 | 0 |
| IQ3_S | 0 | 3 |
| Q4_0 | 12 | 28 |
| IQ4_NL | 0 | 3 |
| Q5_0 | 110 | 67 |
| Q6_K | 51 | 0 |
| Q8_0 | 29 | 130 |
| BF16 | 8 | 8 |
| F32 | 392 | 392 |

[Full tensor layout](tensor-precision.csv) provides each tensor name, precision, dimensions, element count, and stored bytes. [SHA-256 checksums](SHA256SUMS) identify the tested GGUF files.


## Packed safetensors

| Variant | Folder | Shards |
| --- | --- | ---: |
| IQ2_S | [IQ2_S shards](safetensors/IQ2_S) | 7 |
| IQ3_S | [IQ3_S shards](safetensors/IQ3_S) | 9 |

The safetensors contain the same quantized text tensors as the corresponding GGUF. Integer and lattice-quantized tensors store their native weight blocks as U8 buffers. The precision, logical shape, shard hashes and GGUF offsets are in each folder's quantization manifest. BF16 and F32 tensors retain their native safetensors types. These packs require a GGML/GGUF-aware reader and are unsuitable for direct loading with Transformers' standard model loader.

Download every file in the desired variant folder and [restore_gguf.py](restore_gguf.py). On Windows, verify with `python restore_gguf.py safetensors/IQ2_S --verify-only`, or reconstruct using `python restore_gguf.py safetensors/IQ2_S --output restored.gguf`. The output SHA-256 is checked against the published GGUF.

## Heretic ARA

[Heretic ARA](https://github.com/p-e-w/heretic/tree/cd315cbceb0232755a1e4402ac42a5ffb10398e1) was applied to the official BF16 source before quantization. The rank-16 ARA run targeted the attention output and shared MLP down projections in transformer layers 14–29 (zero-based), for 32 modified weight tensors. The updates are baked into both GGUFs. The run was intended to reduce refusals while preserving normal responses. Refusal-rate measurements for these two final quantizations are unavailable.

## Validation and limitations

Both builds completed the same four consecutive maximum-reasoning turns covering drone ESCs, ESC code, automotive CAN, and CAN code in all eight tested configurations per build. The checks detected no broken text or runaway repetition in those runs.

The text GGUFs were also tested with the separate BF16 vision projector and Q8_0 MTP draft from the [ggml-org Gemma 4 GGUF repository](https://huggingface.co/ggml-org/gemma-4-26B-A4B-it-GGUF/tree/1ca99aae748b4b01f609fa51eb23682ee5f00b85). Both builds identified the correct color in a PNG smoke test, and both accepted speculative draft tokens under MTP4. Use an engine with Gemma 4 GGUF support.

Google's base model is distributed under [Apache License 2.0](LICENSE).
