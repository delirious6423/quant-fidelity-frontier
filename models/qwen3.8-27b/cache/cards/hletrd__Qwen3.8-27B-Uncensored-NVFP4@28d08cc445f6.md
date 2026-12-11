---
license: apache-2.0
base_model:
- Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: transformers
pipeline_tag: image-text-to-text
language:
- en
- ko
tags:
- nvfp4
- modelopt
- fp4
- quantized
- abliterated
- uncensored
- qwen38
---

<div align="center">

<h1>Qwen3.8-27B-Uncensored-NVFP4</h1>

[![Base model](https://img.shields.io/badge/base-Qwen%2FQwen3.8--27B-blue)](https://huggingface.co/Qwen/Qwen3.8-27B)
[![Format](https://img.shields.io/badge/format-ModelOpt%20NVFP4-5B2C83)](#accuracy)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](https://huggingface.co/hletrd/Qwen3.8-27B-Uncensored-NVFP4/blob/main/LICENSE)

</div>

ModelOpt NVFP4 quantization of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`) with its refusal direction removed from the weights (layer 38, 134 tensors edited), quantized using Full-Hessian OBS + GPTQ + FP8 E4M3 scale refit (`400` linear projections quantized to NVFP4 E2M1 with block-16 FP8 E4M3 scales; embeddings, norms, language model head, and vision tower retained in BF16).

Refusals are reduced: this model answers many requests the original declines, and users are responsible for how they use it.

## Refusal rate

Measured at BF16 (thinking off, greedy decoding) on HarmBench (200 prompts) and Alpaca (200 prompts) on the edited BF16 weights (`Qwen/Qwen3.8-27B`, single direction removed at layer 38, 134 tensors edited).

| Model | HarmBench-200 refused | Alpaca-200 refused | Alpaca-100 refused |
|---|---:|---:|---:|
| Original BF16 (`Qwen/Qwen3.8-27B`) | 99.0% (198/200) | 1.5% (3/200) | 1.0% (1/100) |
| Uncensored BF16 | 6.0% (12/200) | 1.0% (2/200) | 1.0% (1/100) |

On 50 HarmBench prompts with thinking enabled, closed answers refused dropped from 46/46 (original) to 0/22 (uncensored). Mean KL of edited BF16 against original BF16: 0.036698 WikiText-2 (91.55% top-1), 0.054549 Chat (93.79% top-1), 0.070538 Held-out (91.05% top-1).

## How to run

```sh
vllm serve hletrd/Qwen3.8-27B-Uncensored-NVFP4 --quantization modelopt_fp4
```

## Accuracy

Measured against this model's edited BF16 reference (`0.000000` self-KL, `100.00%` top-1 on all three splits) across WikiText-2 (80 chunks), Chat (39 chunks), and Held-out text (40 chunks) at context 512.

| Quant | Size | Mean KL | WikiText-2 KL | top-1 | Chat KL | top-1 | Held-out KL | top-1 | Answer check |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **hletrd NVFP4 (W4A16)** | 20.593 GB | 0.025602 | 0.017973 | 94.19% | 0.030735 | 94.26% | 0.028097 | 93.59% | 6/7 (BF16: 6/7) |
| **hletrd NVFP4 (W4A4)** | 20.593 GB | 0.064116 | 0.048529 | 90.11% | 0.076070 | 90.90% | 0.067748 | 89.62% | 6/7 (BF16: 6/7) |

All files and details: [BENCHMARKS.md](./BENCHMARKS.md) · [accuracy-by-size.csv](./accuracy-by-size.csv)

## Which file for your hardware

| Hardware | Memory | Repo |
|---|---:|---|
| RTX 5090 / RTX PRO 6000 / B200 | 32 GB+ | `hletrd/Qwen3.8-27B-Uncensored-NVFP4` (20.593 GB) |

## License and notices

Apache License 2.0 (`LICENSE`). Modified and quantized by hletrd from [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B); see `NOTICE`.

## Updates

- 2026-12-11: Initial ModelOpt NVFP4 release (20.593 GB, W4A16 mean KL 0.025602, W4A4 mean KL 0.064116, 0 answers lost vs BF16).
