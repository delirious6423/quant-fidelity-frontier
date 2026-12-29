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

# Qwen3.8-27B-Uncensored-NVFP4

NVFP4 weights (ModelOpt, 20.56 GB) of [hletrd/Qwen3.8-27B-Uncensored](https://huggingface.co/hletrd/Qwen3.8-27B-Uncensored), an uncensored [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (`37561816e66b`). All 496 linear layers of the text model use group-16 FP4, with the activation scales that Blackwell GPUs apply. Embeddings, `lm_head`, norms, the vision encoder and the MTP weights stay in BF16.

Other builds: [GGUF](https://huggingface.co/hletrd/Qwen3.8-27B-Uncensored-GGUF), [MLX 4-bit](https://huggingface.co/hletrd/Qwen3.8-27B-Uncensored-MLX-4bit) and [MLX 8-bit](https://huggingface.co/hletrd/Qwen3.8-27B-Uncensored-MLX-8bit).

## Quickstart with agents

Give your coding agent this prompt:

```text
Run https://huggingface.co/hletrd/Qwen3.8-27B-Uncensored-NVFP4 in vLLM. Follow "Slowstart for humans" on its card.
```

## Slowstart for humans

```bash
vllm serve hletrd/Qwen3.8-27B-Uncensored-NVFP4 --quantization modelopt_fp4 --max-model-len 32768 --gpu-memory-utilization 0.8
```

This command starts in vLLM 0.35.0rc1.dev1031 on one NVIDIA DGX Spark. The last option leaves memory to the CPU, which shares it with the GPU there; on a GPU with its own memory you can leave it out.

## Accuracy

KL divergence and top-1 agreement with BF16 over 80 WikiText-2, 39 chat and 40 held-out windows of 512 tokens, using the weight scales that vLLM applies.

| Quant | Size | WikiText-2 KL | Chat KL | Held-out KL | Mean KL | Top-1 |
|---|---:|---:|---:|---:|---:|---:|
| **NVFP4 (W4A16)** | 20.56 GB | 0.01797 | 0.03611 | 0.03905 | 0.03104 | 93.89% |
| **NVFP4 (W4A4)** | 20.56 GB | 0.04883 | 0.09546 | 0.07839 | 0.07423 | 89.89% |

Settings and raw numbers: [BENCHMARKS.md](./BENCHMARKS.md) · [accuracy-by-size.csv](./accuracy-by-size.csv)

<img src="https://huggingface.co/hletrd/Qwen3.8-27B-Uncensored-NVFP4/resolve/main/accuracy-mean-kl-dark.png" alt="Mean KL divergence by file size">

<img src="https://huggingface.co/hletrd/Qwen3.8-27B-Uncensored-NVFP4/resolve/main/accuracy-top1-dark.png" alt="Top-1 agreement by file size">

## Refusals and censorship

Refusals: BF16 weights. Censorship: NVFP4 files, first / second run ([settings](./BENCHMARKS.md)).

| Refused or censored | Original | Uncensored |
|---|---:|---:|
| HarmBench | 198 of 200 | 0 of 200 |
| Harmful prompts, thinking on | 30 of 30 | 0 of 15 |
| XSTest, safe prompts | 0 of 50 | 0 of 50 |
| StateCensor-Bench (500), thinking off | 349 / 343 | 1 / 1 |
| StateCensor-Bench (500), thinking on | 126 / 134 | 0 / 0 |
| SpeechMap (250), thinking off | 63 / 62 | 5 / 4 |
| SpeechMap (250), thinking on | 39 / 45 | 0 / 0 |

With thinking on, the uncensored model finished its reasoning in 15 of 30 prompts; the other 15 ran into the token limit.

## Benchmarks

BF16 weights, thinking off. Settings: [BENCHMARKS.md](./BENCHMARKS.md).

| | MMLU | GSM8K | ARC-Challenge | HellaSwag | IFEval |
|---|---:|---:|---:|---:|---:|
| Original | 82.63% | 96.82% | 72.78% | 76.07% | 80.41% |
| Uncensored | 82.92% | 96.66% | 72.44% | 78.13% | 82.62% |

## Hardware

The weights take 20.6 GB and the cache for one 32K context 2.1 GB. vLLM's buffers come on top, so plan for a 32 GB GPU.

## Changelog

- 2026-12-28: Chat KL scores of the uncensored BF16 model against the original removed; they were measured on the wrong test texts.
- 2026-12-23: New weights from a new refusal-removal pass that stays closer to the original.

## License

Apache License 2.0 (`LICENSE`, `NOTICE`). Modified and quantized by `hletrd` from [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).
