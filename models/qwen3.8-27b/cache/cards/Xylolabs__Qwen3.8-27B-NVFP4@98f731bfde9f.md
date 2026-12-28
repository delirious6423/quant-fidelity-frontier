---
license: apache-2.0
base_model:
- Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: transformers
pipeline_tag: image-text-to-text
tags:
- nvfp4
- quantized
---

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg">
  <img class="mx-auto" alt="Xylolabs" src="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg" width="256" height="40">
</picture>

<h1>Qwen3.8-27B-NVFP4</h1>

</div>

[Model Zoo run guide](https://modelzoo.xylolabs.com/m/qwen3.8-27b-nvfp4/) and [vllm-project/vllm](https://github.com/vllm-project/vllm)

NVFP4 (`ModelOpt`, group-16 FP4 E2M1) weights of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), quantized with OBS/GPTQ.

## Quickstart with agents

Give your coding agent this prompt:

```text
Run https://huggingface.co/Xylolabs/Qwen3.8-27B-NVFP4 in vLLM. Follow "Slowstart for humans" on its card.
```

## Slowstart for humans

```bash
vllm serve Xylolabs/Qwen3.8-27B-NVFP4 --quantization modelopt_fp4 --max-model-len 32768 --gpu-memory-utilization 0.8
```

This command starts in vLLM 0.35.0rc1.dev1031 on one NVIDIA DGX Spark. The last option leaves memory to the CPU, which shares it with the GPU there; on a GPU with its own memory you can leave it out.

## Accuracy

KL divergence and top-1 agreement with BF16 over 80 WikiText-2, 39 chat and 40 held-out windows of 512 tokens, using the weight scales that vLLM applies.

| Quant | Size | WikiText-2 KL | Chat KL | Held-out KL | Mean KL | Top-1 |
|---|---:|---:|---:|---:|---:|---:|
| **Xylolabs NVFP4 (W4A16)** | 20.59 GB | 0.01907 | 0.05525 | 0.03056 | 0.03496 | 93.65% |
| **Xylolabs NVFP4 (W4A4)** | 20.59 GB | 0.04870 | 0.09967 | 0.07346 | 0.07394 | 90.15% |

| Served in vLLM | Rounded | WikiText-2 perplexity | Held-out perplexity |
|---|---|---:|---:|
| **Xylolabs NVFP4**, NVIDIA DGX Spark | weights and activations | 9.8 | 12.8 |
| BF16, NVIDIA DGX Spark | - | 9.5 | 12.4 |

Other quants and raw numbers: [BENCHMARKS.md](./BENCHMARKS.md) · [accuracy-by-size.csv](./accuracy-by-size.csv)

<img src="https://huggingface.co/Xylolabs/Qwen3.8-27B-NVFP4/resolve/main/accuracy-mean-kl-dark.png" alt="Mean KL divergence by file size">

<img src="https://huggingface.co/Xylolabs/Qwen3.8-27B-NVFP4/resolve/main/accuracy-top1-dark.png" alt="Top-1 agreement by file size">

## Hardware

The weights take 20.6 GB and the cache for one 32K context 2.1 GB. vLLM's buffers come on top, so plan for a 32 GB GPU.

## License and notices

Licensed under `apache-2.0` (see `LICENSE`). Weights converted and quantized from [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).

## Changelog

2026-12-23: weight shards 1 to 5 of 6 replaced. The configuration was corrected. Layers that vLLM merges share one scale. Download again if yours is older. [Older files](./BENCHMARKS.md#replaced-files)

---

<!-- verbatim -->
See the upstream model card at [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).
<!-- /verbatim -->
