---
license: apache-2.0
base_model:
- google/gemma-4-26B-A4B-it
base_model_relation: quantized
library_name: transformers
pipeline_tag: image-text-to-text
tags:
- nvfp4
- compressed-tensors
- quantized
- gemma4
---

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg">
  <img class="mx-auto" alt="Xylolabs" src="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg" width="256" height="40">
</picture>

<h1>gemma-4-26B-A4B-it-NVFP4</h1>

</div>

[Model Zoo run guide](https://modelzoo.xylolabs.com/m/gemma-4-26b-a4b-it-nvfp4/) and [vllm-project/vllm](https://github.com/vllm-project/vllm)

NVFP4 (`compressed-tensors`, `nvfp4-pack-quantized`, group-16 FP4 E2M1) weights of [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) (`4d7ae4984b`), quantized with OBS/GPTQ across all 30 decoder layers. Vision and multimodal tensors, tied `embed_tokens`/`lm_head`, and routers remain in BF16.

## How to run

```bash
vllm serve Xylolabs/gemma-4-26B-A4B-it-NVFP4 --quantization compressed-tensors --max-model-len 32768 --max-num-batched-tokens 4096
```

This command starts in vLLM 0.35.0rc1.dev1031 on one NVIDIA DGX Spark.

## Accuracy

KL divergence and top-1 agreement with BF16 over 80 WikiText-2, 39 chat and 40 held-out windows of 512 tokens, using the weight scales that vLLM applies.

| Quant | Size | WikiText-2 KL | Chat KL | Held-out KL | Mean KL | Top-1 | Answers |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Xylolabs NVFP4 (W4A16)** | 16.42 GB | 0.72982 | 0.94142 | 0.81350 | 0.82825 | 72.08% | 7/7 (BF16 7/7) |

On plain text, even the BF16 model's perplexity is 883 on WikiText-2 and 280 on the held-out text, so that test says little about this chat model. The chat test below gives the perplexity on the BF16 model's own answers to 24 chat questions (4,034 tokens), with vLLM 0.35.0rc1.dev1031 on one NVIDIA DGX Spark. Lower is better, and BF16 itself reaches 1.067.

| Weights | Size | Perplexity on chat answers | Above BF16 |
|---|---:|---:|---:|
| **Xylolabs NVFP4** | 16.42 GB | 1.150 | +7.8% |
| BF16 | 51.61 GB | 1.067 | - |

With 4-bit activations as well, this file reached only 1.234.

Other quants and raw numbers: [BENCHMARKS.md](./BENCHMARKS.md) · [accuracy-by-size.csv](./accuracy-by-size.csv)

<img src="https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-NVFP4/resolve/main/accuracy-mean-kl-dark.png" alt="Mean KL divergence by file size">

<img src="https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-NVFP4/resolve/main/accuracy-top1-dark.png" alt="Top-1 agreement by file size">

## License and notices

Licensed under `apache-2.0` (see [LICENSE](./LICENSE) and [NOTICE](./NOTICE)). Quantized from the upstream Apache-2.0 checkpoint at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`.

## Updates

- 2026-12-24: Replaced the weights. Layers that vLLM merges share one scale, and the files have no activation scales.

---

<!-- verbatim -->
See the upstream model card at [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it).
<!-- /verbatim -->
