---
license: apache-2.0
base_model:
- Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: transformers
pipeline_tag: text-generation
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

Full-Hessian Block-OBS + Intra-Block GPTQ ModelOpt NVFP4 release of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (`37561816`), 400 quantized linear projections (`72.71%` Full-H MSE reduction vs RTN; W4A4 3-text mean KL `0.0756` vs `0.0818` same-size rival).

## How to run

Load `Xylolabs/Qwen3.8-27B-NVFP4` with a runtime version supporting `Qwen/Qwen3.8-27B`.

## Accuracy

All metrics are measured against the full-GPU BF16 reference (`0.000000` self-KL control).

| Quant | Size | WikiText-2 KL | top-1 | Chat KL | top-1 | Held-out KL | top-1 | Answer check |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Xylolabs NVFP4** | 20.59 GB | 0.017965 | 94.30% | 0.044054 | 93.02% | 0.029068 | 93.94% | 7/7 |

All files and rivals: [BENCHMARKS.md](./BENCHMARKS.md)

<img src="https://huggingface.co/Xylolabs/Qwen3.8-27B-NVFP4/resolve/main/accuracy-mean-kl-dark.png" alt="Mean KL divergence by quant file size">

<img src="https://huggingface.co/Xylolabs/Qwen3.8-27B-NVFP4/resolve/main/accuracy-top1-dark.png" alt="Top-1 agreement by quant file size">

## License and notices

Licensed under `apache-2.0` (see `LICENSE`). Weights converted and quantized from [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).

## Updates

- 2026-12-07: Published quantized weights, full-GPU BF16 KL metrics, CSV, and dark charts.

---

<!-- verbatim -->
See the upstream model card at [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).
<!-- /verbatim -->
