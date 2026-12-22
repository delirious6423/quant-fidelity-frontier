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

> **This repo does not start in current vLLM.** Known issue (2026-12-23): its quantization config does not match vLLM's layer names. Some layers were also saved with separate scales that vLLM merges. A corrected build is coming. Until then, use the original [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) or our [GGUF files](https://huggingface.co/Xylolabs/Qwen3.8-27B-GGUF).

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg">
  <img class="mx-auto" alt="Xylolabs" src="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg" width="256" height="40">
</picture>

<h1>Qwen3.8-27B-NVFP4</h1>

</div>

NVFP4 (`ModelOpt`, group-16 FP4 E2M1) weights of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), quantized with OBS/GPTQ.

## Accuracy

Measured on NVIDIA H200 (PyTorch, `transformers 5.27.0`, W4A16) against BF16 across WikiText-2, chat, and held-out text.

| Quant | Size | WikiText-2 KL | top-1 | Chat KL | top-1 | Held-out KL | top-1 | Answer check |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Xylolabs NVFP4** | 20.59 GB | 0.017965 | 94.30% | 0.044054 | 93.02% | 0.029068 | 93.94% | 7/7 |

All files and comparisons: [BENCHMARKS.md](./BENCHMARKS.md)

<img src="https://huggingface.co/Xylolabs/Qwen3.8-27B-NVFP4/resolve/main/accuracy-mean-kl-dark.png" alt="Mean KL divergence by quant file size">

<img src="https://huggingface.co/Xylolabs/Qwen3.8-27B-NVFP4/resolve/main/accuracy-top1-dark.png" alt="Top-1 agreement by quant file size">

## License and notices

Licensed under `apache-2.0` (see `LICENSE`). Weights converted and quantized from [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).

---

<!-- verbatim -->
See the upstream model card at [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).
<!-- /verbatim -->
