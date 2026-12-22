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

> **This build can lose much accuracy in vLLM and SGLang.** Some layers were saved with separate scales that vLLM merges. A corrected build is coming. Until then, use the original [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) or our [GGUF files](https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-GGUF).

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg">
  <img class="mx-auto" alt="Xylolabs" src="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg" width="256" height="40">
</picture>

<h1>gemma-4-26B-A4B-it-NVFP4</h1>

</div>

NVFP4 (`compressed-tensors`, `nvfp4-pack-quantized`, group-16 FP4 E2M1) weights of [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) (`4d7ae4984b`, 2 shards, 16.423 GB), quantized with OBS/GPTQ across all 30 decoder layers. Vision and multimodal tensors, tied `embed_tokens`/`lm_head`, and routers remain in BF16.

## Accuracy

Measured on NVIDIA H200 (PyTorch, `transformers 5.27.0`, W4A16) against BF16 across WikiText-2, chat, and held-out text.

| Quant | Size | WikiText-2 KL | top-1 | Chat KL | top-1 | Held-out KL | top-1 | Answer check |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Xylolabs NVFP4** | 16.423 GB | 0.655534 | 72.27% | 0.359575 | 84.17% | 0.771440 | 75.63% | 40/40 (0 lost) |

Full W4A4 results and baseline comparisons: [BENCHMARKS.md](./BENCHMARKS.md) · [accuracy-by-size.csv](./accuracy-by-size.csv)

<img src="https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-NVFP4/resolve/main/accuracy-mean-kl-dark.png" alt="Mean KL divergence by checkpoint size">

<img src="https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-NVFP4/resolve/main/accuracy-top1-dark.png" alt="Top-1 agreement by checkpoint size">

## License and notices

Licensed under `apache-2.0` (see [LICENSE](./LICENSE) and [NOTICE](./NOTICE)). Quantized from the upstream Apache-2.0 checkpoint at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`.

---

<!-- verbatim -->
See the upstream model card at [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it).
<!-- /verbatim -->
