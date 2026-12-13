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

Full-Hessian Block-OBS + Intra-Block GPTQ `compressed-tensors` (`nvfp4-pack-quantized`) release of [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) (`4d7ae4984b`): 11,725 NVFP4 linear projections across all 30 decoder layers (attention, parallel dense MLP, and 128 routed MoE experts with unified `gate_proj`/`up_proj` `weight_global_scale` and `input_global_scale`) with all `356/356` vision/multimodal tensors, tied `embed_tokens`/`lm_head`, and routers preserved bit-exact BF16 (`78.52%` Full-H MSE reduction vs same-size RTN; W4A16 3-text mean KL `0.595516`, W4A4 `0.891120`).

## Checkpoint layout

Packaged in `compressed-tensors` `nvfp4-pack-quantized` format (`config.json` `quantization_config`, 2 shards, 47,648 tensors, `16.423 GB`): packed `uint8` NVFP4 weights, FP8 E4M3 `weight_scale`, FP32 `weight_global_scale` and `input_global_scale` on all 11,725 quantized decoder linears, and bit-exact BF16 vision/multimodal (`356/356`), tied `embed_tokens`/`lm_head`, routers, and norms. No external serving engine run is claimed; all accuracy receipts come from the in-process PyTorch evaluator below.

## Accuracy

Measured on a single NVIDIA H200 (SM90) in PyTorch with Hugging Face `transformers 5.27.0` (`final_logit_softcapping=30.0`) using in-process dequantized weights (W4A16) and software-emulated FP4 activation quantization hooks (W4A4), against the full-GPU PyTorch BF16 reference (`0.000000` self-KL control, `100.00%` top-1) on WikiText-2 (`80x512`), chat (`40x512`), and held-out multilingual/code/prose (`40x512`).

| Quant | Size | WikiText-2 KL | top-1 | Chat KL | top-1 | Held-out KL | top-1 | Answer check |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Xylolabs NVFP4** | 16.423 GB | 0.655534 | 72.27% | 0.359575 | 84.17% | 0.771440 | 75.63% | 40/40 (0 lost) |

W4A4 (software-emulated FP4 activations on SM90), full `33 + 7` answer check vs BF16 (`40/40`), `Q4_K_M` baseline comparison, and external checkpoint comparisons: [BENCHMARKS.md](./BENCHMARKS.md) · [accuracy-by-size.csv](./accuracy-by-size.csv)

<img src="https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-NVFP4/resolve/main/accuracy-mean-kl-dark.png" alt="Mean KL divergence by checkpoint size">

<img src="https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-NVFP4/resolve/main/accuracy-top1-dark.png" alt="Top-1 agreement by checkpoint size">

## License and notices

Licensed under `apache-2.0` (see [LICENSE](./LICENSE) and [NOTICE](./NOTICE)). Quantized from the upstream Apache-2.0 checkpoint at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`.

## Updates

- 2026-12-13: Published `Xylolabs/gemma-4-26B-A4B-it-NVFP4` (16.423 GB, 2 shards) with Full-Hessian Block-OBS + Intra-Block GPTQ + E4M3 scale refit + coordinate descent, bit-exact BF16 vision/multimodal weights (`356/356`), W4A16/W4A4 3-text KL benchmarks, canonical `33 + 7` answer checks (`40/40` W4A16 and `40/40` W4A4 vs BF16 `40/40`, `0` lost), CSV, dark charts, and `MANIFEST`.

---

<!-- verbatim -->
See the upstream model card at [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it).
<!-- /verbatim -->
