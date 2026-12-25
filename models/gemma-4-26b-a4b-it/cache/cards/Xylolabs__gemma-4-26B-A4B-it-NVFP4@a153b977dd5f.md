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

The 17.14 GB of `compressed-tensors` weights for [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) (`4d7ae4984b`) use group-16 NVFP4 for the experts, per-row FP8 for attention and the dense MLP, and BF16 for vision, embeddings, the tied output head and routers.

## Quickstart with agents

Give your coding agent this prompt:

```text
Run https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-NVFP4 in vLLM. Follow "Slowstart for humans" on its card.
```

## Slowstart for humans

```bash
vllm serve Xylolabs/gemma-4-26B-A4B-it-NVFP4 --quantization compressed-tensors --max-model-len 32768 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.8
```

This command starts in vLLM 0.35.0rc1.dev1031 on one NVIDIA DGX Spark. The last option leaves memory to the CPU, which shares it with the GPU there; on a GPU with its own memory you can leave it out.

## Accuracy

Each cell shows KL and top-1 agreement with BF16, measured in fp32 on NVIDIA H200. WikiText-2 and held-out text are scored in model turns.

| Quant | Size | Own answers | English | Korean | WikiText-2 | Held-out |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Xylolabs NVFP4** | 17.14 GB | 0.02561 / 96.60% | 0.02574 / 96.62% | 0.02550 / 96.57% | 0.04690 / 93.36% | 0.03360 / 94.46% |

[BENCHMARKS.md](./BENCHMARKS.md) · [accuracy-by-size.csv](./accuracy-by-size.csv)

<img src="https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-NVFP4/resolve/main/accuracy-mean-kl-dark.png" alt="KL on own answers by weight size">

<img src="https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-NVFP4/resolve/main/accuracy-top1-dark.png" alt="Top-1 on own answers by weight size">

## License and notices

Licensed under `apache-2.0` (see [LICENSE](./LICENSE) and [NOTICE](./NOTICE)). Quantized from the upstream Apache-2.0 checkpoint at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`.

## Changelog

- 2026-12-25: The dense MLP is in FP8 instead of NVFP4 (0.23 GB more), and the experts were calibrated again with the model's start token.

---

<!-- verbatim -->
See the upstream model card at [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it).
<!-- /verbatim -->
