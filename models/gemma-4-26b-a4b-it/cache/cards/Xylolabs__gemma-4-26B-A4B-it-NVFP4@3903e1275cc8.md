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

NVFP4 weights (`compressed-tensors`, 16.91 GB) of [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) (`4d7ae4984b`). The experts and the dense MLP layers of all 30 decoder layers use group-16 FP4, quantized with OBS/GPTQ. The attention layers use FP8 with one scale per row. Vision tensors, tied `embed_tokens`/`lm_head` and routers remain in BF16.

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

KL divergence and top-1 agreement with BF16, using the weight scales that vLLM applies. Chat answers are the BF16 model's own greedy replies to 120 questions, 60 in English and 60 in Korean (27,377 tokens); every file is scored on the same tokens.

| Quant | Size | Chat answers KL | Chat answers top-1 | Raw texts, mean KL | Answer check |
|---|---:|---:|---:|---:|---:|
| **Xylolabs NVFP4** | 16.91 GB | 0.0451 | 95.6% | 0.786 | 7/7 (BF16 7/7) |

Read the chat answers first: they show how close a file stays to what this model really writes. The raw texts are WikiText-2 and held-out prose and code as plain text without a question in front, and conversations with replies from another model. Even BF16 finds them very unlikely: its perplexity is 883 on WikiText-2, 280 on the held-out text and 521 on the conversations, against 1.08 on its own answers.

Other quants and raw numbers: [BENCHMARKS.md](./BENCHMARKS.md) · [accuracy-by-size.csv](./accuracy-by-size.csv)

<img src="https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-NVFP4/resolve/main/accuracy-mean-kl-dark.png" alt="KL divergence on chat answers by file size">

<img src="https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-NVFP4/resolve/main/accuracy-top1-dark.png" alt="Top-1 agreement on chat answers by file size">

## License and notices

Licensed under `apache-2.0` (see [LICENSE](./LICENSE) and [NOTICE](./NOTICE)). Quantized from the upstream Apache-2.0 checkpoint at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`.

## Updates

- 2026-12-24: Replaced the weights. The attention layers use FP8, and layers that vLLM merges share one scale.

---

<!-- verbatim -->
See the upstream model card at [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it).
<!-- /verbatim -->
