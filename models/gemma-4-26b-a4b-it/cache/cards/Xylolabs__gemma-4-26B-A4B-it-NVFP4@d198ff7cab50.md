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

NVFP4 [Gemma 4 26B A4B Instruct](https://huggingface.co/google/gemma-4-26B-A4B-it) weights for [vLLM](https://github.com/vllm-project/vllm). At 17.14 GB they score 0.0256 KL on BF16 answers, versus 0.0279 for NVIDIA at 18.79 GB.

[Model Zoo run guide](https://modelzoo.xylolabs.com/m/gemma-4-26b-a4b-it-nvfp4/)

## Quickstart with agents

Give your coding agent this prompt:

```text
Run https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-NVFP4 in vLLM. Follow "Slowstart for humans" on its card.
```

## Slowstart for humans

This runs on one NVIDIA DGX Spark with vLLM 0.35.0rc1.dev1031.

```bash
vllm serve Xylolabs/gemma-4-26B-A4B-it-NVFP4 --quantization compressed-tensors --max-model-len 32768 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.8
```

- Keep `--gpu-memory-utilization 0.8` on a DGX Spark. It is optional on a GPU with dedicated memory.

## Accuracy

<img src="https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-NVFP4/resolve/main/accuracy-mean-kl-dark.png" alt="KL on the BF16 model's answers by weight size">

<img src="https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-NVFP4/resolve/main/accuracy-top1-dark.png" alt="Top-1 on the BF16 model's answers by weight size">

Each score gives KL from BF16 (lower is better) and Top-1 (the share of matching token picks). The texts are the original model's English and Korean answers plus WikiText-2 and held-out text in model turns.

| Weights | Size (GB) | All answers | English answers | Korean answers | WikiText-2 | Held-out |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Xylolabs NVFP4** | 17.14 | **0.0256 / 96.6%** | 0.0257 / 96.6% | **0.0255 / 96.6%** | **0.0469 / 93.4%** | **0.0336 / 94.5%** |

Other publishers' files, texts and method: [BENCHMARKS.md](./BENCHMARKS.md).

## Hardware

The weights take 17.1 GB and the cache for one 32K context 1.6 GB. vLLM's buffers come on top, so plan for a 32 GB GPU.

## License

[Apache License 2.0](./LICENSE). See [NOTICE](./NOTICE).

## Changelog

2026-12-25: both weight shards replaced. The dense MLP uses FP8, adding 0.23 GB. The experts were recalibrated with the model's start token. KL on own answers 0.0351 to 0.0256. Download again if yours is older. [Before and after](./BENCHMARKS.md#replaced-files)

---

<!-- verbatim -->
See the upstream model card at [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it).
<!-- /verbatim -->
