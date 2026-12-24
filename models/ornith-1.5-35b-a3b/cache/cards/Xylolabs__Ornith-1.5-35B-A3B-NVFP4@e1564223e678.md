---
license: mit
base_model:
- ornith-ai/Ornith-1.5-35B-A3B
base_model_relation: quantized
library_name: transformers
pipeline_tag: image-text-to-text
tags:
- nvfp4
- modelopt
- fp8
- quantized
- ornith-1.5
---

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg">
  <img class="mx-auto" alt="Xylolabs" src="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg" width="256" height="40">
</picture>

<h1>Ornith-1.5-35B-A3B-NVFP4</h1>

</div>

[Model Zoo run guide](https://modelzoo.xylolabs.com/m/ornith-1.5-35b-a3b-nvfp4/) and [vllm-project/vllm](https://github.com/vllm-project/vllm)

NVFP4 (`ModelOpt MIXED_PRECISION`, W4A16 + FP8 attention) weights of [ornith-ai/Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B) (`10fbf86fed`, 5 shards, 23.420 GB), quantized with OBS/GPTQ. Routed and shared MoE experts and `lm_head` use NVFP4 (W4A16); attention projections use FP8; vision (`model.visual.*`), native MTP (`mtp.*`), embeddings, routers, and norms remain in BF16.

## Quickstart with agents

Give your coding agent this prompt:

```text
Run https://huggingface.co/Xylolabs/Ornith-1.5-35B-A3B-NVFP4 in vLLM. Follow "Slowstart for humans" on its card.
```

## Slowstart for humans

```bash
vllm serve Xylolabs/Ornith-1.5-35B-A3B-NVFP4 --max-model-len 32768 --max-num-seqs 64
```

This command starts in vLLM 0.35.0 on one NVIDIA H200. There, its perplexity is 11.5 on WikiText-2 (BF16: 11.4) and 14.7 on held-out text (BF16: 14.5).

## Accuracy

Measured on NVIDIA H200 (PyTorch, `transformers 5.27.0`, W4A16) against BF16 across WikiText-2, chat, and held-out text.

| Quant | Size | WikiText-2 KL | top-1 | Chat KL | top-1 | Held-out KL | top-1 | Answer check |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Xylolabs NVFP4** | 23.420 GB | 0.057174 | 89.70% | 0.080168 | 91.13% | 0.055544 | 91.17% | 39/40 |

Full rival comparison and FP8-activation attention parity: [BENCHMARKS.md](./BENCHMARKS.md) · [accuracy-by-size.csv](./accuracy-by-size.csv)

<img src="https://huggingface.co/Xylolabs/Ornith-1.5-35B-A3B-NVFP4/resolve/main/accuracy-mean-kl-dark.png" alt="Mean KL divergence by checkpoint size">

<img src="https://huggingface.co/Xylolabs/Ornith-1.5-35B-A3B-NVFP4/resolve/main/accuracy-top1-dark.png" alt="Top-1 agreement by checkpoint size">

## License and notices

Licensed under `mit` (see [LICENSE](./LICENSE), [UPSTREAM_QWEN_LICENSE](./UPSTREAM_QWEN_LICENSE), and [NOTICE](./NOTICE)). Quantized from the upstream MIT checkpoint at revision `10fbf86fed7ecee4a061f8b499a618f46001cac1`.

---

<!-- verbatim -->
See the upstream model card at [ornith-ai/Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B).
<!-- /verbatim -->
