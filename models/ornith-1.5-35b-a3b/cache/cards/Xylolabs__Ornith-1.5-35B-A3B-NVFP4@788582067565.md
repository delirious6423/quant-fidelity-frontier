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

NVFP4 weights of [Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B) for vLLM. Mean KL is 0.0643 versus 0.0804 for ornith-ai at the same 23.420 GB.

[Model Zoo run guide](https://modelzoo.xylolabs.com/m/ornith-1.5-35b-a3b-nvfp4/) and [vllm-project/vllm](https://github.com/vllm-project/vllm)

## Quickstart with agents

Give your coding agent this prompt:

```text
Run https://huggingface.co/Xylolabs/Ornith-1.5-35B-A3B-NVFP4 in vLLM. Follow "Slowstart for humans" on its card.
```

## Slowstart for humans

This command ran on one NVIDIA H200 with vLLM 0.35.0.

```bash
vllm serve Xylolabs/Ornith-1.5-35B-A3B-NVFP4 --max-model-len 32768 --max-num-seqs 64
```

## Accuracy

<img src="https://huggingface.co/Xylolabs/Ornith-1.5-35B-A3B-NVFP4/resolve/main/accuracy-mean-kl-dark.png" alt="Mean KL divergence by checkpoint size">

<img src="https://huggingface.co/Xylolabs/Ornith-1.5-35B-A3B-NVFP4/resolve/main/accuracy-top1-dark.png" alt="Top-1 agreement by checkpoint size">

Lower KL means W4A16 token probabilities are closer to upstream BF16 on WikiText-2, chat, and held-out multilingual text and code. Top-1 measures agreement on the most likely token.

| Checkpoint | Size | Mean KL | WikiText-2 KL | WikiText-2 Top-1 | Chat KL | Chat Top-1 | Held-out KL | Held-out Top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Xylolabs NVFP4** | 23.420 GB | **0.0643** | **0.0572** | **89.7%** | **0.0802** | **91.1%** | **0.0555** | **91.2%** |
| [ornith-ai NVFP4](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-NVFP4) | 23.420 GB | 0.0804 | 0.0794 | 87.0% | 0.0903 | 90.0% | 0.0716 | 89.2% |

Other publishers' files, texts and method: [BENCHMARKS.md](./BENCHMARKS.md).

## License

[MIT](./LICENSE), like the upstream checkpoint. See [UPSTREAM_QWEN_LICENSE](./UPSTREAM_QWEN_LICENSE) and [NOTICE](./NOTICE).

---

<!-- verbatim -->
See the upstream model card at [ornith-ai/Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B).
<!-- /verbatim -->
