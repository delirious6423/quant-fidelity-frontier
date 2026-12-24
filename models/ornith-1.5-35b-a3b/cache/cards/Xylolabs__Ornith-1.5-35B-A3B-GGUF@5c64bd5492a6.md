---
license: mit
base_model:
- ornith-ai/Ornith-1.5-35B-A3B
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
language:
- en
- ko
tags:
- gguf
- llama-cpp
- quantized
- ornith
---

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg">
  <img class="mx-auto" alt="Xylolabs" src="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg" width="256" height="40">
</picture>

<h1>Ornith-1.5-35B-A3B GGUF</h1>

</div>

[Model Zoo run guide](https://modelzoo.xylolabs.com/m/ornith-1.5-35b-a3b-gguf/) and [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)

GGUF quants of [ornith-ai/Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B) for llama.cpp, on CUDA, Metal or CPU.

## Quickstart with agents

Give your coding agent this prompt:

```text
Run https://huggingface.co/Xylolabs/Ornith-1.5-35B-A3B-GGUF in llama.cpp. Follow "Slowstart for humans" on its card.
```

## Slowstart for humans

Use llama.cpp commit `cd959bae99ff4bed22bef2604f45241c09bbb8c8` or later.

```sh
llama-cli -m Ornith-1.5-35B-A3B-Q4_K_M.gguf --jinja -c 8192 -ngl 99
```

`llama-server` takes the same flags.

## Accuracy

Mean KL and top-1 agreement use the same Transformers BF16 reference on English and Korean text.

| Provider | Quant | Size | Mean KL | Top-1 | English KL | Top-1 | Korean KL | Top-1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Xylolabs | **Xylolabs Q4_K_M** | 22.01 GB | 0.029864 | 93.21% | 0.031958 | 92.56% | 0.027769 | 93.85% |

All files and comparisons: [BENCHMARKS.md](./BENCHMARKS.md)

See [accuracy-by-size.csv](./accuracy-by-size.csv) for all publishers' scores.

![Ornith-1.5-35B-A3B-GGUF mean KL divergence](accuracy-mean-kl-dark.png)

![Ornith-1.5-35B-A3B-GGUF top-1 accuracy](accuracy-top1-dark.png)

## Hardware

| Memory | File | Context |
|---|---|---:|
| 24 GB | offload | 32K |
| 32 GB | `Ornith-1.5-35B-A3B-Q4_K_M.gguf` (22.0 GB) | 128K |

## Changelog

- 2026-12-06. Rebuilt the 22.01 GB Q4_K_M GGUF with block OBS/GPTQ.

## License

MIT License, copied in `LICENSE`. We converted the weights to GGUF and quantized them.

## Citation

Use the citation provided by the [original Ornith model card](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B):

```bibtex
@misc{ornith_1_5, title = {{Ornith-1.5}: From Self-Scaffolding to Self-Improvement}, url = {https://ornith.ai/ornith_1_5.html}, author = {{Ornith Team}}, year = {2026} }
```
