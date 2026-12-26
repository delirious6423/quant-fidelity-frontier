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

A 22.01 GB Q4_K_M GGUF of [Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B) for llama.cpp. It picks the same next token as the BF16 model 93.2% of the time.

[Model Zoo run guide](https://modelzoo.xylolabs.com/m/ornith-1.5-35b-a3b-gguf/)

## Quickstart with agents

Give your coding agent this prompt:

```text
Run https://huggingface.co/Xylolabs/Ornith-1.5-35B-A3B-GGUF in llama.cpp. Follow "Slowstart for humans" on its card.
```

## Slowstart for humans

Use llama.cpp commit `cd959bae99ff4bed22bef2604f45241c09bbb8c8` or later.

```sh
llama-cli -hf Xylolabs/Ornith-1.5-35B-A3B-GGUF:Q4_K_M --jinja -c 8192 -ngl 99
```

- `llama-server` takes the same flags.
- Use CPU offload for 32K context on a 24 GB GPU. A 32 GB GPU fits 128K context.

## Accuracy

<img src="https://huggingface.co/Xylolabs/Ornith-1.5-35B-A3B-GGUF/resolve/main/accuracy-mean-kl-dark.png" alt="Mean KL divergence by file size">

<img src="https://huggingface.co/Xylolabs/Ornith-1.5-35B-A3B-GGUF/resolve/main/accuracy-top1-dark.png" alt="Top-1 agreement by file size">

Lower KL means closer to Transformers BF16 on English and Korean text. Top-1 is how often next-token predictions match.

| GGUF | Size | Mean KL | Mean Top-1 | English KL | English Top-1 | Korean KL | Korean Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Xylolabs Q4_K_M** | 22.01 GB | 0.0299 | 93.2% | 0.0320 | 92.6% | 0.0278 | 93.9% |

Other publishers' files, texts and method: [BENCHMARKS.md](./BENCHMARKS.md).

## Changelog

- 2026-12-06. Rebuilt the 22.01 GB Q4_K_M GGUF with block OBS/GPTQ.

## License

[MIT License](./LICENSE). See [NOTICE](./NOTICE) for source-family attribution and [APACHE_LICENSE](./APACHE_LICENSE) for the retained Apache 2.0 terms. Converted to GGUF and quantized.

## Citation

```bibtex
@misc{ornith_1_5, title = {{Ornith-1.5}: From Self-Scaffolding to Self-Improvement}, url = {https://ornith.ai/ornith_1_5.html}, author = {{Ornith Team}}, year = {2026} }
```
