---
license: apache-2.0
base_model:
- Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: gguf
pipeline_tag: image-text-to-text
language:
- en
- ko
tags:
- gguf
- llama-cpp
- quantized
- qwen38
---
<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg">
  <img class="mx-auto" alt="Xylolabs" src="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg" width="256" height="40">
</picture>
<h1>Qwen3.8-27B GGUF</h1>
</div>

[Model Zoo run guide](https://modelzoo.xylolabs.com/m/qwen3.8-27b-gguf/) and [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)

GGUF quants of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) for llama.cpp, on CUDA, Metal or CPU.

## How to run

Use llama.cpp [b12343](https://github.com/ggml-org/llama.cpp/releases/tag/b12343) or later.

```sh
llama-cli -m Qwen3.8-27B-Q5_K_M.gguf --jinja -c 8192 -ngl 99
```

For image input, add a vision projector: `mmproj-Qwen3.8-27B-Q8_0.gguf` (0.629 GB) or `mmproj-Qwen3.8-27B-F16.gguf` (0.928 GB). Download it beside the language file.

```sh
llama-server -m Qwen3.8-27B-Q5_K_M.gguf --mmproj mmproj-Qwen3.8-27B-Q8_0.gguf --jinja -c 8192 -ngl 99
```

Add `--chat-template-kwargs '{"enable_thinking":false}'` to answer directly, without the reasoning pass. `llama-server` takes the same flags.

## Accuracy

The plots use WikiText-2 scores with the model's BF16 weights as the reference.

| Quant | Size | WikiText-2 KL | Held-out KL | Chat KL | Answers |
|---|---:|---:|---:|---:|---:|
| Q8_0 | 29.047 GB | 0.000867 | 0.001067 | 0.002304 |  |
| Q6_K | 24.168 GB | 0.001277 | 0.002040 | 0.002421 |  |
| Q5_K_M | 19.869 GB | 0.003144 | 0.006067 | 0.006818 |  |
| Q4_K_M | 16.564 GB | 0.007451 | 0.018714 | 0.014151 † | 33/33 + 7/7 |
| Q4_K_S * | 15.342 GB | 0.011513 | 0.027577 | 0.017392 † |  |
| IQ4_XS-imat * | 15.309 GB | 0.017617 | 0.032699 | 0.032862 |  |
| Q3_K_M * | 13.142 GB | 0.024496 | 0.061258 | 0.035113 † |  |
| IQ3_M * | 12.595 GB | 0.027598 | 0.066934 | 0.039330 † |  |
| IQ3_S * | 12.041 GB | 0.034623 | 0.080145 | 0.049603 † |  |
| Q2_K * | 9.949 GB | 0.083321 | 0.182746 | 0.106677 † |  |
| IQ2_S * | 8.423 GB | 0.149495 | 0.265675 | 0.219568 | 33/33 + 7/7 |
| IQ2_XS * | 7.626 GB | 0.208699 | 0.356363 | 0.341042 | 31/33 + 7/7 |
| IQ2_XXS * | 7.206 GB | 0.252642 | 0.422744 | 0.416447 | 29/33 + 6/7 |
| IQ1_M * | 6.729 GB | 0.347792 | 0.524734 | 0.459252 | 31/33 + 7/7 |
| IQ1_S * | 6.192 GB | 0.507723 | 0.706863 | 0.752243 | 22/33 + 5/7 |

\* Below 4.5 bpw; intended for memory-limited setups.

† Calibration text overlaps the chat test text; compare these files on WikiText-2 and held-out.

Answers count right replies to 33 direct and 7 thinking questions (measured for Q4_K_M and the IQ1 and IQ2 files); BF16 gets 33 + 7. All files and comparisons: [BENCHMARKS.md](./BENCHMARKS.md)

<img src="https://huggingface.co/Xylolabs/Qwen3.8-27B-GGUF/resolve/main/accuracy-mean-kl-dark.png" alt="Mean KL divergence by quant size">

<img src="https://huggingface.co/Xylolabs/Qwen3.8-27B-GGUF/resolve/main/accuracy-top1-dark.png" alt="Top-1 agreement by quant size">

## Changelog

- 2026-12-20. Rebuilt IQ2_S, IQ2_XS and IQ2_XXS and added IQ1_M and IQ1_S. All five use a new importance matrix and GPTQ for the MLP and full-attention weights.
- 2026-12-06. Rebuilt Q5_K_M and Q6_K with OBS and GPTQ.
- 2026-12-02. Replaced IQ3_S and its importance matrix.

## License

Apache License 2.0, copied in `LICENSE`. We converted the weights to GGUF and quantized them.

