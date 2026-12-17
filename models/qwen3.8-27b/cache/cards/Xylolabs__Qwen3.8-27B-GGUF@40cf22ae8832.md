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

GGUF quants of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) for llama.cpp, on CUDA, Metal or CPU.

## How to run

Use llama.cpp commit `cd959bae99ff4bed22bef2604f45241c09bbb8c8` or later.

```sh
llama-cli -m Qwen3.8-27B-Q5_K_M.gguf --jinja -c 8192 -ngl 99
```

For image input, add a vision projector: `mmproj-Qwen3.8-27B-F16.gguf` (0.928 GB) or the smaller `mmproj-Qwen3.8-27B-Q8_0.gguf` (0.629 GB). Download it beside the language file.

```sh
llama-server -m Qwen3.8-27B-Q5_K_M.gguf --mmproj mmproj-Qwen3.8-27B-F16.gguf --jinja -c 8192 -ngl 99
```

Add `--chat-template-kwargs '{"enable_thinking":false}'` to answer directly, without the reasoning pass. `llama-server` takes the same flags.

## Accuracy

The plots use WikiText-2 scores with the model's BF16 weights as the reference.

| Quant | Size | WikiText-2 KL | Held-out KL | Chat KL | Answers |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Xylolabs Q8_0** | 29.047 GB | 0.000867 | 0.001067 | 0.002304 |  |
| **Xylolabs Q6_K** | 24.168 GB | 0.001277 | 0.002040 | 0.002421 |  |
| **Xylolabs Q5_K_M** | 19.869 GB | 0.003144 | 0.006067 | 0.006818 |  |
| **Xylolabs Q4_K_M** | 16.564 GB | 0.007451 | 0.018714 | 0.014151 † | 33/33 + 7/7 |
| **Xylolabs Q4_K_S** * | 15.342 GB | 0.011513 | 0.027577 | 0.017392 † |  |
| **Xylolabs IQ4_XS-imat** * | 15.309 GB | 0.017617 | 0.032699 | 0.032862 |  |
| **Xylolabs Q3_K_M** * | 13.142 GB | 0.024496 | 0.061258 | 0.035113 † |  |
| **Xylolabs IQ3_M** * | 12.595 GB | 0.027598 | 0.066934 | 0.039330 † |  |
| **Xylolabs IQ3_S** * | 12.041 GB | 0.034623 | 0.080145 | 0.049603 † |  |
| **Xylolabs Q2_K** * | 9.949 GB | 0.083321 | 0.182746 | 0.106677 † |  |
| **Xylolabs IQ2_S** * | 8.423 GB | 0.161391 | 0.288204 | 0.260688 | 32/33 + 7/7 |
| **Xylolabs IQ2_XS** * | 7.626 GB | 0.228062 | 0.386443 | 0.409120 | 30/33 + 7/7 |
| **Xylolabs IQ2_XXS** * | 7.206 GB | 0.285333 | 0.463031 | 0.421161 | 30/33 + 7/7 |

\* Below 4.5 bpw; intended for memory-limited setups.

† Calibration text overlaps the chat test text; compare these files on WikiText-2 and held-out.

Answers count right replies to 33 direct and 7 thinking questions (measured for Q4_K_M and the IQ2 files); BF16 gets 33 + 7. The IQ2 files leave out the MTP block. All files and comparisons: [BENCHMARKS.md](./BENCHMARKS.md)

<img src="./accuracy-mean-kl-dark.png" alt="Mean KL divergence by file size">

## Hardware

| Memory | File | Context |
|---|---|---:|
| 12 GB | `Qwen3.8-27B-IQ2_S.gguf` (8.4 GB) | 16K |
| 24 GB | `Qwen3.8-27B-Q4_K_M.gguf` (16.6 GB) | 32K |
| 32 GB | `Qwen3.8-27B-Q6_K.gguf` (24.2 GB) | 32K |
| 48 GB | `Qwen3.8-27B-Q8_0.gguf` (29.0 GB) | 128K |

## License

Apache License 2.0, copied in `LICENSE`. We converted the weights to GGUF and quantized them.

## Updates

- 2026-12-17: Added IQ2_S, IQ2_XS and IQ2_XXS, which leave out the MTP block, and the answer checks.
- 2026-12-17: Flagged the chat KL of the six files whose calibration text overlaps the chat test text.
