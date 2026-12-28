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
  <img class="mx-auto" alt="Xylolabs" src="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg" width="256" height="40">
</picture>
<h1>Qwen3.8-27B GGUF</h1>
</div>

[Model Zoo run guide](https://modelzoo.xylolabs.com/m/qwen3.8-27b-gguf/) and [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)

GGUF quants of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) for llama.cpp b12343 or later, on CUDA, Metal or CPU.

## Quickstart with agents

Give your coding agent this prompt:

```text
Run https://huggingface.co/Xylolabs/Qwen3.8-27B-GGUF in llama.cpp. Follow "Slowstart for humans" on its card.
```

## Slowstart for humans

```sh
llama-server -hf Xylolabs/Qwen3.8-27B-GGUF:Q5_K_M --jinja -c 8192 -ngl 99
```

It takes text and images. Add `--chat-template-kwargs '{"enable_thinking":false}'` to answer without reasoning.

## MTP

The files from Q2_K to Q8_0 include the MTP head. It is off by default; turn it on with llama.cpp b13589 or later:

```sh
llama-server -hf Xylolabs/Qwen3.8-27B-GGUF:Q4_K_M --no-mmproj --jinja -c 8192 -ngl 99 --spec-type draft-mtp --spec-draft-n-max 3
```

On an NVIDIA H200, Q4_K_M runs at 90 tok/s with plain decoding and 1.66x as fast with MTP ([details](BENCHMARKS.md#mtp-speed)). Greedy output can differ from plain decoding, because the target's logits shift with batch size.

## Accuracy

|Quant|Size|WikiText-2 KL|Held-out KL|Chat KL|
|---|---:|---:|---:|---:|
|**Xylolabs Q8_0**|29.047 GB|0.000867|0.001067|0.002304|
|**Xylolabs Q6_K**<br>**Xylolabs Q5_K_M**|24.168 GB<br>19.869 GB|0.001277<br>0.003144|0.002040<br>0.006067|0.002421<br>0.006818|
|**Xylolabs Q4_K_M**<br>**Xylolabs Q4_K_S**\*|16.564 GB<br>15.342 GB|0.007451<br>0.011513|0.018714<br>0.027577|0.014151 †<br>0.017392 †|
|**Xylolabs IQ4_XS-imat**\*<br>**Xylolabs Q3_K_M**\*|15.309 GB<br>13.142 GB|0.017617<br>0.024496|0.032699<br>0.061258|0.032862<br>0.035113 †|
|**Xylolabs IQ3_M**\*<br>**Xylolabs IQ3_S**\*|12.595 GB<br>12.041 GB|0.027598<br>0.034623|0.066934<br>0.080145|0.039330 †<br>0.049603 †|
|**Xylolabs Q2_K**\*<br>**Xylolabs IQ2_S**\*|9.949 GB<br>8.423 GB|0.083321<br>0.149495|0.182746<br>0.265675|0.106677 †<br>0.219568|
|**Xylolabs IQ2_XS**\*<br>**Xylolabs IQ2_XXS**\*|7.626 GB<br>7.206 GB|0.208699<br>0.252642|0.356363<br>0.422744|0.341042<br>0.416447|
|**Xylolabs IQ1_M**\*<br>**Xylolabs IQ1_S**\*|6.729 GB<br>6.192 GB|0.347792<br>0.507723|0.524734<br>0.706863|0.459252<br>0.752243|

\* Below 4.5 bpw; intended for memory-limited setups.

† Calibration text overlaps the chat test text; compare these files on WikiText-2 and held-out.

All files and comparisons: [BENCHMARKS.md](./BENCHMARKS.md)

![Mean KL across three texts by quant size](accuracy-mean-kl-dark.png)

![Top-1 agreement by quant size](accuracy-top1-dark.png)

## Hardware

|Memory|File|Context|
|---|---|---:|
|12 GB|`IQ2_XS` (7.6 GB)|32K|
|16 GB|`IQ3_S` (12.0 GB)|32K|
|24 GB|`Q5_K_M` (19.9 GB)|32K|
|32 GB|`Q6_K` (24.2 GB)|64K|
|48 GB and up|`Q8_0` (29.0 GB)|256K|

Each file is the one with the lowest mean KL that fits with its KV cache, the image projector and 1 GB of buffers.

## License

Apache License 2.0, copied in `LICENSE`. We converted the weights to GGUF and quantized them.

