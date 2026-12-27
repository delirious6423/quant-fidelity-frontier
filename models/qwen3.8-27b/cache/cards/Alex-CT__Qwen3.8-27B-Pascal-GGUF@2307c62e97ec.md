---
license: apache-2.0
base_model:
- Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
- gguf
- llama.cpp
- pascal
- mtp
- qwen3.8
---

# Qwen3.8-27B for NVIDIA Pascal

[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) quantized by Alex_C.T for NVIDIA Pascal cards: Quadro P-series, GTX 10-series and
Tesla P-series. Weights are in formats that run on the 8-bit integer unit of these cards (DP4A). The draft head is inside the model file,
and the projector lets the model see images.

It needs the fork **[llama.cpp-pascal](https://github.com/AlexSkellington/llama.cpp-pascal)**. It is not made for or tested with
the original llama.cpp.

## Files

| File | Size | What it is |
|---|---|---|
| `Qwen3.8-27B-Pascal-IQ4_XS.gguf` | 15.5 GB | the model with its draft head |
| `mmproj-Qwen3.8-27B-Pascal-Q8_0.gguf` | 0.5 GB | projector for images |

27B, dense. IQ4_XS for 93 % of the weights, the output head included, quantized with GPTQ. Q8_0 for the word embeddings and the key and value projections. It fits on two 16 GB cards.

## Start

```bash
hf download Alex-CT/Qwen3.8-27B-Pascal-GGUF --local-dir ./Qwen3.8-27B

./bin/llama-server -m ./Qwen3.8-27B/Qwen3.8-27B-Pascal-IQ4_XS.gguf \
    --mmproj ./Qwen3.8-27B/mmproj-Qwen3.8-27B-Pascal-Q8_0.gguf \
    -ngl 99 -sm tensor --fit on -c 0 -np 4 --spec-type draft-mtp --port 8080
```

`-sm tensor` splits every layer over two cards. Leave it out with one card. Then open `http://localhost:8080`.

## How close it is to the original

KL divergence (KLD) against the unquantized BF16 model: 0 means the same probabilities for the next word. Lower is better.

| Text | Tokens | Old file, mean | This file, mean | Change | This file, median | Same first choice |
|---|---|---|---|---|---|---|
| Real chats | 20475 | 0.1107 | **0.0832** | -25 % | 0.0073 | 93.0 % |
| Code | 24570 | 0.0130 | **0.0124** | -5 % | 0.0005 | 97.1 % |
| Wikipedia | 8190 | 0.0149 | **0.0161** | +8 % | 0.0057 | 94.7 % |

Old file: t56gu, December 8. Both files with the same texts and settings: context 8192, the second half of each section is scored, K and V cache in
IQ4_NL as in daily use. A few tokens with a very different guess raise the mean a lot, so the median says more about the usual word.

## Speed

One chat, a prompt of about 7,650 tokens, 400 tokens written with the draft head. Median of three first answers, each after a fresh start.
Writing speed depends on the text.

| Cards | Reading | Writing |
|---|---|---|
| 2 x Quadro P6000 (24 GB, overclocked) | 641 tokens/s | 64.2 tokens/s |
| 2 x Quadro P5000 (16 GB, overclocked) | 521 tokens/s | 47.5 tokens/s |

## License and thanks

Apache-2.0, like the base model. Base model by the Qwen team. Importance matrix for the quantization from Unsloth.
