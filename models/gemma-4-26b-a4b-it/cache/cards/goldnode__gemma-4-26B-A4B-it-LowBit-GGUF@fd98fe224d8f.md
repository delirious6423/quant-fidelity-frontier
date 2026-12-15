---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
quantized_by: goldnode
pipeline_tag: text-generation
tags:
- gguf
- imatrix
- low-bit
- llama.cpp
---

# gemma-4-26B-A4B-it low-bit GGUF

Every low-bit GGUF type of llama.cpp (17 types, nominally 1.6 to 4.5 bits per weight) for
[google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it), each with its measured quality against the original
weights.

They were made for testing while developing [tenslib](https://github.com/tenslib/tenslib) and
[tensrun](https://github.com/goldnode/tensrun): a file of every low-bit type, each made in a known way, to check that
every type loads and runs correctly. Outside testing they may not be particularly useful: at these bit counts the
output is a long way from the original's, and very far at the low end (see the table). For everyday use, a file of 4
bits or more from another GGUF repository of this model is the better choice.

The files are llama.cpp's own quantizations: they work wherever GGUF files do (llama.cpp and the programs built on it,
and tensrun).

These files hold the language model, for text. The original also reads images; llama.cpp keeps that part in a
separate projector file (`mmproj`), which is not here: use one from another GGUF repository of this model with them.

## Files

Smallest first.

| File | Type | Size | Average bits per weight | Mean KLD | 99th percentile KLD | Same top token | Perplexity |
|---|---|---:|---:|---:|---:|---:|---:|
| [gemma-4-26B-A4B-it-IQ1_S.gguf](./gemma-4-26B-A4B-it-IQ1_S.gguf) | IQ1_S | 8.29 GB | 2.63 | 6.7094 | 23.694 | 21.2% | 7332.160 |
| [gemma-4-26B-A4B-it-IQ1_M.gguf](./gemma-4-26B-A4B-it-IQ1_M.gguf) | IQ1_M | 8.67 GB | 2.75 | 6.3120 | 23.038 | 26.7% | 9561.425 |
| [gemma-4-26B-A4B-it-IQ2_XXS.gguf](./gemma-4-26B-A4B-it-IQ2_XXS.gguf) | IQ2_XXS | 9.30 GB | 2.95 | 6.8039 | 25.754 | 25.9% | 5257.772 |
| [gemma-4-26B-A4B-it-IQ2_XS.gguf](./gemma-4-26B-A4B-it-IQ2_XS.gguf) | IQ2_XS | 9.82 GB | 3.11 | 5.8886 | 24.326 | 30.1% | 17531.818 |
| [gemma-4-26B-A4B-it-IQ2_S.gguf](./gemma-4-26B-A4B-it-IQ2_S.gguf) | IQ2_S | 9.87 GB | 3.13 | 5.1918 | 21.509 | 32.4% | 28964.697 |
| [gemma-4-26B-A4B-it-IQ2_M.gguf](./gemma-4-26B-A4B-it-IQ2_M.gguf) | IQ2_M | 10.38 GB | 3.29 | 4.5312 | 19.974 | 34.8% | 16462.483 |
| [gemma-4-26B-A4B-it-Q2_K.gguf](./gemma-4-26B-A4B-it-Q2_K.gguf) | Q2_K | 10.58 GB | 3.35 | 4.6524 | 19.329 | 34.2% | 24127.307 |
| [gemma-4-26B-A4B-it-Q2_K_S.gguf](./gemma-4-26B-A4B-it-Q2_K_S.gguf) | Q2_K_S | 10.62 GB | 3.37 | 5.1352 | 21.471 | 33.1% | 9111.391 |
| [gemma-4-26B-A4B-it-IQ3_XXS.gguf](./gemma-4-26B-A4B-it-IQ3_XXS.gguf) | IQ3_XXS | 11.33 GB | 3.59 | 4.0293 | 19.403 | 38.9% | 17650.003 |
| [gemma-4-26B-A4B-it-IQ3_XS.gguf](./gemma-4-26B-A4B-it-IQ3_XS.gguf) | IQ3_XS | 11.64 GB | 3.69 | 3.5331 | 19.612 | 44.6% | 20596.981 |
| [gemma-4-26B-A4B-it-IQ3_S.gguf](./gemma-4-26B-A4B-it-IQ3_S.gguf) | IQ3_S | 12.22 GB | 3.87 | 3.3402 | 18.494 | 45.0% | 28611.995 |
| [gemma-4-26B-A4B-it-Q3_K_S.gguf](./gemma-4-26B-A4B-it-Q3_K_S.gguf) | Q3_K_S | 12.22 GB | 3.87 | 4.5836 | 23.426 | 38.2% | 30269.878 |
| [gemma-4-26B-A4B-it-IQ3_M.gguf](./gemma-4-26B-A4B-it-IQ3_M.gguf) | IQ3_M | 12.39 GB | 3.93 | 3.1117 | 19.173 | 47.0% | 69091.182 |
| [gemma-4-26B-A4B-it-Q3_K_M.gguf](./gemma-4-26B-A4B-it-Q3_K_M.gguf) | Q3_K_M | 13.29 GB | 4.21 | 4.2049 | 21.135 | 40.1% | 48238.779 |
| [gemma-4-26B-A4B-it-Q3_K_L.gguf](./gemma-4-26B-A4B-it-Q3_K_L.gguf) | Q3_K_L | 13.82 GB | 4.38 | 3.6646 | 20.126 | 44.3% | 31706.354 |
| [gemma-4-26B-A4B-it-IQ4_XS.gguf](./gemma-4-26B-A4B-it-IQ4_XS.gguf) | IQ4_XS | 13.92 GB | 4.41 | 2.4378 | 17.877 | 53.5% | 17508.354 |
| [gemma-4-26B-A4B-it-IQ4_NL.gguf](./gemma-4-26B-A4B-it-IQ4_NL.gguf) | IQ4_NL | 14.44 GB | 4.57 | 2.2492 | 17.030 | 55.0% | 18361.223 |

The original weights in BF16 have a perplexity of 22393.409 on the same text.

- **Average bits per weight:** the file's size over the model's 25.25 billion weights. It is above the
  type's nominal bits because llama.cpp's mix for each type keeps the token embeddings and a few sensitive tensors at
  higher precision; the smaller the model, the larger their share.
- **Mean KLD:** the KL divergence of each file's next-token distribution from the original's, averaged over every
  token of the text: 0 for the same distribution, larger the further they are.
- **99th percentile KLD:** the same at the worst 1% of tokens, where low-bit files go wrong.
- **Same top token:** how often the file's most likely next token is the original's.
- **Perplexity:** on the same text, for comparison with the original's.

## How they were made

1. [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) at commit `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, converted to BF16
   by llama.cpp's `convert_hf_to_gguf.py`.
2. The importance matrix (`gemma-4-26B-A4B-it.imatrix.gguf`, included) computed by `llama-imatrix` from the BF16 file over
   200 chunks of 512 tokens of a fixed extract of WikiText-103's training text (the first 600 KB of
   [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext) `wikitext-103-raw-v1`, CC BY-SA 4.0;
   sha256 `3d71e859502ec3c3dbc7139fec169857a555addc156e7dfd3828627ecd6c26ac`).
3. Each file made by `llama-quantize` from the BF16 file with that matrix, as llama.cpp's standard mix for its
   type. Nothing else is done to the weights.
4. Quality measured by `llama-perplexity` against the BF16 file over 100 chunks of 512 tokens of
   WikiText-2's test text (`wikitext-2-raw-v1`; sha256 `bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a`), which shares nothing with the
   calibration text.

llama.cpp at commit [`7bcbc04fbf47`](https://github.com/ggml-org/llama.cpp/tree/7bcbc04fbf4724eb864d05b706638eb5256cc434), built for the CPU.
With the importance matrix included, `llama-quantize` at that commit makes the same files again from the BF16
conversion; `SHA256SUMS` lists every file's sha256 to compare with.

## Licence

Apache-2.0, as the original model; a copy is in `LICENSE`. These files are quantizations of the original weights, changed only by quantization.
