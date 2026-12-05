---
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
language:
- en
- ko
tags:
- gguf
- gemma4
- moe
- mixed-precision
- quantbase
- qb-rolemix
---

# Gemma 4 26B-A4B-it · QB-RoleMix GGUF

A mixed-precision GGUF of [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it), made with our own quantization engine, QuantBase. The file is the same size as a uniform Q4 quant, but much closer to the original model.

| File | Size |
|---|---:|
| `gemma-4-26B-A4B-it-QB-RoleMix-Q4.gguf` | 15.39 GB |

## Results: original vs uniform Q4 vs QB-RoleMix

| | Original (BF16) | Uniform Q4 | **QB-RoleMix** |
|---|---:|---:|---:|
| GGUF size | 50.51 GB | 16.28 GB | **15.39 GB** |
| Logit KLD vs original ↓ | 0 | 0.1782 | **0.0420** |
| Top-1 token agreement | 100% | 85.3% | **93.1%** |
| Top-10 agreement | 100% | 77.8% | **89.7%** |
| Perplexity change | — | +13.4% | **+1.7%** |
| IFEval-50 prompts passed (strict) | 42 / 50 | 41 / 50 | **44 / 50** |
| IFEval-50 instructions passed (strict) | 67 / 76 | 66 / 76 | **69 / 76** |
| Original's 42 passes still passed | — | 39 / 42 | **42 / 42** |

- **KLD** and **top-k agreement** measure how close the model's output distribution is to the original on the same text.
- **IFEval** covers the first 50 prompts, run on all three GGUFs with the same settings (temperature 0).
- With 50 prompts, a gap of one or two passes is within noise. The clearer signal is that QB-RoleMix kept every prompt the original passed, while uniform Q4 lost three.

## Why it is better at the same size

Gemma 4 26B-A4B is a mixture-of-experts model. Each token uses only 8 of its 128 experts.

- The **experts** hold about 93% of the weights, but each token touches only a few of them. Lowering their bits costs little.
- The **shared path** (attention and the dense MLP) is only about 7% of the weights, but every token goes through it. Most of the error in a uniform Q4 quant comes from here.

So QB-RoleMix assigns bits by **role**, not evenly. The shared path is raised to 8-bit, and the expert down projections are lowered to pay for it. The total size stays at Q4.

## How it was quantized

QB-RoleMix uses standard GGUF quant types only, mixed per tensor role:

| Role | Uniform Q4 | QB-RoleMix |
|---|---|---|
| Attention | Q4_K | **Q8_0** |
| Dense MLP | Q4_K / Q5_0 | **Q8_0** |
| Expert down | Q5_0 | **Q4_0** |
| Expert gate/up, layers 0–27 | Q4_K | Q4_K |
| Expert gate/up, last 2 layers | Q4_K | **Q5_K** |
| Token embedding (also the output head) | BF16 | **Q6_K** |

The recipe was chosen by measuring each candidate against the original model (logit KLD and top-k agreement) in QuantBase, then packed straight into GGUF. The KLD, top-k, perplexity and IFEval numbers above were measured with the token embedding in BF16. In this file the token embedding is Q6_K; every other tensor is byte-identical to the measured file.

Gemma 4 ties its output head to the token embedding, so this table is read for every generated token. Kept in BF16 it slowed decoding a lot on some runtimes; Q6_K fixes that and saves 0.87 GB.

The expert down tensors have rows of 704 values. That is not a multiple of 256, so they cannot use K-quants. Uniform Q4 stores them as Q5_0; QB-RoleMix stores them one step lower, as Q4_0.

## Usage

This needs a llama.cpp build that supports Gemma 4.

```bash
llama-server -m gemma-4-26B-A4B-it-QB-RoleMix-Q4.gguf -c 8192 -ngl 99
```

This repo is text only: it includes no vision projector (`mmproj`).

## License

Apache 2.0, the same as the base model ([Gemma 4 license](https://ai.google.dev/gemma/docs/gemma_4_license)).
