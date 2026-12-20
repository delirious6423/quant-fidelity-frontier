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

A mixed-precision GGUF of [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it), made with our own quantization engine, QuantBase. The download is **0.89 GB smaller than uniform Q4**. The evaluation build reduced KLD by **76.4%**.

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

The file sizes above refer to the downloads. KLD, token agreement, perplexity and IFEval were measured on the QB-RoleMix evaluation build before the final 0.87 GB size reduction. The download uses standard GGUF formats.

## Usage

This needs a llama.cpp build that supports Gemma 4.

```bash
llama-server -m gemma-4-26B-A4B-it-QB-RoleMix-Q4.gguf -c 8192 -ngl 99
```

This repo is text only: it includes no vision projector (`mmproj`).

## License

Apache 2.0, the same as the base model ([Gemma 4 license](https://ai.google.dev/gemma/docs/gemma_4_license)).
