---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
tags:
- gguf
- mmproj
- llama.cpp
- gemma4
- vision
pipeline_tag: image-text-to-text
---

# Gemma 4 26B-A4B-it — vision projector (mmproj) "Q8_XL" GGUF

A smaller vision projector (mmproj) for **Gemma 4 26B-A4B-it** in llama.cpp, quantized from the official BF16 mmproj.
It works with any Gemma 4 26B-A4B-it based GGUF (official or fine-tuned) that uses the original vision tower.

| file | size | notes |
|---|---|---|
| `gemma-4-26B-A4B-it-mmproj-Q8_XL.gguf` | 0.78 GiB | this repo |
| official BF16 mmproj (for reference) | 1.11 GiB | |

## Why this exists

At the time of writing (December 2026), the major GGUF repositories for this model offered the mmproj only in
BF16 / F16 / F32, or as a plain Q8_0 with every eligible matrix quantized (ggml-org). No "XL"-equivalent was available,
i.e. a Q8_0 mmproj that keeps the most sensitive tensors in BF16, the way Unsloth's UD "K_XL" quants do for language
models. So this one was made.

## How it was made

Starting from the BF16 mmproj (same tensors and metadata as the official GGUF conversion):

- every 2-D BF16 matrix whose row length is a multiple of 32 -> **Q8_0**
- kept in **BF16**: `mm.input_projection` (the projection into the language model), and all tensors of the **first and last
  vision blocks** (`v.blk.0.*`, `v.blk.26.*`)
- also kept in BF16: the 27 `ffn_down` matrices (row length 4304 is not a multiple of the Q8_0 block size)
- unchanged F32 tensors: norms, patch embedding, position embedding

Result: 150 tensors Q8_0, 40 BF16, 166 F32. Every Q8_0 tensor dequantizes back to the BF16 original with cosine >= 0.99998.
Metadata is the official mmproj's, with `general.file_type` set to MOSTLY_Q8_0 and the base-model fields added.

## Quick comparison (llama.cpp, Gemma 4 26B-A4B-it based model, RTX 3090)

| mmproj | VRAM vs BF16 | answers identical to BF16 (greedy, 4 images x 2 questions) | mean text similarity to BF16 |
|---|---|---|---|
| BF16 | - | - | - |
| Q8_XL (this repo) | -340 MiB | 2 / 8 | 0.72 |
| plain Q8_0 (all eligible matrices) | -369 MiB | 1 / 8 | 0.63 |

Counts, colors and subject positions matched BF16 in all cases; differences were mostly wording, plus small text details.
This is a small test, not a benchmark.

## Usage

```
llama-server -m <gemma-4-26B-A4B-it based model>.gguf --mmproj gemma-4-26B-A4B-it-mmproj-Q8_XL.gguf
```

## License

The weights are derived from [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) and are
distributed under the Apache 2.0 license ([Gemma 4 license](https://ai.google.dev/gemma/docs/gemma_4_license)).
Modification: the BF16 tensors listed above were re-quantized to Q8_0; no weights were otherwise changed.
