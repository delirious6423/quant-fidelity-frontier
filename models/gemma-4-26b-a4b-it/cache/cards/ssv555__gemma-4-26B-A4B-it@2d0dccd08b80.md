---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
tags: [gguf, llama.cpp, aisha, vision]
---
# gemma-4-26B-A4B-it (GGUF, UD-Q4_K_M)

Google Gemma 4 26B-A4B instruct, quantized to GGUF for llama.cpp, used by AISHA as a local model on the graphics card. This file records where the model comes from and what changed.

## Files

| File | What it is |
|---|---|
| `gemma-4-26B-A4B-it-UD-Q4_K_M.gguf` | the model, 16947541760 bytes, sha256 `3fe8edfbe12735dd612e450d3dca96bffd49a7eadabeb63fd1e9baf439000ec9` |
| `mmproj-gemma-4-26B-A4B-it-F16.gguf` | the vision projector, 1193058848 bytes, sha256 `e18de99443e4f6aad0632b8f3e5acc05b498747ca13f0474da4882c5e79c5d7d` |

## Origin

1. Base model: [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it), licence Apache-2.0 ([licence](https://ai.google.dev/gemma/docs/gemma_4_license)).
2. Quantization: UD-Q4_K_M and the F16 projector by Unsloth ([unsloth/gemma-4-26B-A4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)).

## Versions

### 1.0.0 — 2026-12-06

1. Weights unchanged; metadata `general.author = ssv555ssv` added to both files, every other field as in the Unsloth files.
2. The projector file is renamed from `mmproj-F16.gguf` to `mmproj-gemma-4-26B-A4B-it-F16.gguf`, as in the other ssv555 models.
