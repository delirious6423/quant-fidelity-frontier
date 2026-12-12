---
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
library_name: gguf
license: other
tags:
  - gguf
  - mirror
---

# Qwen3.8-Flash-Next UD-Q4_K_XL GGUF (mirror)

This repository is a backup mirror of the UD-Q4_K_XL build and the F16 vision projector, copied byte for byte from
[unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) at commit `f5d175de2cf7`.
The build recipe, the other sizes and the run instructions are in that repository.

Unsloth's published numbers for this build: 111.3 GB, mean KL divergence 0.0469 and top-1 92.26% against BF16 (unsloth.ai/docs).

License: Qwen Community License 1.0 (see `LICENSE`, copied from Qwen/Qwen3.8-Flash-Next).

## Contents

| Path | Size |
|---|---|
| `UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-0000{1..4}-of-00004.gguf` | 111.3 GB |
| `mmproj-F16.gguf` | 0.9 GB |

`SHA256SUMS` lists the sha256 of every model file. Each value equals the LFS sha256 of the source file at the commit above.
