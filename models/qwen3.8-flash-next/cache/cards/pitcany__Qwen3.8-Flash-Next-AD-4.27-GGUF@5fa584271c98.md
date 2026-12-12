---
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
library_name: gguf
license: other
tags:
  - gguf
  - mirror
---

# Qwen3.8-Flash-Next AD-4.27bpw GGUF (mirror)

This repository is a backup mirror of the AD-4.27bpw-Q4_K_M-M64 build and the F16 vision projector, copied byte for byte from
[AtomicChat/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/AtomicChat/Qwen3.8-Flash-Next-GGUF) at commit `84fd9c328d33`.
The build recipe, the other sizes and the run instructions are in that repository.

AtomicChat's published numbers for this build: KL divergence 0.0842, top-1 89.49%, perplexity ratio 1.026 (on AtomicChat's own reference; not comparable with other publishers' numbers).

License: as published by AtomicChat (see `LICENSE`, copied from the source repository).

## Contents

| Path | Size |
|---|---|
| `Qwen3.8-Flash-Next-AD-4.27bpw-Q4_K_M-M64-0000{1..3}-of-00003.gguf` | 94.5 GB |
| `mmproj-Qwen3.8-Flash-Next-F16.gguf` | 0.9 GB |

`SHA256SUMS` lists the sha256 of every model file. Each value equals the LFS sha256 of the source file at the commit above.
