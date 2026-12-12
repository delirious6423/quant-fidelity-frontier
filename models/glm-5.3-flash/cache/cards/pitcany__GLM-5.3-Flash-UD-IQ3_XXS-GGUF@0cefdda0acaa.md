---
base_model: zai-org/GLM-5.3-Flash
base_model_relation: quantized
library_name: gguf
license: mit
tags:
  - gguf
  - mirror
---

# GLM-5.3-Flash UD-IQ3_XXS GGUF (mirror)

This repository is a backup mirror of the UD-IQ3_XXS build and the F16 vision projector, copied byte for byte from
[unsloth/GLM-5.3-Flash-GGUF](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF) at commit `a38483c8cd5d`.
The build recipe, the other sizes and the run instructions are in that repository.

Unsloth's published numbers for this build: 120.4 GB, top-1 81.63%, mean KL divergence 0.284 against BF16 (unsloth.ai/docs). On a 128 GB Mac it fits only with a small context (about 8K).

License: MIT, the license of the base model zai-org/GLM-5.3-Flash (see `LICENSE`).

## Contents

| Path | Size |
|---|---|
| `UD-IQ3_XXS/GLM-5.3-Flash-UD-IQ3_XXS-0000{1..4}-of-00004.gguf` | 120.4 GB |
| `mmproj-F16.gguf` | 1.1 GB |

`SHA256SUMS` lists the sha256 of every model file. Each value equals the LFS sha256 of the source file at the commit above.
