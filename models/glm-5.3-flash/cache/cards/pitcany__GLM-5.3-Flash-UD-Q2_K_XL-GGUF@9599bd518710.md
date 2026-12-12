---
base_model: zai-org/GLM-5.3-Flash
base_model_relation: quantized
library_name: gguf
license: mit
tags:
  - gguf
  - mirror
  - glm
  - unsloth
---

# GLM-5.3-Flash UD-Q2_K_XL GGUF (mirror)

This repository is a backup mirror of the UD-Q2_K_XL build and the F16 vision projector, copied byte for byte from
[unsloth/GLM-5.3-Flash-GGUF](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF) at commit `a38483c8cd5d`.
The build recipe, the other sizes and the run instructions are in that repository and on
[Unsloth's GLM-5.3-Flash page](https://unsloth.ai/docs/models/glm-5.3-flash).

Unsloth's published numbers for this build: 108.7 GB, top-1 accuracy 78.34%, mean KL divergence 0.380 against the full model.

License: MIT, the license of the base model zai-org/GLM-5.3-Flash (see `LICENSE`).

## Contents

| Path | Size |
|---|---|
| `UD-Q2_K_XL/GLM-5.3-Flash-UD-Q2_K_XL-0000{1..4}-of-00004.gguf` | 108.7 GB |
| `mmproj-F16.gguf` | 1.1 GB |

`SHA256SUMS` lists the sha256 of every model file. Each value equals the LFS sha256 of the source file at the commit above.
