---
base_model: zai-org/GLM-5.3-Flash
base_model_relation: quantized
library_name: gguf
license: mit
tags:
  - gguf
  - mirror
  - glm
  - maya
---

# GLM-5.3-Flash Maya-M GGUF (mirror)

This repository is a backup mirror of the Maya-M build and its vision files, copied byte for byte from
[peasantsmith/GLM-5.3-Flash-Maya-GGUF](https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF)
at commit `6f6c6a8394c3`. The build recipe, the other Maya sizes and the results are in that repository.
The engine is [Project Maya](https://github.com/mw00/project-maya).

License: MIT, the license of the base model zai-org/GLM-5.3-Flash (see `LICENSE`).
The DFlash2 drafter of the source repository has a different license and is not in this mirror.

## Contents

| Path | Size |
|---|---|
| `Maya-M/GLM-5.3-Flash-Maya-M-IQ2_S-0000{1..3}-of-00003.gguf` | 116.0 GB |
| `vision/mmproj-GLM-5.3-Flash-F16.gguf`, `vision/GLM-5.3-Flash-vocab.gguf` | 1.1 GB |

`SHA256SUMS` lists the sha256 of every model file. Each value equals the LFS sha256 of the source file at the commit above.
