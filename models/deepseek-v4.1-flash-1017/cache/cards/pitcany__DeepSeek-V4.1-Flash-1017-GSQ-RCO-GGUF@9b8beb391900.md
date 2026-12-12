---
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
library_name: gguf
license: mit
tags:
  - gguf
  - mirror
  - deepseek
  - gsq
  - rco
---

# DeepSeek-V4.1-Flash-1017 GSQ-RCO GGUF (mirror)

This repository is a backup mirror. It holds three GGUF builds by IST-DASLab, copied byte for byte.
The authors, the method and the results are in the original repositories:

- [ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF)
- [ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF)

License: MIT, the license of the base model (see `LICENSE`).

## Contents

| Path | Source (repository @ commit) | Size |
|---|---|---|
| `IQ2_XXS-legacy/` (4 backbone shards + `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf`) | GSQ-RCO-GGUF @ `85d6710fd54b` (2026-10-25) | 249 GB |
| `IQ2_XS-legacy/` (4 backbone shards; the 2.25 bpw build, uses the Engram file in `IQ2_XXS-legacy/`) | GSQ-RCO-GGUF @ `85d6710fd54b` (2026-10-25) | 155 GB |
| `Coder-IQ2_XXS/` (5 backbone shards, 192 of 384 experts per layer) | GSQ-RCO-Coder-GGUF @ `54229d38d588` | 72 GB |
| `mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf` | GSQ-RCO-Coder-GGUF @ `54229d38d588` | 0.97 GB |
| `expert-selection/` | GSQ-RCO-Coder-GGUF @ `54229d38d588` | small |
| `convert_ds41_upstream.py`, `chat_template.jinja`, `exp_probs_b_vl.f32`, `tensor-allocation/` | GSQ-RCO-GGUF @ `65d53bc8be65` | small |

`SHA256SUMS` lists the sha256 of every model file. Each value equals the LFS sha256 of the source file at the commit above.

## The legacy layout

`IQ2_XXS-legacy/` and `IQ2_XS-legacy/` are the IQ2_XXS (2.00 bpw) and IQ2_XS (2.25 bpw) builds in the layout from before 2026-10-27: 4 backbone shards and a separate Engram file.
The Strata engine reads this layout. `IQ2_XS-legacy/` has no Engram file of its own: link or copy `IQ2_XXS-legacy/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` into it. llama.cpp (b11870 and newer) does not.

To get the current llama.cpp layout, run the converter of the original authors on a copy of the folder.
The converter changes the Engram file in place, so do not run it on a folder that another engine still uses.

```sh
cp -r IQ2_XXS-legacy /path/to/work && cp convert_ds41_upstream.py chat_template.jinja exp_probs_b_vl.f32 /path/to/work/
cd /path/to/work && python3 convert_ds41_upstream.py .
```

The converted Engram file is also shard 6 of the Coder build.

## The Coder build

The Coder build needs the converted (current) Engram file as shard 6:

```sh
ln -s /path/to/work/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf \
  Coder-IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00006-of-00006.gguf
llama-server -m Coder-IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf -ngl 99
```
