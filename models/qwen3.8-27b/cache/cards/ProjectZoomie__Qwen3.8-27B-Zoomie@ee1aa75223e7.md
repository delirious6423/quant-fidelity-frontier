---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
tags:
- zoomie
- compressed-tensors
---

# Qwen3.8-27B for Zoomie

[Zoomie](https://github.com/dillon-blake/Zoomie) weight packs of Qwen3.8-27B
([Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) at `37561816e66b5b9153b1b64c10968c18c1e6f4a0`), one folder per
variant. Each variant's folder holds a `model.zoomie`, the checkpoint it was made from recorded
without weights, its recipe and a card with its recipe, its model check and the `build.toml` that
builds from it (`[model] pack` with `path` set to the folder).

| Folder | Variant | Pack |
|---|---|---|
| [`nvfp4/`](nvfp4/README.md) | NVFP4 | 17.13 GiB |
| [`nvfp4-compact/`](nvfp4-compact/README.md) | NVFP4-Compact | 14.44 GiB |

## Speculative decoding

A drafter proposes several tokens at a time for the model to check, which makes a build faster. It
goes with any variant above. Its folder holds a `drafter.zoomie`, the checkpoint it was made from
recorded without weights, and a card with its authors, its licence and the `build.toml` table that
adds it.

| Folder | Drafter | Pack |
|---|---|---|
| [`dflash2/`](dflash2/README.md) | DFlash 2 | 1.57 GiB |
