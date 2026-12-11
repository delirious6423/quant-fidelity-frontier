---
license: apache-2.0
base_model:
- google/gemma-4-26B-A4B-it
base_model_relation: quantized
library_name: transformers
pipeline_tag: image-text-to-text
tags:
- tenstorrent
- tensix
- tt-metal
- ttnn
- tt-forge
- block-floating-point
- bfloat4_b
- bfloat8_b
- quantized
---

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg">
  <img class="mx-auto" alt="Xylolabs" src="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg" width="256" height="40">
</picture>

<h1>gemma-4-26B-A4B-it for Tenstorrent Tensix</h1>

[![Base model](https://img.shields.io/badge/base-google%2Fgemma--4--26B--A4B--it-blue)](https://huggingface.co/google/gemma-4-26B-A4B-it)
[![Formats](https://img.shields.io/badge/formats-BFP4%20%2F%20BFP8-5B2C83)](#folders)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](https://huggingface.co/Xylolabs/gemma-4-26B-A4B-it-Tenstorrent-Tensix/blob/main/LICENSE)
[![Code](https://img.shields.io/badge/code-tensix--bfp--gptq-black)](https://github.com/XylolabsInc/tensix-bfp-gptq/tree/5c52065fffec88021a0703a1bfe5266e4c674711)
[![Tenstorrent Tensix](https://img.shields.io/badge/Tenstorrent-Tensix-5B2C83)](https://docs.tenstorrent.com)

</div>

These weights from [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) are quantized for Tenstorrent Tensix NPUs, with each format in its own folder.

## Folders

| Folder | Formats | Size (GB, packed) | Mean KL to BF16 | Top-1 (%) |
| --- | --- | --- | --- | --- |
| **Xylolabs BFP4** `bfp4-packed/` | Attention, MLP and routed-expert projections bfloat4_b; routers, LM head, embedding, norms, vision and the rest bf16; stored as Tensix tiles | 17.926 | 0.14638 | 87.24 |
| **Xylolabs BFP8** `bfp8-packed/` | Attention, MLP and routed-expert projections bfloat8_b; routers, LM head, embedding, norms, vision and the rest bf16; stored as Tensix tiles | 30.168 | 0.00804 | 96.97 |

`bfp4-packed/`, `bfp8-packed/` store the quantized weights as TT-NN Tensix tile bytes (`tensix_pack.json`, `quant4.json`); they load with [tensix-runner](https://github.com/XylolabsInc/tensix-runner), or unpack to bf16 with `tensix_bfp.packed` from [tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq). Their sizes are total folder sizes. The packed folders hold values identical to the unpacked grid up to the sign of zero (-0.0 loads as +0.0).

Requires tensix-runner e4361257 or later.

All files and rivals: [BENCHMARKS.md](./BENCHMARKS.md)

KL and top-1 cover 8,048 positions of English and Korean text (WikiText-2 test, Korean Wikipedia), in the chat template.

## How to run

```bash
hf download Xylolabs/gemma-4-26B-A4B-it-Tenstorrent-Tensix --include "bfp4-packed/*" --local-dir gemma-4-26B-A4B-it-Tenstorrent-Tensix
hf download Xylolabs/gemma-4-26B-A4B-it-Tenstorrent-Tensix --include "bfp8-packed/*" --local-dir gemma-4-26B-A4B-it-Tenstorrent-Tensix
```

Run with [tensix-runner](https://github.com/XylolabsInc/tensix-runner) (`e4361257` or later):

```bash
tensix-runner run gemma-4-26B-A4B-it-Tenstorrent-Tensix/bfp4-packed "What is the capital of France?"
```

To unpack a folder into a bf16 checkpoint for Transformers, use `tensix_bfp.packed` from [tensix-bfp-gptq](https://github.com/XylolabsInc/tensix-bfp-gptq):

```bash
python -m tensix_bfp.packed unpack gemma-4-26B-A4B-it-Tenstorrent-Tensix/bfp4-packed gemma-4-26B-A4B-it-Tenstorrent-Tensix/bfp4-bf16
```

To use another format, download its folder the same way and substitute its local path.

## Updates

- 2026-12-12: Removed unpacked grid folders (`bfp4/`, `bfp8/`); only tile-packed folders (`bfp4-packed/`, `bfp8-packed/`) remain.
- 2026-12-11: Added `bfp4-packed/`, `bfp8-packed/`, tile-packed copies of `bfp4/`, `bfp8/`.
- 2026-12-05: Moved the full comparison to BENCHMARKS.md.
- 2026-11-29: Merged the BFP4 and BFP8 repos into one repo with a folder per format.
- 2026-11-12: bfp8/: First release.

## License

Apache 2.0, as the base model's card says (`LICENSE`). The changes are listed in `NOTICE`.

## Citation

```bibtex
@misc{gemmateam2026gemma4,
      title={Gemma 4 Technical Report},
      author={Gemma Team},
      year={2026},
      eprint={2607.02770},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2607.02770},
}
```
