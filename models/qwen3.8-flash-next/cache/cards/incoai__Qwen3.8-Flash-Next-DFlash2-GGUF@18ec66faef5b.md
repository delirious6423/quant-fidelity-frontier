---
license: apache-2.0
library_name: llama.cpp
pipeline_tag: text-generation
base_model:
  - Qwen/Qwen3.8-Flash-Next
inference: false
tags:
  - gguf
  - dflash2
  - speculative-decoding
  - draft-model
  - llama.cpp
---

# Qwen3.8-Flash-Next-DFlash2-GGUF

[Blog](https://inco.ai/blog/dflash2/) | [GitHub](https://github.com/z-lab/dflash)

This repository contains GGUF conversions of
[`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2),
the DFlash 2 draft model for
[`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next).
It is not a standalone language model: it runs inside a speculative
decoding server and drafts tokens for the target model to verify.

DFlash 2 is a block-diffusion drafter for speculative decoding. It predicts
a whole block of tokens in a single pass and keeps the top candidates at
every position. A lightweight selector then traces one coherent path through
them. Two-tap dynamic convolutions in the backbone keep the draft from
decaying toward the end of the block. Decoding is lossless: greedy output
matches the target model exactly, and sampling preserves its distribution.

<div align="center">
  <img src="assets/dflash2-figure.png" alt="DFlash 2: parallel block drafting with a candidate path selector" width="100%">
</div>

| File | Size |
| :--- | ---: |
| `Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf` | 362 MB |
| `Qwen3.8-Flash-Next-DFlash2-Q5_K_M.gguf` | 432 MB |
| `Qwen3.8-Flash-Next-DFlash2-Q6_K.gguf` | 506 MB |
| `Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf` | 652 MB |
| `Qwen3.8-Flash-Next-DFlash2-BF16.gguf` | 1.22 GB |

## Quick Start

Support came with llama.cpp [b11822](https://github.com/ggml-org/llama.cpp/releases/tag/b11822) (October 22, 2026). We tested the BF16 file with b13721.

```bash
llama-server \
  -hf unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q4_K_XL \
  -hfd incoai/Qwen3.8-Flash-Next-DFlash2-GGUF:BF16 \
  --spec-type draft-dflash \
  --spec-draft-n-max 7
```

See the [blog post](https://inco.ai/blog/dflash2/) for other engines and
more details.

## Evaluation

- Target: `unsloth/Qwen3.8-Flash-Next-GGUF`, `UD-Q4_K_XL`
- llama.cpp: b13721
- Sampling: greedy
- Draft tokens per step: 7
- Maximum new tokens: 200
- Prompts: the first turns of 16 public coding-agent sessions

Acceptance length is the per-request mean of completion tokens divided by verification steps. Higher is better.

| Draft GGUF | Acceptance Length |
| :--- | ---: |
| BF16 | 4.20 |

Our other GGUF cards use different prompts, so their numbers can't be compared with this one.

Full evaluations of the base checkpoint are on the
[main model card](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2).

## License of the target model

This draft model runs together with [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), which is under the [Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE), Copyright (c) 2026 Qwen. That license has conditions for commercial use, among them:

> If the licensee or any of its affiliates conducts a Model as a Service or AI Work Assistant business, the licensee shall obtain a separate license from Qwen before Using the Software or its derivative works for any commercial purpose.

The full text, with definitions and exceptions, is behind the link.

## Citation

If you find DFlash 2 useful, please cite:

```bibtex
@misc{inco2026dflash2,
  title  = {{DFlash 2: Keep Drafting Parallel}},
  author = {{Inco AI}},
  year   = {2026},
  month  = {August},
  url    = {https://inco.ai/blog/dflash2/}
}
```

Please also cite the original DFlash paper:

```bibtex
@inproceedings{chen2026dflash,
  title     = {{DFlash: Block Diffusion for Flash Speculative Decoding}},
  author    = {Chen, Jian and Liang, Yesheng and Liu, Zhijian},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2026}
}
```
