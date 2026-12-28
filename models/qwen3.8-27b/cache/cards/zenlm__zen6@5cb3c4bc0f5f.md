---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
language:
- en
- zh
pipeline_tag: image-text-to-text
tags:
- zen6
- zen
- nvfp4
- speculative-decoding
- blackwell
- sglang
---

# Zen 6 27B · NVFP4 and FP8

This 27B edition includes three model shards and a separate DFlash2 draft model. The [configuration](./config.json) specifies 64 text layers, 262,144 positions and a vision encoder.

The ModelOpt configuration assigns 193 modules to NVFP4 and 208 to FP8. The text architecture is tagged `qwen3_5_text`. The runtime report below identifies the upstream checkpoint.

The [tensor index](./model.safetensors.index.json) maps 2,194 tensor names to 3 shards (21,921,697,280 bytes). The [DFlash2 weights](./dflash2/model.safetensors) add 3,848,817,896 bytes.

## Runtime evaluation

The [runtime report](./qualification.json) records **1,283 of 1,319 correct (97.27%)** on GSM8K using four NVIDIA GB300 accelerators. It met all seven [runtime criteria](./qualification-criteria.json). The report names `Qwen/Qwen3.8-27B` at `e13a4f0e35203116364e3b3f3f0c82f6ef1afd3c` as its source. It does not identify the output shards by digest.

The [SEI file](./eval_receipts/sei_zen6_v1.scored.json) duplicates the [Zen 6 MLX](https://huggingface.co/zenlm/zen6-mlx) evaluation. There is no separate NVFP4 SEI result in this release.

## File verification

Model and companion files total **25,770,515,176 bytes** across 4 files. See [SHA256SUMS](https://huggingface.co/zenlm/zen6/raw/main/SHA256SUMS) for individual digests.

Download the repository into a fresh directory and check its files against the included checksum list. To reproduce a specific snapshot, add `--revision` followed by the full commit ID from the repository history.

```sh
hf download zenlm/zen6 --local-dir ./zen6 &&
  (cd ./zen6 && shasum -a 256 -c SHA256SUMS)
```

Paired-format certification remains unverified.

## Credits and license

The original release credits [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B), [RadixArk for the NVFP4 conversion](https://huggingface.co/RadixArk/Qwen3.8-27B-NVFP4) and [incoai for the DFlash2 drafter](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2).

[Apache-2.0](https://huggingface.co/zenlm/zen6/raw/main/LICENSE) · [Attributions](https://huggingface.co/zenlm/zen6/raw/main/NOTICE)

[Zen LM](https://zenlm.io) · [Hanzo AI, Inc.](https://hanzo.ai) · San Francisco, CA · [Zoo Labs Foundation](https://zoo.ngo)

[Antje Worring](https://www.linkedin.com/in/antje-worring/), CEO · [Zach Kelling](https://www.linkedin.com/in/zeekay/), founding CTO
