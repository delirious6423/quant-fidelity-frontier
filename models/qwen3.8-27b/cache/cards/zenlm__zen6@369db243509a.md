---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
language:
- en
- zh
- multilingual
pipeline_tag: image-text-to-text
tags:
- zen6
- zen
- zenlm
- hanzo-ai
- zoo-labs
- nvfp4
- fp8
- speculative-decoding
- blackwell
- sglang
- vllm
---

# Zen 6 27B · NVFP4 & FP8

Zen 6 27B (NVFP4 & FP8) is a multimodal 27B-parameter dense vision-language model packaged for NVIDIA GPUs with mixed NVFP4/FP8 quantization and a companion DFlash2 speculative draft model.

## Architecture & Packaging

- **Architecture:** 64 text layers (`qwen3_5_text`), integrated vision encoder, `262,144` max positions ([`config.json`](./config.json))
- **Quantization:** ModelOpt mixed precision (`193` NVFP4 modules, `208` FP8 modules)
- **Main weights:** `2,194` tensors across `3` shards (`21,921,697,280` bytes; [`model.safetensors.index.json`](./model.safetensors.index.json))
- **Speculative drafter:** [`dflash2/model.safetensors`](./dflash2/model.safetensors) (`3,848,817,896` bytes)
- **Companion editions:** [`zenlm/zen6-mlx`](https://huggingface.co/zenlm/zen6-mlx) (Apple Silicon MLX) · [`zenlm/zen6-gguf`](https://huggingface.co/zenlm/zen6-gguf) (Ternary GGUF)

## Quickstart

### Hanzo Engine

```sh
hanzo-engine serve -m zenlm/zen6 --port 36900
```

### vLLM

```sh
vllm serve zenlm/zen6 --trust-remote-code
```

## File Verification

Model and companion weights total **25,770,515,176 bytes** across 4 weight files. Individual digests are in [SHA256SUMS](https://huggingface.co/zenlm/zen6/raw/main/SHA256SUMS). To pin a specific snapshot, pass `--revision <full-commit-sha>`.

```sh
hf download zenlm/zen6 --local-dir ./zen6 &&
  (cd ./zen6 && shasum -a 256 -c SHA256SUMS)
```

## License & Attribution

Derived from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B), with NVFP4 quantization by [RadixArk](https://huggingface.co/RadixArk/Qwen3.8-27B-NVFP4) and DFlash2 speculative drafting building on [incoai/Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2).

- [Apache-2.0 License](https://huggingface.co/zenlm/zen6/raw/main/LICENSE) · [NOTICE](https://huggingface.co/zenlm/zen6/raw/main/NOTICE)
- [Zen LM](https://zenlm.io) · [Hanzo AI, Inc.](https://hanzo.ai) · San Francisco, CA · [Zoo Labs Foundation](https://zoo.ngo) · [zoo.network](https://zoo.network)
- Leadership: [Antje Worring](https://www.linkedin.com/in/antje-worring/) (CEO) · [Zach Kelling](https://www.linkedin.com/in/zeekay/) (Founding CTO)
