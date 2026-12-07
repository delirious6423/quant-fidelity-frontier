---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
library_name: xe-serve
pipeline_tag: image-text-to-text
tags:
- xe-serve
- xebit
- intel-arc
- battlemage
- b70
- qwen3.8
- moe
- vision
- quantization
---

# Qwen3.8-Flash-Next `XeBit3` for `xe-serve v0.7.0`

Native Intel Arc Xe2 (Battlemage) checkpoint for [`xe-serve v0.7.0+`](https://github.com/SergiioB/xe-serve). This repository contains the quantized decoder, the LM4 `16x160` PLE table, the vision sidecar, the MTP sidecar, tokenizer files, license, and a SHA-256 inventory in `quant_receipt.json`.

## Checkpoint census

| Item | Value |
|---|---:|
| Decoder parameters | `125.74 B` |
| Decoder weight bytes | `51.294 GiB` |
| Effective decoder bits per weight | `3.504` |
| Routed MoE weight bytes | `46.055 GiB` |
| LM4 `16x160` PLE table | `25.6 GB` |
| Vision sidecar | `0.836 GiB` |
| MTP sidecar | `1.035 GiB` |
| Total repository payload | `77.03 GiB` (`82.71 GB`) |

The routed expert format is XeBit3. The conversion used FP32 `128x128` block FP8 dequantization, seed-101 signed Hadamard blocks, and exhaustive 16-step per-group MSE scale selection. See `quant_receipt.json` for the exact method, census, control results, and file hashes.

## Verification status

| Check | Status | Boundary |
|---|---|---|
| xe-serve storage loader | Tested, pass | `100` safetensors files, `2,011` tensors |
| LM4 table control | Tested, pass | LM4 v2 `16x160`, `80 B/row`; all `12,800` BF16 gather values matched the pinned HF oracle |
| PP2 versus one-card three-tier parity | Tested, pass | Full-vocabulary `ndiff = 0 / 248,320` |
| One Arc Pro B70 execution | Tested | Load and decode path measured; no throughput claim is made here |
| Two Arc Pro B70 execution | Tested | Load and PP2 decode path measured; no throughput claim is made here |
| BF16 KL quality evaluation | Pending | Do not claim BF16 quality from this checkpoint card |
| MTP acceleration and output equality | Pending | The MTP sidecar is included, but no MTP speed or quality claim is made here |
| Vision end-to-end inference | Pending | The vision sidecar is included, but image-input serving is not claimed here |
| Concurrent serving | Pending | No multi-client or aggregate-throughput claim is made here |
| `10-16 GB` VRAM cards | Pending | Not validated for B570, B580, or Pro B50 cards |

This is a reproducibility checkpoint publication. It is not a BF16 quality result, a serving-speed result, a vision validation, or a low-VRAM recipe.

## Quick start: `xe-serve v0.7.0+`

Download the complete checkpoint:

```bash
hf download SergiioB/Qwen3.8-Flash-Next-XeBit3 \
  --local-dir ./models/Qwen3.8-Flash-Next-XeBit3
```

Two Arc Pro B70 cards, pipeline parallel:

```bash
./build/xe-serve serve \
  --model ./models/Qwen3.8-Flash-Next-XeBit3 \
  --ngram-table ./models/Qwen3.8-Flash-Next-XeBit3/ngram_lm4_row160.bin \
  --pp 2 \
  --port 8000
```

One Arc Pro B70, automatic three-tier expert cache:

```bash
./build/xe-serve serve \
  --model ./models/Qwen3.8-Flash-Next-XeBit3 \
  --ngram-table ./models/Qwen3.8-Flash-Next-XeBit3/ngram_lm4_row160.bin \
  --moe-cache-slots auto \
  --port 8000
```

Automatic placement across all visible Arc GPUs:

```bash
./build/xe-serve serve \
  --model ./models/Qwen3.8-Flash-Next-XeBit3 \
  --ngram-table ./models/Qwen3.8-Flash-Next-XeBit3/ngram_lm4_row160.bin \
  --pp auto \
  --devices all \
  --moe-cache-slots auto \
  --port 8000
```

Use `xe-serve v0.7.0` or newer. Earlier releases do not include the complete Flash-Next XeBit3 serving path.

## License and provenance

This is a quantized derivative of [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), distributed under the bundled Qwen Community License 1.0. Review `LICENSE` before use.

## Links

- Engine: [`SergiioB/xe-serve`](https://github.com/SergiioB/xe-serve)
- Discussion and support: [xe-serve Discord](https://discord.gg/VvJ5urCfva)
