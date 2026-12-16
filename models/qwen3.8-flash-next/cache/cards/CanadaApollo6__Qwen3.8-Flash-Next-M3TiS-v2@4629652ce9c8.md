---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model:
  - Qwen/Qwen3.8-Flash-Next
  - turboderp/Qwen3.8-Flash-Next-exl3
pipeline_tag: image-text-to-text
tags:
  - m3tis
  - rtx-3090
  - exl3
  - ark-gdn
---

# Qwen3.8-Flash-Next for M3TiS

Qwen3.8-Flash-Next activates about 6 billion of its 125 billion parameters per token. This M3TiS bundle includes a ready-to-load EXL3 expert pack, so the engine does not need to build one on first launch, and an optional Block-Exit Ark-GDN V3 side-adapter for long-context inference. [M3TiS engine](https://github.com/CanadaApollo6/M3TiS).

## Model provenance and license

- Base model. [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next).
- turboderp quantized the model to 2.68 bpw EXL3, including the PLE n-gram table. [EXL3 checkpoint, revision `2.68bpw_h6_ng8`](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3/tree/d660113325e1eba20e760a9063580139bdbdfc22). All weights in this bundle are turboderp's quantized tensors. M3TiS only regroups them: the routed expert trellises move into `experts.m3tis` byte for byte, and every other tensor keeps its original dtype, shape and bytes.
- The Block-Exit Ark-GDN V3 side-adapter in `ark-gdn/` was distilled against `Qwen/Qwen3.8-Flash-Next` using [ark-gdn](https://github.com/CanadaApollo6/ark-gdn).
- The model uses the Qwen Community License 1.0. [License terms](LICENSE).

## What is inside

M3TiS reads the routed expert trellises from the pack. It reads their scales and everything else from the safetensors files. The shards keep the MTP layer, whose experts are not in the pack, and the vision tower. The engine currently runs this model as text only.

| File | Contents |
| --- | --- |
| `experts.m3tis` | 36.33 GiB EXL3 routed expert pack (`M3TISPK3`): 48 layers x 512 experts, 2.5 bpw in 40 layers and 3 bpw in 8. |
| `ngram_embedding.safetensors` | 48.28 GiB PLE n-gram embedding table, unchanged from the EXL3 checkpoint. |
| `model-00001-of-00002.safetensors`, `model-00002-of-00002.safetensors` | Attention and Gated DeltaNet layers, hyper-connections, shared experts, routers, embeddings, output head, PLE projections, MTP layer, vision weights, and routed expert scales. |
| `model.safetensors.index.json` | Maps tensor names to weight shards. |
| `config.json`, `generation_config.json` | Model architecture and upstream generation settings. |
| `preprocessor_config.json`, `video_preprocessor_config.json` | Upstream image and video preprocessing settings. |
| `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` | Vocabulary, tokenization settings, and chat formatting. |
| `ark-gdn/` | Optional 21.59 MiB Block-Exit Ark-GDN V3 side-adapter (`adapter_config.json`, `ark_gdn_adapter.safetensors`, `side_adapter_report.json`). |
| `LICENSE` | Qwen Community License 1.0. |

## Hardware and storage

Use Linux with an NVIDIA RTX 3090 (24 GiB VRAM). The reference workstation has 64 GiB of system RAM. The catalog reserves up to 38 GiB of host RAM for the expert cache. It reads the remaining experts from NVMe. The default context limit is 32,768 tokens (up to 262,144 with `--max-ctx`).

Allow 92 GiB on NVMe for the bundle.

This layout needs an M3TiS build that accepts packs without routed trellises in the shards. Older builds stop with `missing tensor: model.language_model.layers.0.mlp.experts.0.gate_proj.trellis`.

## Quick start

With `metis` installed, download the bundle and start its local API server.

```bash
metis pull CanadaApollo6/Qwen3.8-Flash-Next-M3TiS-v2
metis run CanadaApollo6/Qwen3.8-Flash-Next-M3TiS-v2
```

The server listens on `http://127.0.0.1:8080` by default. In engine releases that list this bundle under `qwen3.8-flash-next`, `metis pull qwen3.8-flash-next` works too. Run `metis` in a terminal to select the downloaded model and chat in Pi.

## Block-Exit Ark-GDN side-adapter

The `ark-gdn/` directory holds a 21.59 MiB side-adapter (`11,225,856` parameters in BF16 projections and FP32 router and norm tensors, under 0.01% of 125B). It adapts the 12 full-attention layers and leaves the 36 native recurrent layers unchanged. The adapter targets 15% global KV retention with an `O(1)` Gated DeltaNet branch for evicted blocks.

After `metis pull qwen3.8-flash-next`, pass `--ark-gdn` to `m3tis serve` to enable it:

```bash
m3tis serve qwen3.8-flash-next \
	--ark-gdn ~/.cache/m3tis/models/Qwen3.8-Flash-Next-M3TiS-v2/ark-gdn \
	--max-ctx 131072
```

Lower `--ark-gdn-threshold-scale` (for example `0.85`) to keep more global KV blocks when recall matters more than decode speed. On held-out FineWeb-Edu validation (1K / 2K), the streaming adapter measures `8.420 / 8.494` perplexity at 14.1% retained global KV, compared with `8.263 / 8.464` for the teacher and `8.525 / 9.030` without the GDN branch. On code-haystack streaming needle retrieval (`scale=1.00`, 12.0%–15.5% global KV), it scores `7/8` at 4K, 8K, and 16K and `8/8` at 32K on single-needle recall, and `8/8` at 16K on multi-key recall.
