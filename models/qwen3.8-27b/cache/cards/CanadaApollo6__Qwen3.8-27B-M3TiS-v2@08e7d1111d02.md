---
license: apache-2.0
base_model:
  - Qwen/Qwen3.8-27B
  - turboderp/Qwen3.8-27B-exl3
pipeline_tag: image-text-to-text
tags:
  - m3tis
  - rtx-3090
  - exl3
  - ark-gdn
---

# Qwen3.8-27B for M3TiS

Qwen3.8-27B is a dense, 27-billion-parameter vision-language model. This bundle contains turboderp's 4.00 bpw EXL3 checkpoint for M3TiS and an optional Block-Exit Ark-GDN V3 side-adapter for long-context inference. [M3TiS engine](https://github.com/CanadaApollo6/M3TiS).

## Model provenance and license

- Base checkpoint. [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).
- turboderp published the EXL3 weights on the `4.00bpw` branch. [Quantized checkpoint](https://huggingface.co/turboderp/Qwen3.8-27B-exl3/tree/4.00bpw).
- The M3TiS catalog pairs this model with [incoai/Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2).
- The catalog also uses the Pi LoRA adapter. [harness-hub/Qwen3.8-27B-pi-adapted](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted).
- The Block-Exit Ark-GDN V3 side-adapter in `ark-gdn/` was distilled against `Qwen/Qwen3.8-27B` with the Pi LoRA adapter using [ark-gdn](https://github.com/CanadaApollo6/ark-gdn).
- Qwen and turboderp release these weights under Apache 2.0. [License and upstream copyright notice](LICENSE).

## What is inside

M3TiS loads the two upstream safetensors shards directly. On first use, it can build a packed-weight cache keyed to the local shards and load settings.

| File | Contents |
| --- | --- |
| `model-00001-of-00002.safetensors`, `model-00002-of-00002.safetensors` | Dense EXL3 language weights and the vision encoder from the 4.00 bpw checkpoint. |
| `model.safetensors.index.json` | Maps tensor names to weight shards. |
| `config.json`, `generation_config.json` | Model architecture and upstream generation settings. |
| `preprocessor_config.json` | Image preprocessing settings for the vision encoder. |
| `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` | Vocabulary, tokenization settings, and chat formatting. |
| `ark-gdn/` | Optional 46.07 MiB Block-Exit Ark-GDN V3 side-adapter (`adapter_config.json`, `ark_gdn_adapter.safetensors`, `side_adapter_report.json`). |
| `LICENSE` | Upstream license terms. |

## Hardware and storage

Use Linux with an NVIDIA RTX 3090 (24 GiB VRAM). The reference workstation has 64 GiB of system RAM. Host RAM holds the embedding table and loader buffers. This dense model uses no routed expert cache.

Allow 16 GiB on NVMe for the bundle, plus space for any separate drafter, adapter, or local caches.

## Quick start

With `metis` installed, download the bundle and start its local API server.

```bash
metis pull CanadaApollo6/Qwen3.8-27B-M3TiS-v2
metis run CanadaApollo6/Qwen3.8-27B-M3TiS-v2
```

The server listens on `http://127.0.0.1:8080` by default. In engine releases that list this bundle under `qwen3.8-27b`, use `metis pull qwen3.8-27b` to fetch the catalog companions. Run `metis` in a terminal to select the downloaded model and chat in Pi.

## Block-Exit Ark-GDN side-adapter

The `ark-gdn/` directory holds a 46.07 MiB side-adapter (`24,028,416` parameters in BF16 projections and FP32 router and norm tensors, under 0.09% of 27B). It adapts the 16 full-attention layers and leaves the 48 native recurrent layers unchanged. The adapter targets 15% global KV retention with an `O(1)` Gated DeltaNet branch for evicted blocks.

After `metis pull qwen3.8-27b`, pass `--ark-gdn` to `m3tis serve` to enable it with the Pi LoRA adapter and DFlash2 drafter up to 128K context:

```bash
m3tis serve qwen3.8-27b \
	--ark-gdn ~/.cache/m3tis/models/Qwen3.8-27B-M3TiS-v2/ark-gdn \
	--max-ctx 131072
```

For 256K context on a 24 GiB GPU, disable the 1,019.5 MiB DFlash2 drafter so the state and KV cache fit in VRAM:

```bash
m3tis serve qwen3.8-27b \
	--ark-gdn ~/.cache/m3tis/models/Qwen3.8-27B-M3TiS-v2/ark-gdn \
	--no-drafter \
	--max-ctx 262144
```

Lower `--ark-gdn-threshold-scale` (for example `0.85`) to keep more global KV blocks when recall matters more than decode speed. On an RTX 3090 at 128K context (`129,003` prompt tokens) with DFlash2, the adapter decodes at 45.56 tok/s using 2,188.8 MiB of state and KV cache (`1.19 GiB` VRAM remaining), compared with 14.91 tok/s and 3,020.7 MiB for WHT-Q4 KV. BF16 KV runs out of memory at 64K and above. At 256K context (`260,074` prompt tokens) in serial mode, the adapter decodes at 30.39 tok/s using 4,021.3 MiB of state and KV cache (`0.43 GiB` VRAM remaining), where both BF16 KV and WHT-Q4 KV run out of memory.
