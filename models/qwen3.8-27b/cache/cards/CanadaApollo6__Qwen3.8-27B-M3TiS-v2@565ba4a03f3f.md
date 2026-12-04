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
---

# Qwen3.8-27B for M3TiS

Qwen3.8-27B is a dense, 27-billion-parameter vision-language model. This bundle contains turboderp's 4.00 bpw EXL3 checkpoint for M3TiS. [M3TiS engine](https://github.com/CanadaApollo6/M3TiS).

## Model provenance and license

- Base checkpoint. [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).
- turboderp published the EXL3 weights on the `4.00bpw` branch. [Quantized checkpoint](https://huggingface.co/turboderp/Qwen3.8-27B-exl3/tree/4.00bpw).
- The M3TiS catalog pairs this model with [incoai/Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2).
- The catalog also uses the Pi LoRA adapter. [harness-hub/Qwen3.8-27B-pi-adapted](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted).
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
