---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model:
  - orcarouter/Qwen3.8-Flash-Next-Uncensored
  - Qwen/Qwen3.8-Flash-Next
  - turboderp/Qwen3.8-Flash-Next-exl3
pipeline_tag: image-text-to-text
tags:
  - m3tis
  - rtx-3090
  - exl3
  - abliterated
  - uncensored
---

# Qwen3.8-Flash-Next-Uncensored for M3TiS

Qwen3.8-Flash-Next-Uncensored activates about 6 billion of its 125 billion language parameters per token alongside a 48.28 GiB PLE n-gram table and a native Qwen3-VL vision encoder. This M3TiS bundle ships a ready-to-load EXL3 routed expert pack (`experts.m3tis`), so the engine skips the local pack build on first launch and saves ~36.3 GiB of duplicate disk space. [M3TiS engine](https://github.com/CanadaApollo6/M3TiS).

## Model provenance and license

- Base model: [orcarouter/Qwen3.8-Flash-Next-Uncensored, revision `32a925741f0eb3c61954e72f1e63316d5fa039ac`](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored/tree/32a925741f0eb3c61954e72f1e63316d5fa039ac) (derived from [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)).
- Quantization: EXL3 `1.7.0` (`mul1` codebook, `out_scales=auto`, `217 x 2048` calibration) matching the `2.68bpw_h6_ng8` profile (`bits=2.66`) of [turboderp/Qwen3.8-Flash-Next-exl3](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3): `3.0 bpw` routed experts (`k2=6`) on layers `[0, 1, 2, 3, 44, 45, 46, 47]`, `2.5 bpw` routed experts (`k2=5`) on layers `[4..43]`, `6.0 bpw` dense attention, GatedDeltaNet, shared experts, `lm_head`, and vision tower (`-hq 2`), `2.5 bpw` built-in MTP routed experts (`4.0 bpw` `fc_embedding`/`fc_hidden`), BF16 `embed_tokens`, and the bit-identical `ng8` `ngram_embedding.safetensors` (all 128/128 upstream BF16 PLE n-gram shards plus hashing buffers are SHA-256 identical to `Qwen/Qwen3.8-Flash-Next`).
- Bundling: M3TiS regroups all 48 x 512 routed expert trellises into `experts.m3tis` byte for byte (all 73,728 trellises verified, exact `39,008,604,160` bytes) and keeps every other tensor with its exact dtype, shape, and bytes.
- License: Qwen Community License 1.0. See [LICENSE](LICENSE).

## What is inside

M3TiS streams routed expert trellises from `experts.m3tis` across VRAM, pinned host RAM, and NVMe (`O_DIRECT` + `io_uring`), reads the PLE n-gram table on demand from `ngram_embedding.safetensors`, and loads dense weights, expert scales, embeddings, MTP weights, and vision weights from the two safetensors shards.

| File | Contents |
| --- | --- |
| `experts.m3tis` | 36.33 GiB EXL3 routed expert pack (`M3TISPK3`): 48 layers x 512 experts (`3.0 bpw` on layers `0..3, 44..47`; `2.5 bpw` on layers `4..43`). |
| `ngram_embedding.safetensors` | 48.28 GiB PLE n-gram embedding table (`ng8`, `K=8`), SHA-256 identical to stock Qwen3.8-Flash-Next. |
| `model-00001-of-00002.safetensors`, `model-00002-of-00002.safetensors` | 6.86 GiB non-routed weights: attention, GatedDeltaNet, hyper-connections, shared experts, routers, BF16 embeddings, 6-bit LM head, PLE projections, MTP layer, Qwen3-VL vision tower, and routed expert scales. |
| `model.safetensors.index.json` | Tensor map plus per-projection widths and sampled SHA-256 pack identity metadata verified at load time. |
| `config.json`, `generation_config.json` | Model architecture and upstream generation settings. |
| `preprocessor_config.json`, `video_preprocessor_config.json` | Upstream image and video preprocessing settings. |
| `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` | Vocabulary, tokenization settings, and chat formatting. |
| `LICENSE` | Qwen Community License 1.0. |

## Verification on RTX 3090

Verified live with M3TiS on one NVIDIA RTX 3090 (24 GiB VRAM) paired with `CanadaApollo6/Qwen3.8-Flash-Next-DFlash2`:
- **3-way bit-exact greedy parity:** `128/128` exact token match between `DFlash2` cold, `DFlash2` warm (`7.06 tok/rd`, `100.0%` accept), and `--no-drafter` serial; `64/64` exact match with built-in `M3TIS_QWEN4_MTP=1` (`2.86 tok/rd`, `93.2%` accept).
- **Native streaming vision:** exact chart title OCR (`1,500` vision tokens, `+0.0 MiB` idle VRAM, `4.60 tok/rd`, `90.0%` DFlash2 accept).
- **Warm startup (`M3TISWGT` v1):** `3,843.4 MiB` dense+scales cache hit in `2.18 to 2.34 s` (`15.09 to 15.84 s` total warm load).

## Hardware and storage

Designed for Linux with one NVIDIA RTX 3090 (24 GiB VRAM), 64 GiB system RAM, and an NVMe SSD. Allow 92 GiB on NVMe for the bundle (plus 1.2 GB for the shared `CanadaApollo6/Qwen3.8-Flash-Next-DFlash2` companion drafter).

## Quick start

With `metis` installed, download the bundle and companion DFlash2 drafter and start the local API server:

```bash
metis pull qwen3.8-flash-next-uncensored
metis run qwen3.8-flash-next-uncensored
```

The server listens on `http://127.0.0.1:8080` by default. Run `metis` in a terminal to pick the model and chat in Pi.
