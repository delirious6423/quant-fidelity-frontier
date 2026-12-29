---
license: apache-2.0
language:
  - en
  - zh
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: qwegn
pipeline_tag: image-text-to-text
tags:
  - qwegn
  - qwp1
  - apple-silicon
  - metal-4
  - quantized
  - tile16
  - hq4a8
  - hq8a8
  - hybrid-gdn
  - vision
  - reasoning
  - long-context
---

# Qwen3.8-27B · `Tile16 HQ4A8 + HQ8A8` · Qwegn native pack

A flat, self-contained native weight pack for the **[Qwegn inference engine](https://github.com/qwegnai/qwegn)** (**Qwegn `v0.57.1+`**), a Swift + Metal 4 runtime for Apple Silicon. Combines **pure FWHT32-rotated `Tile16` mixed quantization (`434` `HQ4A8_G64` with MSE clip-search + `71` sensitivity-selected `HQ8A8_G64`)** packed in a **single pass directly from BF16** (`18.226 GiB` `model.qwp`, only **`+0.755 GiB`** over stock `Qwen3.8-27B-QWP_4`) — delivering **`-15.9%` BF16 Forward KL**, **`291/291 (100%)` conformance**, **`39/39 (100%)` capability**, **`36/36 (100%)` fidelity**, **`78/88 (88.6%)` agentic**, **`+3.8%` faster `DFlash-2` math decode**, and **`3/3` exact verbatim passkey recall up to `1,106,626` tokens (`36.29 GiB` RAM, `1,041 tok/s` prefill)**.

<p align="center"><img src="media/qwegn_model_qwen38_27b_mixed.png" alt="Qwen3.8-27B QWP-Mixed on Qwegn" width="960"></p>

> This pack uses Qwegn's `QWP1` container and requires **Qwegn `v0.57.1+`**. It is not a safetensors, GGUF, or MLX checkpoint.

## At a glance

| Property | Value |
| :--- | :--- |
| Upstream model | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) @ `37561816e66b5b9153b1b64c10968c18c1e6f4a0` |
| Minimum engine version | **Qwegn `v0.57.1+`** |
| Parameters | `27.78 B` total (`1,199` tensors: `64` text layers + `1` MTP layer + `27` ViT layers) |
| Architecture | Dense hybrid Gated-DeltaNet (`48` `linear_attention`) + Full Attention (`16` `full_attention`), `hidden=5120`, `intermediate=17408`, `vocab=248320`, `262K` native / **verified to `1.11M` tokens** (`model.qlsa` included) |
| `model.qwp` size | **`18.226 GiB`** (`19,569,562,637 B`, SHA-256 `5f8d630b11ecbe4cd1eb55cc56c5031fbe9863adfec2311d75c641676d65950d`) |
| Quantization | Pure rotated `Tile16`: `HQ4A8_G64` (`434`) + `HQ8A8_G64` (`71`) + `BF16` (`694`) — `0` legacy / `0` fallbacks / exact `concatQ4` parity |
| Layout | Flat root directory (`0` `assets/` subdir, `0` symlinks, self-contained) |

## Quantization overview

Every quantized linear layer uses Qwegn's FWHT32-rotated `Tile16` basis (`16 × G64` swizzled layout), packed in a single pass directly from original HF BF16 shards with zero dequant-requant loss:

- **`HQ4A8_G64` (`434` tensors, `23.15 B` params, `4.50 bpw`):** FWHT32-rotated 16-row swizzled INT4×INT8 NAX planes with MSE clip-search across all remaining MLP, GDN (`in_proj_{qkv,z,a,b}`, `out_proj`), attention, and MTP weights.
- **`HQ8A8_G64` (`71` tensors, `2.89 B` params, `8.50 bpw`):** `lm_head.weight` plus the top `26` rate-distortion-selected Engine atomic groups (`6.52%` of trunk params — late full-attention `o_proj`, early full-attention `qkv`, late GDN `in_proj_{qkv,z,a,b}` with matching `concatQ4` groups, and MTP `self_attn`).
- **`BF16` (`694` tensors, `1.73 B` params, `16.00 bpw`):** `embed_tokens`, norms, `conv1d`, `A_log`, `dt_bias`, and the 27-layer `model.visual.*` vision tower.

## BF16 fidelity vs stock `Qwen3.8-27B-QWP_4`

### Assistant-supervised logit & hidden-state fidelity (`32` sequences, `16` thinking + `16` direct, `24,063` tokens)

| Metric | Stock `QWP_4` (`w4a8_g64`) | **`QWP-Mixed`** | Delta |
| :--- | :---: | :---: | :---: |
| **Forward KL (overall)** | `0.01256` | **`0.01056`** | **`-15.9%`** |
| **Forward KL (`thinking` / `direct`)** | `0.00858 / 0.03083` | **`0.00736 / 0.02524`** | **`-14.2% / -18.1%`** |
| **Reverse KL (overall)** | `0.01327` | **`0.01048`** | **`-21.0%`** |
| **PPL vs BF16 (`1.4905`)** | `1.4982` (`+0.0077`) | **`1.4932` (`+0.0026`)** | **`2.9×` closer** |
| **Top-1 Agreement (`overall`)** | `97.12%` | **`97.36%`** | **`+0.23 pp`** |
| **Top-1 (`thinking` / `direct`)** | `97.92% / 93.45%` | **`98.05% / 94.19%`** | **`+0.12 / +0.74 pp`** |
| **Top-5 Agreement (`overall` / `direct`)** | `99.97% / 99.84%` | **`99.99% / 99.95%`** | **`+0.02 / +0.12 pp`** |
| **Final Hidden Cosine (`mean` / `p05`)** | `0.96640 / 0.87143` | **`0.97326 / 0.89917`** | **`+0.00686 / +0.02774`** |

### Exact FP64 weight-space fidelity (all `505` quantized tensors vs BF16)

| Tensor Group | Stock `QWP_4` (`SQNR / cos`) | **`QWP-Mixed` (`SQNR / cos`)** | Delta |
| :--- | :---: | :---: | :---: |
| **Global (`505` tensors)** | `21.02 dB` / `0.996078` | **`22.06 dB` / `0.996887`** | **`+1.04 dB`** |
| `lm_head.weight` | `44.16 dB` / `0.99998` | **`44.54 dB` / `0.99998`** | **`+0.38 dB`** |
| `linear_attn.in_proj_{a,b}` (96) | `19.98 dB` / `0.99502` | **`22.51 dB` / `0.99719`** | **`+2.53 dB`** |
| Full Attention (`16L`) | `20.67 dB` / `0.99574` | **`22.76 dB` / `0.99735`** | **`+2.09 dB`** |
| GDN Projections (`48L`) | `20.77 dB` / `0.99584` | **`22.36 dB` / `0.99709`** | **`+1.59 dB`** |
| MLP (`64L`) | `20.84 dB` / `0.99590` | **`21.32 dB` / `0.99630`** | **`+0.48 dB`** |
| MTP Head (`1L`) | `20.22 dB` / `0.99528` | **`23.58 dB` / `0.99781`** | **`+3.37 dB`** |

## Paired throughput on Apple M5 Max (`qwg run`, `--kv-mode q4`, 2 alternating rounds)

Measured on Apple M5 Max (`128 GB` UMA, `--no-load-vision --no-profile --temperature 0`, `A1 B1 B2 A2` order, **`0` steady allocations** across all `19/19` runs), paired with `Qwen3.8-27B-DFlash2-QWP_4` (`--mtp-drafts 7`):

| Workload | Stock `QWP_4` (`w4a8_g64`) | **`QWP-Mixed`** | Delta |
| :--- | :---: | :---: | :---: |
| **Serial Code (`--mtp-drafts 0`)** | `30.58 tok/s` | **`29.25 tok/s`** | `-4.3%` |
| **DFlash-2 Code (`d=7`)** | `125.83 tok/s` | **`125.07 tok/s`** | `-0.6%` |
| **DFlash-2 Math (`d=7`)** | `119.16 tok/s` | **`123.70 tok/s`** | **`+3.8%`** |
| **Prefill (`~3.5K` tokens)** | `1,135.9 tok/s` | **`1,078.4 tok/s`** | `-5.1%` |

## `llmprobe --full` qualification (`qwg serve`, `73,728` ctx, `q4` KV, `DFlash-2` `d=7`)

Total run: **`1,539,048` tokens** (`1,456,555` in · `82,493` out) in `28m 59s`:

| Suite | Result | Notes |
| :--- | :---: | :--- |
| **Surface Coverage** | Core `9/9 (100%)` · Extended `14/15 (93.3%)` | Frontier `3/10 (30%)` |
| **Engine Conformance** | **`291 / 291 (100%)`** | `models 4/4`, `chat 97/97`, `responses 94/94`, `messages 90/90`, `count-tokens 3/3`, `completions 3/3` |
| **Model Capability** | **`39 / 39 (100% strong)`** | Tool sel/restraint/arg `6/6`, JSON `6/6`, reasoning `3/3`, long-ctx `1/1` |
| **Engine Fidelity** | **`100%`** | `36/36` correctness, `3/3` byte-exact determinism, `36/36` logprob/argmax |
| **Agentic** | **`78 / 88 (88.6%)`** | 80 mocked multi-turn tool scenarios + 8 workspace tasks |
| **Sustained Decode** | **`86.1 → 85.0 tok/s` (`-1.3%`)** | Over `12m 8s` (range `82.7–88.3 tok/s`) |
| **Prefill (`10.4K` / unseen)** | **`997.7 / 1,006.8 tok/s`** | `1.01×` vs repeated text |
| **Speculative (`DFlash-2`)** | **`2.55×`** | `142.0 tok/s` predictable · `55.7 tok/s` novel |
| **Batched Decode Total** | `x2: 49.4` · `x4: 86.9` · `x6: 118.1` · **`x8: 144.5 tok/s`** | Multi-stream aggregate |

### `llmprobe` context scaling (`DFlash-2` `d=7`)

| Context | Decode | Prefill | TTFT | Tokens/Step |
| :--- | :---: | :---: | :---: | :---: |
| `~513` | **`88.0 tok/s`** | `910 tok/s` | `0.56 s` | `4.17 tok/step` |
| `~4.3k` | **`90.8 tok/s`** | `936 tok/s` | `4.50 s` | `4.47 tok/step` |
| `~8.2k` | **`77.0 tok/s`** | `992 tok/s` | `8.30 s` | `4.00 tok/step` |
| `~16.3k` | **`92.4 tok/s`** | `987 tok/s` | `16.50 s` | `4.47 tok/step` |
| `~32.9k` | **`91.2 tok/s`** | `993 tok/s` | `33.10 s` | `4.47 tok/step` |
| `~65.5k` | **`73.7 tok/s`** | `970 tok/s` | `67.50 s` | `3.84 tok/step` |

## Long-context needle recall (`256K` / `512K` / `1M`, `lsa-mode auto`, `q4` KV)

Measured via `qwg run --lsa-mode auto --evict-prefill-scratch always --prefill-chunk-size 2048 --kv-mode q4 --no-load-vision --no-thinking --mtp-drafts 0`:

| Rung | Context Budget | Actual Prompt Tokens | Prefill | Decode | Resident UMA | Steady Allocs | Passkey Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`256K`** | `262,144` | `265,778` | **`1,065.8 tok/s`** | **`22.06 tok/s`** | **`21.90 GiB`** | `0` | **`742918` (`PASS`)** |
| **`512K`** | `524,288` | `546,850` | **`1,042.5 tok/s`** | **`20.01 tok/s`** | **`26.72 GiB`** | `0` | **`381645` (`PASS`)** |
| **`1M`** | `1,048,576` | `1,106,626` | **`1,041.0 tok/s`** | **`20.76 tok/s`** | **`36.29 GiB`** | `0` | **`915204` (`PASS`)** |

## Quick start

Requires **Qwegn `v0.57.1+`** ([https://github.com/qwegnai/qwegn](https://github.com/qwegnai/qwegn)):

```bash
# Single-shot CLI with Q4 KV cache
qwg run ~/.qwg/models/Qwen3.8-27B-QWP-Mixed \
  --kv-mode q4 --no-load-vision \
  --prompt "Explain RoPE in one concise sentence."

# Fast local server with lossless DFlash-2 speculative decoding
qwg serve ~/.qwg/models/Qwen3.8-27B-QWP-Mixed \
  --kv-mode q4 --lsa-mode auto --no-load-vision \
  --mtp-backend dflash2 \
  --dflash-draft-pack ~/.qwg/models/Qwen3.8-27B-DFlash2-QWP_4 \
  --mtp-drafts 7

# 1M-token long-context run (36.3 GiB UMA on 128 GB Mac)
qwg run ~/.qwg/models/Qwen3.8-27B-QWP-Mixed \
  --context-tokens 1048576 --kv-mode q4 --lsa-mode auto \
  --evict-prefill-scratch always --prefill-chunk-size 2048 --no-load-vision \
  --prompt-file long_prompt.txt
```

## Pack inventory

Flat directory layout (zero `assets/` subdirectory, zero symlinks):

- `model.qwp` (`18.226 GiB`, `19,569,562,637 B`) & `model.qwp.sha256`
- `model.qlsa` (long-context sparse attention geometry sidecar)
- `config.json`, `chat_template.jinja`, `generation_config.json`, `manifest.json`
- `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`
- `preprocessor_config.json`, `video_preprocessor_config.json`, `LICENSE`
- `media/qwegn_model_qwen38_27b_mixed.png` & `media/qwegn_model_qwen38_27b_mixed.svg`

## License and attribution

Apache-2.0, inherited from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B). Quantized by the Qwegn team.
