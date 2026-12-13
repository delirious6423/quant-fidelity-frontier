---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
  - gemma4
  - fitq
  - trellis-quantization
  - quantized
  - moe
  - multimodal
library_name: fitq
---

# Gemma 4 26B-A4B-it — FITQ 5.0 bpw

This repository provides a **5.0 bpw FITQ (Fewest-Instruction Trellis Quantization, Format 1.0)** checkpoint of [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) (30-layer multimodal MoE, 128 routed experts / 8 active per token, 256K native context), quantized with `--quality max --vision int8`.

> **Attribution:** **FITQ (Fewest-Instruction Trellis Quantization)** — the format specification, trellis encoding, GPU quantizer, and evaluation suite — is created and owned entirely by **Morrowmake** ([`Morrowmake/fitq`](https://github.com/Morrowmake/fitq)). FITQ is **not** my creation; this repository only hosts a quantized checkpoint produced with `Morrowmake/fitq`'s official converter.

## Highlights

- **Near-lossless quality**: Mean A8 Forward KL is **0.5341 nats/tok** — only **`1.16×`** the unquantized BF16 teacher's own batch-size routing noise floor (`0.4596 nats/tok`), with `ΔPPL = -2.72%` and **94.22% Top-5 agreement**.
- **All dense projections at 8-bit (`plain8: 206`)**: Every attention (`q/k/v/o_proj`) and dense shared MLP projection across all 30 layers stays in 8-bit `plain8`, while routed experts use Hessian-guided mixed trellis widths (`t3p5`–`t6`, predominantly `t5` & `t6`), and embeddings + vision tower use `int8row`.
- **Compact single file (`model.fitq`)**: **17.440 GB** (`16.24 GiB` on disk, **15.681 GiB** text GPU weights) — ~9 GiB smaller than Q8_0 (~25 GiB) with higher MTP decode throughput on unified memory.
- **100% verified**: Passes `fitq verify` across all `12,625` tensors (`17,682,912` finite FP16 scales, `0` encoder truncation re-runs).
- **Tensor-parallel note**: Built without `--tp-safe` (**`Native TP compat: TP=1`** — intended for single-GPU or unified-memory systems).

## Conversion Method

Converted from [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) (BF16) on an NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM) using the official [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) converter:

```bash
# 1. Quantize to FITQ 5.0 bpw (max quality, INT8 vision tower) + verify
fitq quantize \
  --model google/gemma-4-26B-A4B-it \
  --bpw 5.0 \
  --quality max \
  --vision int8 \
  --out gemma-4-26B-A4B-it-FITQ-5.0bpw

# 2. Verify container integrity (all 12,625 tensors & SHA-256)
fitq verify gemma-4-26B-A4B-it-FITQ-5.0bpw/model.fitq

# 3. Held-out 6-domain quality evaluation (A8, FP32 accumulation)
fitq eval \
  --orig google/gemma-4-26B-A4B-it \
  --quant gemma-4-26B-A4B-it-FITQ-5.0bpw/model.fitq \
  --dtype fp32 --activation a8 --rows 48 \
  --out eval_report_fp32.json
```

## Quantization Recipe & Verification Receipt

- **Base model**: `google/gemma-4-26B-A4B-it` (BF16)
- **Format**: `FITQ 1.0` (`--quality max`, target `5.0 bpw`, `--vision int8`)
- **Calibration**: 6-domain coverage calibration (`chat`, `code`, `math`, `multilingual`, `structured`, `tools`; 832 rows × 2,048 tokens) with Hessian-guided mixed width allocation, one-sided rounding on routed experts, and LDLQ on the output head Hessian.
- **Storage breakdown (`12,625` tensors)**:
  - `packed`: `7,680` (`t3p5: 406`, `t4: 2,207`, `t5: 3,147`, `t6: 1,920`)
  - `plain8`: `206` (all dense attention & MLP matrices)
  - `int8row`: `192` (embeddings & vision tower)
  - `exact`: `556`
  - `signs`: `3,991`
- **`model.fitq` SHA-256**: `74f09cf02040e9641cdcbde1fd6923b615461463b1fd65a58fa1e81aced5eeee`
- **Weights SHA-256**: `c87884c238b1c3454bc86dc3edb6d4205be1dcc90c1288a7d76ba8c5fc8e3d37`
- **Native TP compatibility**: `TP=1`

## Held-Out Quality Evaluation (`fitq eval`)

Evaluated against the original BF16 `google/gemma-4-26B-A4B-it` on the bundled 6-domain held-out set (`48 docs × 1,702 seq_len`, `33,087` scored tokens, A8 activation route, FP32 accumulation).

> **Note on MoE routing noise floor**: Because Gemma 4 26B-A4B routes 8 of 128 experts per token, even comparing the **unquantized BF16 teacher against itself** across batch sizes (`bs=1` vs `bs=16`) yields a `Teacher BF16 floor` of **0.4596 nats/tok** (`Top-1 = 85.07%`).

### Overall Summary

| Eval Mode | Forward KL (mean) | Ratio vs BF16 Floor | Top-1 Match | Top-5 Match | HC Flips (`p≥0.90`) | ΔPPL vs Orig |
|---|---:|---:|---:|---:|---:|---:|
| **BF16 Teacher Floor (`bs=1` vs `16`)** | `0.4596` | `1.00×` | `85.07%` | — | — | `-2.32%` |
| **FITQ 5.0 bpw — A8 (FP32 accum, 48 docs)** | **`0.5341`** | **`1.16×`** | **`81.04%`** | **`94.22%`** | **`2.85%`** | **`-2.72%`** |

### By Domain (A8, FP32, 48 docs)

| Domain | Docs | Scored Tokens | KL Mean | KL Macro | Top-1 | HC Flips | ΔPPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| `chat` | 8 | 8,931 | `0.7923` | `0.7858` | `72.93%` | `5.46%` | `+1.24%` |
| `code` | 8 | 5,513 | `0.4191` | `0.4014` | **`85.85%`** | `2.68%` | `-12.31%` |
| `math` | 8 | 6,415 | `0.0951` | `0.1408` | **`95.88%`** | `0.51%` | `-1.30%` |
| `multilingual` | 8 | 6,093 | `0.9172` | `1.0689` | `68.18%` | `7.84%` | `+0.45%` |
| `structured` | 8 | 3,910 | `0.3725` | `0.1918` | `82.56%` | `0.89%` | `-1.74%` |
| `tools` | 8 | 2,225 | `0.2829` | `0.1181` | **`91.42%`** | `0.78%` | `-7.44%` |

## Runtime Benchmark (AMD Strix Halo / `gfx1151`)

Measured on Windows 11 with **AMD Ryzen AI Max+ 395 (`gfx1151`, 96 GB VRAM carve-out)** using [`gufo`](https://github.com/akamotaco/gufo_win) + [`gemma4-fitq-ext`](https://github.com/akamotaco/gufo_win/tree/gemma4-fitq-ext) at **262K context**, BF16 vision projector, and optional Q8_0 MTP drafter (`cache-ram 2 GiB`, `temperature = 0`):

| Configuration | Load Time | Dedicated VRAM (262K ctx) | Prefill (`2.5K` / `10.5K` ctx) | Decode (short / `2.5K` / `10.5K` ctx) |
|---|---:|---:|---:|---:|
| **FITQ 5.0 bpw (AR)** | `12.3 s` | **`26.20 GiB`** | `3,159` / `3,071 tok/s` | `45.2` / `43.3` / `42.4 tok/s` |
| **FITQ 5.0 bpw (+ MTP)** | `10.8 s` | **`26.68 GiB`** | `3,145` / `3,041 tok/s` | **`98.8`** / **`86.2`** / **`78.1 tok/s`** (`55–67%` acc) |
| *Reference: GGUF `Q8_0` (+ MTP)* | *`9.2 s`* | *`35.76 GiB`* | *`3,270` / `3,256 tok/s`* | *`98.4` / `62.2` / `61.3 tok/s` (`48–72%` acc)* |

## Files Included

- `model.fitq` & `model.fitq.sha256` — Verified FITQ 1.0 weights container
- `config.json`, `generation_config.json`, `processor_config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`
- `fitq_stats.json`, `eval_report_fp32.json`

## License

This quantized checkpoint is a derivative of [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) and is released under the **Apache 2.0** license.
