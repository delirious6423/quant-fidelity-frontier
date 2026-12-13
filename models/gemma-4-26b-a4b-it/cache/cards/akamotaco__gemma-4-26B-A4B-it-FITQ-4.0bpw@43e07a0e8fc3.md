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

# Gemma 4 26B-A4B-it — FITQ 4.0 bpw

This repository provides a **4.0 bpw FITQ (Fewest-Instruction Trellis Quantization, Format 1.0)** checkpoint of [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) (30-layer multimodal MoE, 128 routed experts / 8 active per token, 256K native context), quantized with `--quality max --vision int8`.

> **Attribution:** **FITQ (Fewest-Instruction Trellis Quantization)** — the format specification, trellis encoding, GPU quantizer, and evaluation suite — is created and owned entirely by **Morrowmake** ([`Morrowmake/fitq`](https://github.com/Morrowmake/fitq)). FITQ is **not** my creation; this repository only hosts a quantized checkpoint produced with `Morrowmake/fitq`'s official converter.

## Highlights

- **Single-file container (`model.fitq`)**: **14.383 GB** (`13.39 GiB` on disk, **12.833 GiB** text GPU weights) — roughly half the footprint of Q8_0 (~25 GiB) while preserving strong accuracy.
- **Mixed-precision sensitivity allocation**: Attention & dense MLP projections use `plain8` (114 tensors) + high-width trellis (`t4`–`t6`), routed experts use Hessian-guided mixed trellis widths (`t3`–`t6`), and embeddings + vision tower use `int8row` (192 tensors).
- **100% verified**: Passes `fitq verify` across all `12,625` tensors (`17,682,912` finite FP16 scales, `0` encoder truncation re-runs).
- **Tensor-parallel note**: Built without `--tp-safe` (**`Native TP compat: TP=1`** — intended for single-GPU or unified-memory systems).

## Conversion Method

Converted from [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) (BF16) on an NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM) using the official [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) converter:

```bash
# 1. Quantize to FITQ 4.0 bpw (max quality, INT8 vision tower) + verify
fitq quantize \
  --model google/gemma-4-26B-A4B-it \
  --bpw 4.0 \
  --quality max \
  --vision int8 \
  --out gemma-4-26B-A4B-it-FITQ-4.0bpw

# 2. Verify container integrity (all 12,625 tensors & SHA-256)
fitq verify gemma-4-26B-A4B-it-FITQ-4.0bpw/model.fitq

# 3. Held-out 6-domain quality evaluation (A8 and A16, FP32 accumulation)
fitq eval \
  --orig google/gemma-4-26B-A4B-it \
  --quant gemma-4-26B-A4B-it-FITQ-4.0bpw/model.fitq \
  --dtype fp32 --activation a8 --rows 48 \
  --out eval_report_fp32.json

fitq eval \
  --orig google/gemma-4-26B-A4B-it \
  --quant gemma-4-26B-A4B-it-FITQ-4.0bpw/model.fitq \
  --dtype fp32 --activation a16 --rows 24 \
  --out eval_report_a16_fp32.json
```

## Quantization Recipe & Verification Receipt

- **Base model**: `google/gemma-4-26B-A4B-it` (BF16)
- **Format**: `FITQ 1.0` (`--quality max`, target `4.0 bpw`, `--vision int8`)
- **Calibration**: 6-domain coverage calibration (`chat`, `code`, `math`, `multilingual`, `structured`, `tools`; 832 rows × 2,048 tokens) with two-sided Hessian rounding on dense projections, one-sided rounding on routed experts, and LDLQ on the output head Hessian.
- **Storage breakdown (`12,625` tensors)**:
  - `packed`: `7,772` (`t3: 1,825`, `t3p5: 1,920`, `t4: 2,366`, `t5: 1,441`, `t6: 220`)
  - `plain8`: `114`
  - `int8row`: `192`
  - `exact`: `556`
  - `signs`: `3,991`
- **`model.fitq` SHA-256**: `702cf9bef964c3a5ad6002818dba3ba31c18c97773017a17ee73233dbd61a8e8`
- **Weights SHA-256**: `ff7598b5e193e1dad251c0f7298cdd0d2fdac5cd2a7d91701f9213ebdfaea04e`
- **Native TP compatibility**: `TP=1`

## Held-Out Quality Evaluation (`fitq eval`)

Evaluated against the original BF16 `google/gemma-4-26B-A4B-it` on the bundled 6-domain held-out set (`48 docs × 1,702 seq_len`, `33,087` scored tokens; A16 fast subset: `24 docs`, `15,707` scored tokens).

> **Note on MoE routing noise floor**: Because Gemma 4 26B-A4B routes 8 of 128 experts per token, even comparing the **unquantized BF16 teacher against itself** across batch sizes (`bs=1` vs `bs=16`) yields a `Teacher BF16 floor` of **0.4596 nats/tok** (`Top-1 = 85.07%`).

### Overall Summary

| Eval Mode | Forward KL (mean) | Ratio vs BF16 Floor | Top-1 Match | Top-5 Match | HC Flips (`p≥0.90`) | ΔPPL vs Orig |
|---|---:|---:|---:|---:|---:|---:|
| **BF16 Teacher Floor (`bs=1` vs `16`)** | `0.4596` | `1.00×` | `85.07%` | — | — | `-2.32%` |
| **FITQ 4.0 bpw — A8 (FP32 accum, 48 docs)** | **`0.6643`** | **`1.44×`** | **`78.43%`** | **`92.76%`** | `3.67%` | **`+0.51%`** |
| **FITQ 4.0 bpw — A16 (FP32 accum, 24 docs)** | **`0.6205`** | **`1.35×`** | **`79.56%`** | **`93.84%`** | `3.74%` | **`+1.58%`** |

### By Domain (A8, FP32, 48 docs)

| Domain | Docs | Scored Tokens | KL Mean | KL Macro | Top-1 | HC Flips | ΔPPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| `chat` | 8 | 8,931 | `1.1059` | `1.0986` | `68.34%` | `7.06%` | `+1.89%` |
| `code` | 8 | 5,513 | `0.4823` | `0.4638` | `83.69%` | `3.80%` | `+6.71%` |
| `math` | 8 | 6,415 | `0.1195` | `0.1799` | **`94.34%`** | `0.68%` | `+0.57%` |
| `multilingual` | 8 | 6,093 | `1.0413` | `1.2223` | `65.39%` | `8.29%` | `+1.79%` |
| `structured` | 8 | 3,910 | `0.4161` | `0.2117` | `81.43%` | `1.79%` | `-11.89%` |
| `tools` | 8 | 2,225 | `0.3171` | `0.1510` | **`90.52%`** | `1.26%` | `-0.27%` |

## Runtime Benchmark (AMD Strix Halo / `gfx1151`)

Measured on Windows 11 with **AMD Ryzen AI Max+ 395 (`gfx1151`, 96 GB VRAM carve-out)** using [`gufo`](https://github.com/akamotaco/gufo_win) + [`gemma4-fitq-ext`](https://github.com/akamotaco/gufo_win/tree/gemma4-fitq-ext) at **262K context**, BF16 vision projector, and optional Q8_0 MTP drafter (`cache-ram 2 GiB`, `temperature = 0`):

| Configuration | Load Time | Dedicated VRAM (262K ctx) | Prefill (`2.5K` / `10.5K` ctx) | Decode (short / `2.5K` / `10.5K` ctx) |
|---|---:|---:|---:|---:|
| **FITQ 4.0 bpw (AR)** | `10.9 s` | **`23.53 GiB`** | `3,239` / `3,113 tok/s` | `46.1` / `44.5` / `43.7 tok/s` |
| **FITQ 4.0 bpw (+ MTP)** | `11.2 s` | **`24.01 GiB`** | `3,148` / `3,072 tok/s` | **`111.0`** / **`86.1`** / **`76.4 tok/s`** (`55–68%` acc) |
| *Reference: GGUF `Q8_0` (+ MTP)* | *`9.2 s`* | *`35.76 GiB`* | *`3,270` / `3,256 tok/s`* | *`98.4` / `62.2` / `61.3 tok/s` (`48–72%` acc)* |

## Files Included

- `model.fitq` & `model.fitq.sha256` — Verified FITQ 1.0 weights container
- `config.json`, `generation_config.json`, `processor_config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`
- `fitq_stats.json`, `eval_report.json`, `eval_report_fp32.json`, `eval_report_a16_fp32.json`

## License

This quantized checkpoint is a derivative of [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) and is released under the **Apache 2.0** license.
