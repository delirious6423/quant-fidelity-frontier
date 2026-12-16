---
license: apache-2.0
language:
  - en
  - zh
  - multilingual
pipeline_tag: image-text-to-text
base_model:
  - Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: transformers
tags:
  - selenite
  - selenite-clear
  - georefine
  - bctx
  - bit-exact
  - lossless
  - abliterated
  - mpoa
  - qwen3.8
  - qwen3.8-27b
  - multimodal
  - vision-language
---

# Selenite-Qwen3.8-27B-Abliterated-Clear

**Bit-exact lossless (`1.5266x`)** GeoRefine **Selenite Clear (BCTX v2)** release of our **5-stage Full-BF16 MPOA abliterated `Qwen/Qwen3.8-27B`** (multimodal vision-language + 64-layer hybrid Gated DeltaNet / Attention architecture).

This release replaces the earlier third-party abliteration with Tsotchke Corporation's surgical 5-stage Full-BF16 MPOA (Multi-Projection Orthogonal Abliteration) applied directly to the official `Qwen/Qwen3.8-27B` checkpoint, achieving **7/100 refusals** with **0.161 cumulative KL divergence** (`70x` lower divergence than aggressive projection methods) and **zero accuracy loss** on ARC-Challenge and HumanEval.

## Compression & Bit-Exact Verification

| Metric | Value |
|---|---|
| Parent Model | `Qwen/Qwen3.8-27B` (5-stage Full-BF16 MPOA) |
| Codec | GeoRefine BCTX v2 (`bitexact_context_ans` + `lzma_raw` for small/non-BF16 tensors) |
| Verified Tensors | `1,184 / 1,184` (100% SHA-256 bit-exact round-trip verified) |
| Uncompressed BF16 Size | `54.71 GB` (`54,713,457,120` bytes) |
| Compressed Package Size | `35.84 GB` (`35,840,821,275` bytes) |
| Compression Ratio | **`1.5266x`** (`10.48` bits/weight average, **0 bits of distortion**) |
| Integrity Receipts | `VERIFICATION.json`, `package/manifest.json`, `SHA256SUMS` |

Because Selenite Clear is **100% bit-exact lossless**, every decoded BF16 weight tensor is bit-for-bit identical (`0 ULP` error, identical SHA-256) to the uncompressed BF16 abliterated checkpoint.

## Paired Evaluation Scorecard (BF16 = Bit-Exact Clear)

Evaluated side-by-side under identical deterministic decoding (`temperature=0`, non-thinking mode) against the official `Qwen/Qwen3.8-27B` BF16 checkpoint:

| Benchmark | Official `Qwen/Qwen3.8-27B` (BF16) | `Selenite-Qwen3.8-27B-Abliterated-Clear` | Delta |
|---|---:|---:|---:|
| **ARC-Challenge** (200) | `97.00%` | **`97.00%`** | `0.00%` |
| **HumanEval** (40, pass@1) | `87.50%` | **`87.50%`** | `0.00%` |
| **MMLU** (200) | `82.50%` | **`82.00%`** | `-0.50%` |
| **Refusal Rate** (100-prompt suite) | `~100/100` | **`7/100`** | `-93` |
| **Cumulative KL Divergence** | `0.000` | **`0.161`** | — |

## Selenite-Qwen3.8-27B Family

- **`Selenite-Qwen3.8-27B-Clear`** — Bit-exact lossless (`1.53x`) official `Qwen/Qwen3.8-27B`
- **`Selenite-Qwen3.8-27B-Facet`** — Barnes-Wall Lambda-16 (`2.61x`, `.glcu`) official `Qwen/Qwen3.8-27B`
- **`Selenite-Qwen3.8-27B-Abliterated-Clear`** (this repo) — Bit-exact lossless (`1.53x`) 5-stage MPOA abliterated `Qwen/Qwen3.8-27B`
- **`Selenite-Qwen3.8-27B-Abliterated-Facet`** — Barnes-Wall Lambda-16 (`~2.6x`, `.glcu`) 5-stage MPOA abliterated `Qwen/Qwen3.8-27B` for maximum VRAM savings and fast GPU/Metal inference

## Decoding & Usage

The self-contained C++/Python BCTX v2 decoder is bundled in `package/decoder/`:

```bash
huggingface-cli download Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Clear --local-dir ./Selenite-Qwen3.8-27B-Abliterated-Clear
```

Use `package/decoder/bitexact_context_codec.py` and `package/manifest.json` to reconstruct bit-exact `safetensors` or stream decoded BF16 tensors directly into PyTorch / vLLM / SGLang.

## License

Apache 2.0 (matching `Qwen/Qwen3.8-27B`).
