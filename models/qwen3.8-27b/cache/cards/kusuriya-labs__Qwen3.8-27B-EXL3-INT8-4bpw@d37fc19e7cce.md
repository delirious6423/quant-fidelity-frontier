---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
  - exl3
  - exl3-int8
  - rocm
  - quantized
---

<!-- UNIFIED_REPO_MIGRATION_BANNER -->
> [!WARNING]
> **統合リポジトリへの移行のお知らせ / Moved to Unified Repository (`2026-12-31` 以降削除予定)**
>
> このモデル／テーブルは統合リポジトリ **[`kusuriya-labs/Qwen3.8-27B-EXL3-INT8`](https://huggingface.co/kusuriya-labs/Qwen3.8-27B-EXL3-INT8/tree/4bpw)**（`--revision 4bpw`）へ移行しました。
> 本リポジトリは移行猶予期間（**2026-12-31** まで）後に削除予定です。新規ダウンロードには以下のコマンドをご利用ください。
>
> **Notice:** This repository has been consolidated into **[`kusuriya-labs/Qwen3.8-27B-EXL3-INT8`](https://huggingface.co/kusuriya-labs/Qwen3.8-27B-EXL3-INT8)** (`--revision 4bpw`) and is scheduled for removal after **2026-12-31**.
>
> ```bash
> hf download kusuriya-labs/Qwen3.8-27B-EXL3-INT8 --revision 4bpw --local-dir ./Qwen3.8-27B-EXL3-INT8-4bpw
> ```
<!-- /UNIFIED_REPO_MIGRATION_BANNER -->

# Qwen3.8-27B - EXL3-INT8 4.0 bpw

EXL3-INT8 quantization of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B). These are **not** standard Transformers /
vLLM weights, and not loadable by upstream ExLlamaV3.

## What "EXL3-INT8" is

EXL3-INT8 is [ExLlamaV3](https://github.com/turboderp-org/exllamav3)'s EXL3 trellis format with the codebook changed so
that every decoded weight lies on one fixed INT8 grid. The trellis state is multiplied by `0xDCD12D` (a 24-bit constant, one
`v_mul_u32_u24`), the four bytes of the product are summed, and `q = (B - 509) >> 2` is the INT8 weight; the real value is
`q * 4 * 887 * 2^-17`. Decoded weights therefore feed `iu8` dot-product / WMMA instructions directly, with INT8 activations
(per-128 group scale, fp32 epilogue with the original `svh`).

* It is **not** convertible from a standard EXL3 checkpoint: the codebook is part of the quantization, so this model was
  quantized with it (same quantizer, calibration, and bit allocation as the standard format).
* The multiplier is stored in each linear's `.mul1` tensor (the key name is inherited from EXL3; its value here is `0x00DCD12D`
  instead of the standard `0x83DCD12D`). `quantization_config.json` says `"codebook": "exl3-int8"`.
* **Upstream ExLlamaV3 cannot run this model.** It would decode the weights with the standard multiplier and produce garbage.

## Contents

| Component | Precision |
|---|---|
| Language-model linears | EXL3-INT8 4.0 bpw |
| LM head / vision / MTP | EXL3-INT8 6 bit / 6 bit / 4 bit |
| Embeddings, norms, recurrent controls | unquantized |

Total size about 16 GB.

`config.json`, `quantization_config.json`, `model.safetensors.index.json` and the tokenizer / preprocessor files must stay
together. The original model card is preserved in `SOURCE_MODEL_CARD.md`; its claims describe the upstream model, not this
quantization. Calibration used 250 x 2048 tokens.

## Evaluation

KL divergence against BF16 (llama.cpp reference), 8 cases / 2,632 positions, measured with the ROCm build of ExLlamaV3:

| | mean KLD | top-1 agreement |
|---|---|---|
| standard EXL3 4 bpw (same quantizer) | 0.01927 | 0.9457 |
| EXL3-INT8 4 bpw, FP16 activations | 0.01973 | 0.9472 |
| EXL3-INT8 4 bpw, INT8 activations (fixed grid) | 0.02167 | 0.9403 |

On an R9700 (gfx1201), the `shelf` runtime prefill with hipBLASLt int8 GEMM was 7-15% faster than the standard-format
W16A16 path in earlier measurements (2048 tokens: 1112 ms, about 1840 tok/s). The ROCm ExLlamaV3 build decodes this
format natively on both R9700 and V620 (V620 decode about 22 tok/s, same as the standard format).

### Later shelf measurements on one R9700

On cases-v1 (8 cases, 2,632 teacher-forced positions), the default prefill path A gave mean KL(BF16 reference ‖ shelf) **0.021176** and top-1 agreement **94.7568%**. Path B gave 0.020745 and 94.8708%. The llama.cpp reference used FP16 KV, and shelf used BF16 KV. Runtime and KV precision both contribute to this comparison. [BF16 reference and prefill paths](https://github.com/kusuriya-labs/shelf/blob/1fb31fd963cc4c71210aa0c9c461679af150be71/docs/perf/exl3-int8-prefill-quality.md)

With ROCm 10.2, BF16 KV and one request, ordinary prefill at 2,048 tokens reached **2,324.6 tok/s**, and ordinary decode at context 2,048 reached **31.78 tok/s**. With the EXL3-INT8 4 bpw DFlash2 drafter, decode averaged **93.98 tok/s** across six English and Japanese code-editing tasks at 2k, 8k and 16k input lengths. [R9700 benchmark report](https://github.com/kusuriya-labs/shelf/blob/1fb31fd963cc4c71210aa0c9c461679af150be71/docs/perf/engine-compare-qwen38-27b-r9700.en.md)

In **unmerged [shelf PR #53](https://github.com/kusuriya-labs/shelf/pull/53)**, an adaptive DFlash2 experiment used this target with the **original BF16 drafter** on one R9700. Each request generated 48 tokens with maximum K=5. With prefix caching enabled, aggregate throughput went from 160.19 to 173.12 tok/s at 4 concurrent requests and from 190.60 to 205.91 tok/s at 32. With caching disabled, 32 requests went from 215.07 to 235.98 tok/s. [measurement record](https://github.com/kusuriya-labs/shelf/blob/2e5e9d68b1a985598defb43c95455d059ee8fe09/docs/research/20261125/qwen4exp_hy4_port_audit.md)

## Runtime

Source and build instructions are public for [shelf](https://github.com/kusuriya-labs/shelf), which runs this checkpoint on AMD RDNA4 (R9700, `gfx1201`). The earlier V620 results used the patched ROCm build of ExLlamaV3. Its extension must use the `0xDCD12D` multiplier.

## License

Apache-2.0, as the base model.

## 事前量子化 `embed_tokens` (`Int8W32`) / Pre-quantized `embed_tokens` (`Int8W32`)

- **形式 / Format**: `int8_w32_fp16_g32`（`model.language_model.embed_tokens.int8_w32` + `model.language_model.embed_tokens.int8_w32_scales`、グループサイズ 32・FP16 スケール）
- **サイズ削減 / Size Reduction**: `embed_tokens` `2,425.0 MiB -> 1,288.3 MiB`（`-1,136.7 MiB`）、safetensors 合計 `16,509,561,298 bytes -> 15,317,620,064 bytes`（`-1136.7 MiB`）
- **対応ランタイム / Runtime Support**: [kusuriya-labs/shelf](https://github.com/kusuriya-labs/shelf) `main` (`255e8dfc`) 以降
