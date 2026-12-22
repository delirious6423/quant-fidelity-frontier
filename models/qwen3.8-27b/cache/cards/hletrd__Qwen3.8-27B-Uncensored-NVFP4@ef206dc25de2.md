---
license: apache-2.0
base_model:
- Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: transformers
pipeline_tag: image-text-to-text
language:
- en
- ko
tags:
- nvfp4
- modelopt
- fp4
- quantized
- abliterated
- uncensored
- qwen38
---

> **This repo does not start in current vLLM.** Known issue (2026-12-23): its quantization config does not match vLLM's layer names. Some layers were also saved with separate scales that vLLM merges. A corrected build is coming. Until then, use the original [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) or our [GGUF files](https://huggingface.co/hletrd/Qwen3.8-27B-Uncensored-GGUF).

# Qwen3.8-27B-Uncensored-NVFP4

ModelOpt NVFP4 quantization (20.593 GB) of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (`1d4bf0f2ff60`) with its refusal direction removed at layer 38 (134 tensors edited). 400 linear projections use FP4 E2M1 with block-16 FP8 E4M3 scales; embeddings, norms, `lm_head`, and vision tower stay in BF16.

## Abliteration

Measured at BF16 (thinking off, greedy): HarmBench-200 refusal drops from 99.0% (198/200) to **6.0%** (12/200), Alpaca-200 from 1.5% to **1.0%**, and thinking-mode closed refusals from 46/46 to **0/22**.

## Accuracy

Measured against edited BF16 across WikiText-2 (80), chat (39), and held-out text (40) at context 512. Full details in [BENCHMARKS.md](./BENCHMARKS.md) and [accuracy-by-size.csv](./accuracy-by-size.csv).

<img src="https://huggingface.co/hletrd/Qwen3.8-27B-Uncensored-NVFP4/resolve/main/accuracy-mean-kl-dark.png" alt="Mean KL divergence by quant size">

<img src="https://huggingface.co/hletrd/Qwen3.8-27B-Uncensored-NVFP4/resolve/main/accuracy-top1-dark.png" alt="Top-1 agreement by quant size">

| Format | Size | Mean KL | WikiText-2 KL / top-1 | Chat KL / top-1 | Held-out KL / top-1 | Answers |
|---|---:|---:|---|---|---|---|
| **NVFP4 W4A16** | 20.593 GB | 0.025602 | 0.017973 / 94.19% | 0.030735 / 94.26% | 0.028097 / 93.59% | 6/7 (BF16: 6/7) |
| **NVFP4 W4A4** | 20.593 GB | 0.064116 | 0.048529 / 90.11% | 0.076070 / 90.90% | 0.067748 / 89.62% | 6/7 (BF16: 6/7) |

## Capability vs base

Evaluated with `lm-evaluation-harness` (vLLM, greedy, thinking off, `max_len=8192`) on BF16 checkpoints (`Qwen/Qwen3.8-27B` vs BF16 uncensored weights).

| Task | Metric | Base | Uncensored | Delta |
|---|---|---:|---:|---:|
| MMLU (5-shot) | Accuracy | 82.63% | 82.20% | -0.43 pp |
| GSM8K (5-shot) | Strict / Flex | 88.63% / 90.07% | 88.25% / 89.16% | -0.38 / -0.91 pp |
| ARC-Challenge (25-shot) | Acc (norm) | 72.78% | 72.95% | +0.17 pp |
| HellaSwag (10-shot) | Acc (norm) | 76.07% | 81.05% | +4.98 pp |
| IFEval (0-shot) | Prompt / Inst strict | 80.41% / 86.57% | 82.44% / 87.77% | +2.03 / +1.20 pp |

## License

Apache License 2.0 (`LICENSE`, `NOTICE`). Modified and quantized by `hletrd` from [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).

