---
license: mit
base_model:
- deepseek-ai/DeepSeek-V4.1-Flash-1017
- Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw
tags:
- deepseek
- exl3
- engram
- velogb10
- dgx-spark
- gb10
---

# DeepSeek-V4.1-Flash-1017 — Mia EXL3 2.9 bpw + Stock FP8 Engram Pack (veloGB10)

Self-contained, ready-to-serve bundle for **DeepSeek-V4.1-Flash-1017** combining:

1. **EXL3 2.9 bpw EAQ weights** from [`Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw) (39 shards, ~210.6 GB, 2.97 bpw effective; `lm_head` 6-bit, DSpark drafter 4-bit).
2. **Stock FP8 Engram embedding tables** (`engram_source/model-00047-of-00048.safetensors` & `model-00048-of-00048.safetensors`, ~190 GB) from [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017).
3. **Precomputed hashes & manifests** (`shard_hashes.json` + `engram_source/engram_head0..7.manifest.json`) so **veloGB10** skips multi-hundred-GB first-boot SHA-256 hashing across TP2, TP4, and TP8.

## Repository Layout

- Root directory: untouched EXL3 checkpoint (`model-00001..00039-of-00039.safetensors`, `model.safetensors.index.json`, `quantization_config.json`, `config.json`, tokenizer, chat template). Fully compatible with standard EXL3 tools as well as `veloGB10`.
- `engram_source/`: stock Engram table shards (`00047` & `00048`), minimal `model.safetensors.index.json`, `config.json`, and precomputed `engram_head0..7.manifest.json`. Auto-detected by `veloGB10` with zero extra flags.
- `shard_hashes.json`: SHA-256 digests and byte sizes for all source shards, all 8 packed Engram heads, and precomputed TP2/TP4/TP8 per-rank layer segments.

## Quick Start with veloGB10

No `--engram-source` flag is required — just point `--model-dir` at this downloaded pack:

```bash
# TP=8 on 8x NVIDIA DGX Spark (GB10) over dual-rail 200GbE RoCEv2
gb10_inference --server \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram \
  --port 9099 --mtp on --tp 8 \
  --nodes <node1>,<node2>,<node3>,<node4>,<node5>,<node6>,<node7>

# TP=4 on 4x NVIDIA DGX Spark
gb10_inference --server \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram \
  --port 9099 --mtp on --tp 4 \
  --nodes <node1>,<node2>,<node3>
```

*(Other DeepSeek-V4.1 packs—such as standalone EXL3 + `--engram-source`—continue to work identically.)*

## Credits & Attribution

- **Base model & Engram tables:** [DeepSeek-AI](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (`deepseek-ai/DeepSeek-V4.1-Flash-1017`).
- **EXL3 2.9 bpw EAQ quantization:** [Mia-AiLab](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw) (`Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw`).
- **License:** Preserved verbatim from upstream (`LICENSE`).
