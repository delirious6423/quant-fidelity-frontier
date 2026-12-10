---
license: mit
license_link: https://opensource.org/license/mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
pipeline_tag: text-generation
library_name: gguf
repo_description: "Compressed GGUF Q4_K_M weights (v2.0) for deepseek-ai/DeepSeek-V4.1-Flash-1017. Fits evaluated host (8x NVIDIA H200); context length 1048576."
tags:
  - omega-factory
  - gguf
  - llama-cpp
  - moe
  - compressed
  - quantized
  - deepseek
language:
  - en
---

# DeepSeek-V4.1-Flash-1017-Turbo (GGUF) — v2.0

[![Omega Factory Verified Model Card](https://img.shields.io/badge/Omega_Factory-Verified_Model_Card-0284c7?style=flat)](https://omega-factory.ai/models/deepseek-v4-1-flash-1017-turbo-gguf-v1) [![Benchmarks & Receipts](https://img.shields.io/badge/Benchmarks_%26_Receipts-omega--factory.ai-0f766e?style=flat)](https://omega-factory.ai/models/deepseek-v4-1-flash-1017-turbo-gguf-v1) [![License](https://img.shields.io/badge/License-mit-475569?style=flat)](https://opensource.org/license/mit)

- **Footprint:** 698.85 GB → **381.59 GB** (45.4% smaller, 8 shards) · Included quantizations: `Q8_0`, `Q4_K_M`, `Q2_K`, plus optional `dspark-Q8_0` speculative draft model.
- **Base & Modalities:** [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (rev `08c8657f0229`) · Text
- **Verification:** Every file is SHA-256 bound with paired BF16 benchmarks and McNemar flips on the [Omega Factory release page](https://omega-factory.ai/models/deepseek-v4-1-flash-1017-turbo-gguf-v1).

## Precision & Accuracy Matrix (v2.0)

| Variant | Disk size | Compression | ARC-MC | GSM8K | MATH-500 | Decode Speed | Status | SHA-256 (Shard 1) |
|---|---:|---|---:|---:|---:|---:|---|---|
| Base-BF16 | 698.85 GB | 1.00x | 97.50% (+0.00 pp) | 97.50% (+0.00 pp) | 58.50% (+0.00 pp) | 60.61 tok/s | Baseline Ground Truth | — |
| Q8_0 | 458.55 GB | 1.52x | 97.00% (-0.50 pp) | 94.00% (-3.50 pp) | 60.50% (+2.00 pp) | 61.14 tok/s | Near-Lossless | `6dcfba70fc726926…` |
| Q4_K_M (recommended) | 381.59 GB | 1.83x | 97.50% (+0.00 pp) | 92.50% (-5.00 pp) | 62.50% (+4.00 pp) | 71.41 tok/s | Recommended | `f0feb91e87bf191e…` |
| Q2_K | 232.82 GB | 3.00x | 93.50% (-4.00 pp) | 88.50% (-9.00 pp) | 43.50% (-15.00 pp) | 75.82 tok/s | Constrained Edge | `ab74063e9aa0704c…` |

> Artifact size is disk usage, not a measured VRAM requirement. Runtime memory and the KV cache depend on architecture, backend, batch settings, and context length. Validate actual deployment with peak-memory profiling.

## Release History

- **v2.0 (current `main`, tag `v2.0`):** Rebuilt with activation-guided expert pruning (`384 -> 320`), post-prune calibration, higher-precision shared experts (`Q8_0`) and memory tables (`Q5_K`) on `Q4_K_M`, plus optional `dspark-Q8_0` speculative draft weights. Improved `Q4_K_M` MATH-500 (+3.00 pp over v1.0, +4.00 pp over paired Base-BF16) and decode throughput (71.41 tok/s vs. 61.39 tok/s in v1.0).
- **v1.0 (tag `v1.0`, commit `63a36a93e04b`):** Initial release. Preserved immutably at git tag `v1.0`.

## Quickstart & How to Run

```sh
llama-cli -hf Omega-Factory/DeepSeek-V4.1-Flash-1017-Turbo-GGUF:Q4_K_M -ngl 99
llama-server -hf Omega-Factory/DeepSeek-V4.1-Flash-1017-Turbo-GGUF:Q4_K_M -ngl 99 --port 8080
ollama run hf.co/Omega-Factory/DeepSeek-V4.1-Flash-1017-Turbo-GGUF
```

## Recommended Sampling Parameters

| Usage Mode | Parameters | Notes |
|---|---|---|
| **Deterministic Eval (Benchmarks)** | `temperature = 0.0`, `seed = 42` | Greedy decoding used for paired benchmark evaluation. |
| **Interactive Chat** | `temperature = 0.6–0.7`, `min_p = 0.01` | Use upstream base model defaults for interactive chat. |
| **GPU Offload** | `-ngl 99 -fa on` | Offload all layers to GPU with Flash Attention enabled. |

## Model Architecture Specifications

| Parameter | Value |
|---|---|
| Architecture | moe |
| Layers | 40 |
| Routed experts | 384 -> 320 (top-6) |

## Paired Evaluation Details (v2.0 `Q4_K_M` vs. `Base-BF16`)

Evaluated on the exact same 600 prompts (`ARC-MC 200 + GSM8K 200 + MATH-500 200`), `llama-server` commit `0bc838c75ca2`, `8x NVIDIA H200`, `ctx_size=32768`, `temperature=0.0`, `seed=42`, `enable_thinking=False`:

| capability | base | this build | change | 95% CI |
|---|---:|---:|---:|---:|
| ARC-MC | 97.50% | 97.50% | +0.00 pp | [-1.96, 1.96] |
| GSM8K | 97.50% | 92.50% | -5.00 pp | [-8.02, -1.98] |
| MATH-500 | 58.50% | 62.50% | +4.00 pp | [-0.56, 8.56] |

### Detailed Item-Level Contingency & Flips (McNemar)

| Variant | Category | Quant correct | Base correct | Total | Broke | Fixed | Net delta |
|---|---|---:|---:|---:|---:|---:|---:|
| Q4_K_M | arc_challenge | 195 | 195 | 200 | 2 | 2 | +0.00 pp |
| Q4_K_M | gsm8k | 185 | 195 | 200 | 10 | 0 | -5.00 pp |
| Q4_K_M | math500 | 125 | 117 | 200 | 7 | 15 | +4.00 pp |
| Q8_0 | arc_challenge | 194 | 195 | 200 | 3 | 2 | -0.50 pp |
| Q8_0 | gsm8k | 188 | 195 | 200 | 8 | 1 | -3.50 pp |
| Q8_0 | math500 | 121 | 117 | 200 | 9 | 13 | +2.00 pp |
| Q2_K | arc_challenge | 187 | 195 | 200 | 9 | 1 | -4.00 pp |
| Q2_K | gsm8k | 177 | 195 | 200 | 19 | 1 | -9.00 pp |
| Q2_K | math500 | 87 | 117 | 200 | 36 | 6 | -15.00 pp |

## How to Read These Benchmarks

- **Smaller footprint, not new capabilities:** compression reduces disk/memory size; small positive deltas on a 200-question sample are normal evaluation variance, not a claimed improvement over BF16.
- **What the 95% confidence interval means:** a CI crossing zero on a 200-item paired eval means the build cannot be statistically separated from BF16 at this sample size, not proof of identical behavior on every prompt.
- **Why we show McNemar flips (Broke / Fixed):** overall accuracy can hide prompt-level churn; showing both counts lets users see how closely the compressed build tracks the base model before deploying.

## Derivation & Provenance

This build was produced by **pruning experts from** the base model, calibrating the pruned checkpoint, and quantizing the result.
The Hub's `base_model_relation` field accepts only `adapter`, `finetune`, `merge`, `quantized`; none of them means pruned, so it is set to `quantized` as the closest accepted value and the full derivation is stated here instead.

Base revision: `08c8657f02291e11b6f6b63e0e16014f8e748518`.
Primary-build results were measured on `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00001-of-00008.gguf`, sha256 `f0feb91e87bf191e687d5a5d3a2ee3d0f5d0f6f82df6c2160448545de60d3370`.
Exact primary shard size (shard 1 of 8): 548,775,296 bytes (total across all 8 `Q4_K_M` shards: 381,592,513,728 bytes / 381.59 GB).

## Included Files

| File | Role | Format | Exact size (bytes) | SHA-256 |
|:---|:---|:---|---:|:---|
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00001-of-00008.gguf` | primary | GGUF Q4_K_M | 548,775,296 | `f0feb91e87bf191e687d5a5d3a2ee3d0f5d0f6f82df6c2160448545de60d3370` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00002-of-00008.gguf` | quant_rung_shard | GGUF Q4_K_M | 135,172,021,792 | `c7957bddc4ff16181668becfa03f64dac5613a2eb9bd7535191b8ef56016868b` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00003-of-00008.gguf` | quant_rung_shard | GGUF Q4_K_M | 43,463,471,296 | `506d5d34f3a45029248233acc1831879e85cfc0a0f40b9ae34eb44f5631d4a40` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00004-of-00008.gguf` | quant_rung_shard | GGUF Q4_K_M | 43,022,843,968 | `63f273d21f697de58c80e84018a4ab42c25c5415d298e073cacc38ccc79859e7` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00005-of-00008.gguf` | quant_rung_shard | GGUF Q4_K_M | 44,950,876,800 | `d819140728fbfbecabfe3dcf16cc6547cae9db8716d6c476431c2e2316f1a973` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00006-of-00008.gguf` | quant_rung_shard | GGUF Q4_K_M | 44,952,857,824 | `0777d2c7701c2ca1ee27a67b7cb72c83c47a992e9e51d372498a5cf4ac119919` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00007-of-00008.gguf` | quant_rung_shard | GGUF Q4_K_M | 44,997,534,976 | `38dfd0ab7e58641bc58f238604324622f7d71742e896e1e7ffaa5858df427910` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q4_K_M-00008-of-00008.gguf` | quant_rung_shard | GGUF Q4_K_M | 24,484,131,776 | `c9ee2318516c8b24333a88eaa9458074097fec7e49dd029413dacc332fc01bc0` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00001-of-00008.gguf` | quant_rung | GGUF Q8_0 | 709,082,496 | `6dcfba70fc726926cb02319a11150b107bdc7da144615a08a3516c45536ecbfe` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00002-of-00008.gguf` | quant_rung_shard | GGUF Q8_0 | 208,902,215,392 | `ad5b5b48b7e8b60d0c09d770591669d2ede011ce3e9caecc0687f76952f5a970` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00003-of-00008.gguf` | quant_rung_shard | GGUF Q8_0 | 44,388,331,712 | `a4b9bc847b8daa2bee3d295395f806a050576f5903b965cf5e00d60d4d2dcdf9` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00004-of-00008.gguf` | quant_rung_shard | GGUF Q8_0 | 43,556,061,248 | `5c0cc26abddfc95d8a586ae0c6f4daf86a2596911c2a9d47dfd2b7c0ae7ab669` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00005-of-00008.gguf` | quant_rung_shard | GGUF Q8_0 | 43,386,319,328 | `35c02a1790dc92cb5f33164d6783c34e95fa2508428310b6b21e56a7561f11db` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00006-of-00008.gguf` | quant_rung_shard | GGUF Q8_0 | 43,377,646,560 | `64995713aae4a0b8d79cabd4c707536b06aa3b89db58f9da7e3b908fbbfdd5a6` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00007-of-00008.gguf` | quant_rung_shard | GGUF Q8_0 | 43,383,391,328 | `1bf8e60e049493c45c6734243fcb62966999925519fdb18604d1039a1dfb82d2` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q8_0-00008-of-00008.gguf` | quant_rung_shard | GGUF Q8_0 | 30,851,114,496 | `321b59a9737478c848c9b895286f2a0d816773a6acbd2b3909d0ccab0e394829` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q2_K-00001-of-00006.gguf` | quant_rung | GGUF Q2_K | 548,775,296 | `ab74063e9aa0704c7068ef20a085a26097fd9a40ce3a596a904c016089428457` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q2_K-00002-of-00006.gguf` | quant_rung_shard | GGUF Q2_K | 64,513,919,616 | `967ece09a143fd1d30ddb6d1c4f64ddfd90a2abc64b56f69bede6c81d3309fe1` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q2_K-00003-of-00006.gguf` | quant_rung_shard | GGUF Q2_K | 43,805,573,952 | `9b5ecd28d9375926aebc0761004fb06cebb8a949548c2f7a9d67eaf9b968796b` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q2_K-00004-of-00006.gguf` | quant_rung_shard | GGUF Q2_K | 44,462,199,584 | `7e175131aaf173823cfdaf3588eb77e56d3611ecf02841c970a18a34678eafe7` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q2_K-00005-of-00006.gguf` | quant_rung_shard | GGUF Q2_K | 44,749,364,288 | `f8356d27d1d22e35ea870615f9932f8fb028d9216375ef5628b0d71a828e0c00` |
| `DeepSeek-V4.1-Flash-1017-Turbo-Q2_K-00006-of-00006.gguf` | quant_rung_shard | GGUF Q2_K | 34,737,857,888 | `4bed8fcdfcd5a6a2ab8cd0d126a7b2c971d69b12ac3b495cbab629f86ca8ace9` |
| `DeepSeek-V4.1-Flash-1017-Turbo-dspark-Q8_0.gguf` | draft_model | GGUF Q8_0 | 8,506,279,360 | `408aa16a2c7e26f574ea4dd75d09c0fa1e8a0e267f8d83c73f64c4379024912a` |

> Multi-part GGUF shards (`-00001-of-0000N.gguf` .. `-0000N-of-0000N.gguf`): download all shards for a quantization into the same directory and pass shard `00001` to `llama-server -m`.

## License and Attribution

Base model license: mit.

## Scope & Limitations

No claim is made that lost capability can be restored.

## Contact & Issue Reporting

Report issues via the [release page](https://omega-factory.ai/models/deepseek-v4-1-flash-1017-turbo-gguf-v1), [Omega Factory](https://omega-factory.ai), or the [Hugging Face organization](https://huggingface.co/Omega-Factory).
