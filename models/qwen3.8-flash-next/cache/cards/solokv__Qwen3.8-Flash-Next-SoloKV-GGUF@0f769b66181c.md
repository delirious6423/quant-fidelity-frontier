---
license: other
license_name: qwen-community-license-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
tags:
- solokv
- delos
- kv-cache
- qwen3.8-flash-next
- gguf
- llama.cpp
---

# Qwen3.8-Flash-Next-SoloKV-GGUF

Official SoloKV Native GGUF distribution of **`Qwen3.8-Flash-Next`** (`UD-IQ4_XS`, 125B-A5B, 48 layers) with calibrated **`SoloKV-INT4` (`24×`, 12 attention layers merged into 1 shared KV slot)** embedded directly inside the GGUF metadata and tensors.

- **Zero extra flags**: Loading `Qwen3.8-Flash-Next-UD-IQ4_XS-SoloKV-INT4-00001-of-00004.gguf` with SoloKV-enabled `llama-server` or `llama-cli` automatically activates the single shared KV cache (`~313 MiB` attention KV at `256K` context vs `~6.17 GiB` native 12-layer KV).
- **Reversible**: Set `SOLOKV_DISABLE=1` anytime to compare against unmodified 12-layer baseline KV on the exact same file.
- Also includes standalone sidecars in `solokv_caches/` (`solokv_fp8.gguf`, `solokv_int4.gguf`).

## Verified End-to-End Benchmarks (`Qwen3.8-Flash-Next`, A100-40GB)

| Configuration | Nominal KV Ratio | WikiText-2 PPL | GSM8K Math (60) | HumanEval Code (64) | 8K–256K NIAH | 256K Attention KV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Official 12-Layer KV (`UD-IQ4_XS`) | 1× | `2.9330` | `52/60 (86.7%)` | `61/64 (95.3%)` | `5/5 (100%)` | `6,168.0 MiB` |
| **SoloKV-FP8 (`Q8_0` shared slot)** | **12×** | **`3.0688`** | **`54/60 (90.0%)`** | **`61/64 (95.3%)`** | **`10/10 (100%)`** | **`591.3 MiB (10.4×)`** |
| **SoloKV-INT4 (`Q4_0` shared slot)** | **24×** | **`3.0859`** | **`56/60 (93.3%)`** | **`62/64 (96.9%)`** | **`10/10 (100%)`** | **`313.2 MiB (19.7×)`** |

## Quick Start

```bash
llama-server -m Qwen3.8-Flash-Next-UD-IQ4_XS-SoloKV-INT4-00001-of-00004.gguf -c 262144 -ngl 99 --host 127.0.0.1 --port 8000
```

## License & Attribution

- Base weights (`Qwen/Qwen3.8-Flash-Next`, quantized `UD-IQ4_XS` derived from Unsloth GGUF): governed by the **Qwen Community License 1.0** (see `LICENSE`).
- Embedded `SoloKV` shared-KV projection tensors and `solokv_caches/`: licensed under **Apache-2.0** (see `NOTICE`).
- Repository: https://github.com/Alexios-M/SoloKV
- Paper (DELOS): https://doi.org/10.5281/zenodo.25782297
- Sponsor / 爱发电: https://ifdian.net/a/1024M
