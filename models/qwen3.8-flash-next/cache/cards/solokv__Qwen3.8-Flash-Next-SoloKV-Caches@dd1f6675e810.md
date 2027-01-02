---
license: apache-2.0
base_model: Qwen/Qwen3.8-Flash-Next
tags:
- solokv
- delos
- kv-cache
- qwen3.8-flash-next
- vllm
- llama.cpp
- gguf
---

# Qwen3.8-Flash-Next-SoloKV-Caches

Official calibrated cross-layer shared-KV projection weights for **`Qwen/Qwen3.8-Flash-Next`** (125B-A5B, 48 layers, 12 QSA full-attention layers merged into 1 single shared KV cache slot), based on ***DELOS: Depth-Independent KV Caching for Pretrained Language Models*** ([DOI: 10.5281/zenodo.25782297](https://doi.org/10.5281/zenodo.25782297)).

- **Zero base-weight edits**: Mounts on top of existing `Qwen3.8-Flash-Next` `.safetensors` (`BF16`, `FP8`, `AWQ`, `GPTQ`) or `.gguf` (`UD-IQ4_XS`, `UD-Q2_K_XL`, `UD-Q3_K_XL`, `Q4_K_M`, `Q8_0`) checkpoints and reverts cleanly upon removal.
- **Included files**:
  - `.safetensors` (for `vLLM 0.36+` & PyTorch): `solokv_bf16.safetensors` (`6×`), `solokv_fp8.safetensors` (`12×`), `solokv_int4.safetensors` (`24×`), `solokv_extreme.safetensors` (`48×`), `solokv_manifest.json`
  - `.gguf` sidecars (for `llama.cpp`): `solokv_bf16.gguf`, `solokv_fp8.gguf`, `solokv_int4.gguf`, `solokv_extreme.gguf`

## Verified End-to-End Benchmarks (`Qwen3.8-Flash-Next`, A100-40GB)

| Configuration | Nominal KV Ratio | WikiText-2 PPL | GSM8K Math (60) | HumanEval Code (64) | 8K–256K NIAH | 256K Attention KV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Official 12-Layer KV (`UD-IQ4_XS`) | 1× | `2.9330` | `52/60 (86.7%)` | `61/64 (95.3%)` | `5/5 (100%)` | `6,168.0 MiB` |
| **SoloKV-FP8 (`Q8_0` shared slot)** | **12×** | **`3.0688`** | **`54/60 (90.0%)`** | **`61/64 (95.3%)`** | **`10/10 (100%)`** | **`591.3 MiB (10.4×)`** |
| **SoloKV-INT4 (`Q4_0` shared slot)** | **24×** | **`3.0859`** | **`56/60 (93.3%)`** | **`62/64 (96.9%)`** | **`10/10 (100%)`** | **`313.2 MiB (19.7×)`** |

## Quick Start

```bash
# vLLM 0.36+ (zero-touch overlay on existing local Qwen3.8-Flash-Next checkpoint):
pip install "solokv[vllm]"
solokv serve /path/to/Qwen3.8-Flash-Next-FP8 --caches solokv/Qwen3.8-Flash-Next-SoloKV-Caches

# llama.cpp (sidecar mount on any local Qwen3.8-Flash-Next GGUF):
llama-server -m Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf --solokv-caches solokv_int4.gguf -c 262144 -ngl 99
```

## License & Citation

SoloKV projection weights are released under **Apache-2.0**. Base model weights (`Qwen/Qwen3.8-Flash-Next`) remain subject to the Qwen Community License 1.0.

- Repository: https://github.com/Alexios-M/SoloKV
- Paper (DELOS): https://doi.org/10.5281/zenodo.25782297
- Sponsor / 爱发电: https://ifdian.net/a/1024M
