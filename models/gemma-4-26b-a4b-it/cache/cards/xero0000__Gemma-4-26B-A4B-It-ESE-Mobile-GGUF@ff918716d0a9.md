---
license: gemma
base_model: google/gemma-4-26B-A4B-it
tags:
  - gguf
  - gemma4
  - moe
  - quantization
  - trellis
  - iq1_kt
  - iq3_ks_r16
  - mobile
  - android
  - expert-streaming-engine
  - ese
---

# Gemma-4-26B-A4B-It — ESE Mobile GGUF (`ESE-JCD5` + `IQ3_KS_R16`)

Custom mobile-first quantization of **`google/gemma-4-26B-A4B-it`** engineered specifically for **12 GB Android flagship smartphones** (verified live on a Samsung Galaxy S25 Ultra, Snapdragon 8 Elite) and **consumer NVIDIA GPUs**, powered by **[Expert Streaming Engine (ESE) v2.4.1](https://github.com/xero00000/expert-streaming-engine)**.

## ★ Recommended Download

| File | Size | Architecture Allocation | 12-Task Executable Code/Math/JSON | Galaxy S25 Ultra (12 GB) | 3-GPU Desktop CUDA |
|---|---:|---|---:|---:|---:|
| **`Gemma-4-26B-A4B-It-ESE-Pocket-KT1-KS3-JCD5.gguf`** ★ | **`7.49 GiB`** | `ffn_gate_up_exps`: `IQ1_KT`/`IQ2_KT` (`ESE_KT_JCD=5`) · `ffn_down_exps` (width `704`): **`IQ3_KS_R16`** (`3.19 bpw`, 16-row NEON+CUDA) · dense `ffn_down`: `IQ4_KS_R16` · attn/tied `token_embd`: `Q5_K`/`Q4_K` | **`12 / 12 (100.0%)`** | **`49.46 PP / 14.46 TG`** burst (`11.83` sustained, `4.94×` TTFT w/ `FlashKV`) | **`157.5 tok/s`** avg (`238.6` peak) |

### Why This Hybrid Quant Works So Well on Phones
1. **100% Width-704-Native ARM64 NEON & CUDA Kernels:** `Gemma-4-26B-A4B-It`'s `ffn_down_exps.weight` has row width `704` (`22 × 32`, not divisible by `256`). Pairing `IQ1_KT`/`IQ2_KT` (`ESE_KT_JCD=5`, 5-pass Joint Scale + Codeword Coordinate Descent) on the width-`2816` `ffn_gate_up_exps` (2/3 of MoE weights) with **`IQ3_KS_R16`** (`blck_size=32`, 16-row interleaved nonlinear 3-bit K-scale) on the sensitive `ffn_down_exps` preserves full ARM64 NEON `i8mm` + CUDA acceleration while delivering **12/12 (100%)** on executable Python (`LRUCache`, `merge_intervals`, Dijkstra, `Trie`, regex DP, topological sort, `O(log min(m,n))` median of two sorted arrays, binary search fix), algebra, combinatorics, modular arithmetic, and JSON tool-call tasks.
2. **Full 16-Token Partial-Prefix `FlashKV` Caching on UFS 4.0:** Unlike hybrid recurrent/DeltaNet models, Gemma-4 uses pure attention (`25×` SWA + `5×` Full Attn) with zero recurrent state — enabling ESE's `FlashKV` (`io_uring` + ARM64 hardware CRC32C) to persist and restore system prompts across turns and server restarts (**`6,197 ms → 1,255 ms` TTFT**, **`4.94×` faster**).
3. **Zero Engram Sidecar File:** Single `7.49 GiB` GGUF file — drop it into `/sdcard/Download/` and go.

### Ablation Comparison (12-Task Executable Suite, `enable_thinking: false`, `--jinja`)

| Candidate | Size | Score | Notes |
|---|---:|---:|---|
| Baseline (`ESE_KT_JCD=0`, same tensor map) | `7.49 GiB` | `11 / 12` (91.7%) | Missed `LRUCache` import |
| **★ `Gemma-4-26B-A4B-It-ESE-Pocket-KT1-KS3-JCD5.gguf`** (`JCD=5`) | **`7.49 GiB`** | **`12 / 12` (100.0%)** | **Selected release** — fits cleanly on 12 GB Android |
| `IQ2_KT` All-Layer Hybrid (`JCD=5`) | `8.08 GiB` | `10 / 12` (83.3%) | Larger footprint, lower score |

---

## Live Galaxy S25 Ultra Benchmarks (ESE v2.4.1)

Measured on a 12 GB Samsung Galaxy S25 Ultra (`SM-S938U1`, Snapdragon 8 Elite, UFS 4.0) with ESE v2.4.1 (`ggml_softcap_inplace` + `-b 256 -ub 128` cutting Gemma-4's CPU compute buffer from `1,029.50 MiB → 130.75 MiB`):

| Configuration (`8K` ctx, `q4_0` KV, `--defer-experts`) | Prefill (`tok/s`) | Decode (`tok/s`) | Key Telemetry |
|---|---:|---:|---|
| CPU (`-t 8`, `K=8`, burst) | **`49.46`** | **`14.46`** | `130.75 MiB` compute buffer (`-900 MiB`), `graph splits = 1` |
| CPU (`-t 8`, `-ser 4,0.15` / `TopK=6 + SER`, sustained 96t) | `42.43` | **`11.76 – 11.83`** | Thermal-Smart `walt` governor (`+69%` vs pinned `performance`) |
| `llama-server --jinja` + **`FlashKV` UFS 4.0 Prefix Cache** | `35.02` cold | `9.56 – 11.87` | **176 prefix tokens restored** after RAM flush (**`4.94×` faster TTFT**, survives restart) |
| `llama-server --jinja` + **`SAM` (`ngram-mod`)** (code refactor) | **`49.27`** | **`11.30`** (`+19%`) | Fast n-gram speculative drafts on code edits |

### ESE Studio Android (v2.4.1)

| Models & Auto-Discovery | AI Hotspot & Saved Profiles | TurboKV, FlashKV & Root Boost | 1-Tap Hermes Mobile Connect |
| :---: | :---: | :---: | :---: |
| ![Models](images/ese_studio_android_models.png) | ![Hotspot](images/ese_studio_android_hotspot.png) | ![Boost](images/ese_studio_android_boost.png) | ![Hermes](images/ese_studio_android_hermes.png) |

---

## How to Run

### Option 1: ESE Studio Android (Recommended — Saved Profiles + 1-Tap Hermes Mobile)
1. Install **[ESE Studio v2.4.1](https://github.com/xero00000/expert-streaming-engine/releases)** and copy `Gemma-4-26B-A4B-It-ESE-Pocket-KT1-KS3-JCD5.gguf` into `/sdcard/Download/`.
2. Open the **AI Hotspot** tab and select the model — ESE Studio automatically applies Gemma-4 defaults (`CPU`, `q4_0` KV, `8192` ctx, `FlashKV ON`, `SER 4,0.15`, `--jinja`, `-b 256 -ub 128`).
3. Tap **Save Profile** to pin a 1-tap `★` chip, then tap **Open Hermes** to connect **Hermes Mobile** directly to `http://127.0.0.1:8080/v1`.

### Option 2: ESE CLI (`llama-server` on Android / Linux / Desktop)
```bash
# Android ARM64 (Galaxy S25 Ultra — 130 MiB compute buffer + FlashKV UFS 4.0 + SER)
llama-server -m Gemma-4-26B-A4B-It-ESE-Pocket-KT1-KS3-JCD5.gguf   --host 0.0.0.0 --port 8080 -ngl 0 -t 8 -c 8192 -b 256 -ub 128   -fa on -ctk q4_0 -ctv q4_0 --defer-experts -ser 4,0.15 --jinja   --flash-kv-dir ./flashkv --flash-kv-ram-mib 128 --flash-kv-disk-mib 1024 --flash-kv-no-direct

# Desktop NVIDIA CUDA (157.5 tok/s avg)
llama-server -m Gemma-4-26B-A4B-It-ESE-Pocket-KT1-KS3-JCD5.gguf   -ngl 99 -fa on -c 32768 --jinja
```

Requires **Expert Streaming Engine (ESE) `v2.4.1`+** (`IQ3_KS_R16` `--defer-experts` & CUDA `mmq_id` support).
