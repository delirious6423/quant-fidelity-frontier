---
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
license: mit
pipeline_tag: image-text-to-text
tags:
- flare
- hyperflare
- vision
- multimodal
- trellismx
- procedural-npk
- e2m1
- e4m3
- mxfp8
- nvfp4
- fp8
- csf
- gb202
- tp1
- tp2
- unified-core
- tiered-offload
- tensor-parallel
---

# DeepSeek-V4.1-Flash-1017 Hybrid TrellisMX 2.35 bpw (Unified `TP=1 / TP=2` Multimodal FLARE Core)

This repository publishes a production-signed, **unified multi-TP Hyperflare (Flare)** multimodal runtime package for **DeepSeek-V4.1-Flash-1017**, compressed to **2.350 bpw Hybrid TrellisMX** (`2.389 bpw` with lossless inline CSF scales) with full-rank Quantization-Aware Distillation (QAD-v5), preserving **all 384 routed experts/layer** (zero expert pruning) and **full multimodal Vision** in **one single `gb202` core** (`370.51 GiB`, canonical `LCM=2` shared weights — zero weight duplication across `TP=1` and `TP=2`, **100% compatible with unmodified `ghcr.io/local-inference-lab/flare:release` `v0.7.4`**):

- **`TP=2` Resident (`gb202-tp2`, 2× 96 GB SM120 GPUs):** 100% resident in VRAM with vocabulary-parallel sampling, `6,144`-token prefill chunks, export-time flat VRAM packing, SM120 decode/PDL micro-fusions, and the [`flashinfer#381`](https://github.com/local-inference-lab/flashinfer/pull/381) Lamport epoch fix — **`11.8 GiB` KV cache (`7.03M` KV tokens · `1,664` snapshots, `+170K` KV!)**, **`32,609–32,700 tok/s`** cold prefill (**`+9.4%`** over prior `29.9K`!), **`277–279 tok/s`** `C=1`, **`588–590 tok/s`** `C=4`, **`787–790 tok/s`** `C=8`, and **`1,105–1,180 tok/s`** `C=16` sustained aggregate decode (at both `32K` and `128K` context!).
- **`TP=2` Pooled Offload (`gb202-tp2-pool`, 2× 96 GB GPUs with `--pool-vram`):** Optional pooled offload deployment for ultra-large KV capacity — **`37.0 GiB` (`22.28M` KV tokens)** at `--pool-vram 60G` (`4.61M` KV default), **`19,442 tok/s`** prefill, **`527.5 tok/s`** `C=16` aggregate.
- **`TP=1` Tiered Offload (`gb202-tp1-pool`, 1× 96 GB SM120 GPU):** Zero-copy GPU-driven 3-tier MoE offload (`0.000 MB` D2D, `0` runtime D2H) with Cold Wave (`wave_cap=64`) double-buffered prefill and learned V3 expert predictor — **`4.9 GiB` KV (`5.91M` KV tokens)** at `--pool-vram 64G` (`10,630 tok/s` prefill, **`120.0 tok/s`** `C=1` per-user), or **`1.7 GiB` KV (`1.94M` KV tokens)** at `--pool-vram 68900M` (**`10,754 tok/s`** prefill, **`129.7 tok/s`** `C=16` aggregate).

**Runtime package only:** This repository publishes the signed Flare runtime core on the [`gb202`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-2.35bpw-FLARE/tree/gb202) revision. Raw quantized checkpoints and quantization scripts are not published here. Flare is NVIDIA's native Rust inference runtime (no Python, no runtime compilation); Transformers, vLLM, SGLang, and llama.cpp cannot load this format.

### What's New in This Rebuild (`gb202` — Verified on Unmodified `flare:release v0.7.4`)

- **Critical Multi-GPU Deadlock Fix ([`flashinfer#381`](https://github.com/local-inference-lab/flashinfer/pull/381)):** Fixes a Lamport epoch offset collision (`0x90c` vs `0x914`) between `OneshotLaunch` and `ClusterMhcAllReducePostYNorm` on the shared 2-slot Lamport buffer — eliminating multi-GPU CUDA-graph replay deadlocks under sustained `C=16` serving.
- **`+9.4%` Faster Cold Prefill & `+170K` More KV Cache on `TP=2`:** Cold prefill rises to **`32,700 tok/s`** (`32K`) / **`32,609 tok/s`** (`128K`) server (up from `29.9K`), while on-GPU KV budget increases from `6.86M` (`11.5 GiB`) to **`7.03M` KV tokens (`11.8 GiB`, `1,664` snapshots)**.
- **2-Hour Multi-Server Continuous Soak Verified (`0` Failures, `0` Hangs):** Ran continuously for **>2 hours (`7,285 s`)** simultaneously with MXFP4 `TP=4`, MXFP4 `TP=3`, and TrellisMX 3.00 on the same host (`57` completed runs / `12` full cycles): `estonia` **`100.0%` (`11/11`)**, `hotel` `98.5%`, `lavd` **`100.0%` (`12/12`)**, `vision` **`100.0%` (`144/144` images)**, `C=16` burst avg **`1,157`** (max **`1,178`**) @ `0K` / **`1,160`** (max **`1,180`**) @ `32K` — **zero errors, zero stalls, zero hangs**.
- **All 3 Unified Deployments Gate-A Verified on `flare:release v0.7.4`:** `gb202-tp2`, `gb202-tp2-pool`, and `gb202-tp1-pool` all verified end-to-end (`Sanity '391'`, `Vision 'Red'`).
- **Sealed FP64 B200 KLD (`128 × 8,192`):** **`0.106979`** (`Top-1 = 90.34%`) — **-15.4% lower KLD** than prior 2.25 bpw TP=2 baselines (`0.1264`).

---

## Quick Start (`gb202`, Unmodified `ghcr.io/local-inference-lab/flare:release`)

Flare automatically selects the matching deployment (`gb202-tp2`, `gb202-tp2-pool`, or `gb202-tp1-pool`) from `--gpus` and `--pool-vram`, downloading only the shared canonical weights and the selected deployment's executables.

> **Docker `io_uring` Note:** Whenever using **`--pool-vram` (offload / `-pool` deployments)** or **`--embedding-table-storage disk`**, always include **`--security-opt seccomp=unconfined`** so Flare's `io_uring` async transfer backend is permitted inside Docker.

### 1. `TP=2` Resident — Disk Engram (`2× 96 GB` SM120 GPUs, `~70–150 GiB` Host RAM)

```sh
docker run --pull=always --rm -it \
  --gpus '"device=0,1"' --ulimit memlock=-1:-1 \
  --security-opt seccomp=unconfined \
  -p 127.0.0.1:8000:8000 \
  -v flare-home:/home/flare \
  ghcr.io/local-inference-lab/flare:release \
  run local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-2.35bpw-FLARE \
  --revision gb202 --filename model.safetensors \
  --gpus 0,1 --max-concurrency 16 --mtp-draft-tokens 7 \
  --mtp-adaptive-verification --mtp-max-verification-token-budget 64 \
  --mtp-adaptive-verification-alpha 1.0 --scheduler-policy balanced \
  --embedding-table-storage disk --embedding-table-cache-size 112G \
  --prefix-cache-memory 32G --kv-cache-limit memory \
  --host 0.0.0.0 --port 8000
```

### 2. `TP=2` Resident — RAM Engram (`2× 96 GB` SM120 GPUs, `>= 320 GiB` Host RAM)

Replace `--embedding-table-storage disk --embedding-table-cache-size 112G` with `--embedding-table-storage ram` (and omit `--security-opt seccomp=unconfined`) for maximum short-prompt TTFT, **`32,700 tok/s`** cold prefill, **`7.03M` KV tokens (`11.8 GiB`)**, and **`1,105–1,180 tok/s`** `C=16` decode.

### 3. `TP=2` Pooled Offload (`2× 96 GB` SM120 GPUs — Ultra-Large KV up to `22.28M` Tokens)

```sh
docker run --pull=always --rm -it \
  --gpus '"device=0,1"' --ulimit memlock=-1:-1 \
  --security-opt seccomp=unconfined \
  -p 127.0.0.1:8000:8000 \
  -v flare-home:/home/flare \
  ghcr.io/local-inference-lab/flare:release \
  run local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-2.35bpw-FLARE \
  --revision gb202 --filename model.safetensors \
  --gpus 0,1 --pool-vram 60G --pool-ram 160G \
  --max-concurrency 16 --mtp-draft-tokens 7 \
  --mtp-adaptive-verification --mtp-max-verification-token-budget 64 \
  --mtp-adaptive-verification-alpha 1.0 --scheduler-policy balanced \
  --embedding-table-storage ram --prefix-cache-memory 32G \
  --kv-cache-limit memory --host 0.0.0.0 --port 8000
```

### 4. `TP=1` Single-GPU Tiered Offload (`1× 96 GB` SM120 GPU + `>= 256–384 GiB` Host RAM)

```sh
docker run --pull=always --rm -it \
  --gpus '"device=0"' --ulimit memlock=-1:-1 \
  --security-opt seccomp=unconfined \
  -p 127.0.0.1:8000:8000 \
  -v flare-home:/home/flare \
  ghcr.io/local-inference-lab/flare:release \
  run local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-2.35bpw-FLARE \
  --revision gb202 --filename model.safetensors \
  --gpus 0 --pool-vram 64G --pool-ram 160G \
  --max-concurrency 16 --mtp-draft-tokens 7 \
  --mtp-adaptive-verification --mtp-max-verification-token-budget 64 \
  --mtp-adaptive-verification-alpha 1.0 --scheduler-policy balanced \
  --embedding-table-storage ram --prefix-cache-memory 32G \
  --kv-cache-limit memory --host 0.0.0.0 --port 8000
```

*(Use `--pool-vram 64G` for **`4.9 GiB` / `5.91M` KV tokens** and `120.0 tok/s` `C=1` per-user decode, or `--pool-vram 68900M` for **`1.7 GiB` / `1.94M` KV tokens**, `10,754 tok/s` prefill, and `129.7 tok/s` `C=16` decode. For hosts with `< 384 GiB` RAM, switch Engram to `--embedding-table-storage disk --embedding-table-cache-size 112G`.)*

---

## Verified Serving Benchmarks (`RTX PRO 6000 Blackwell 96 GB`, Unmodified `flare:release v0.7.4`)

### 1. New `gb202-tp2` Resident Gate-A & 2h Soak Matrix (`llm_decode_bench.py`, RAM Engram)

- **Live KV Cache Budget:** **`11.8 GiB` · `7,031,552` KV tokens** (`1,664` shared snapshot slots)
- **Standalone Cold Prefill (`C=1`, Server GPU tok/s):** **`8K`: `29,600`** · **`32K`: `32,700`** · **`128K`: `32,609 tok/s`** (**`+9.4%`** vs prior `29.9K`!)
- **Sustained Aggregate Decode (`tok/s`):**

| Context | `C=1` | `C=4` | `C=8` | `C=16` |
|---|---:|---:|---:|---:|
| **`32K` ctx** | **`277.0`** | **`587.5`** | **`786.8`** | **`1,105.2`** *(soak avg `1,160`, max **`1,180`**)* |
| **`128K` ctx** | **`279.3`** | **`590.3`** | **`789.6`** | **`1,104.5`** |

### 2. Tiered Offload Deployments (`gb202-tp2-pool`, `gb202-tp1-pool`)

| Deployment / Config | GPUs | On-GPU KV Cache | `C=1` Agg (`per-user`) | `C=4` Agg | `C=8` Agg | `C=16` Agg | Cold Prefill | Status |
|---|---|---:|---:|---:|---:|---:|---:|:-:|
| `TP=2` Offload `60G` RAM (`gb202-tp2-pool`) | `2× 96 GB` | **`37.0 GiB` (`22.28M` tok)** *(default `4.61M`)* | `175.5` (`188.4`) | `326.5` | `371.4` | `527.5` | `19,442 tok/s` | Gate A PASS ✅ |
| `TP=1` Offload `64G` RAM (`gb202-tp1-pool`) | `1× 96 GB` | **`4.9 GiB` (`5.91M` tok)** | **`103.7`** (`120.0`) | `115.1` | `99.7` | `118.8` | `10,630 tok/s` | Gate A PASS ✅ |
| `TP=1` Offload `68900M` RAM (`gb202-tp1-pool`) | `1× 96 GB` | **`1.7 GiB` (`1.94M` tok)** | `96.9` (`110.0`) | `115.4` | `110.4` | **`129.7`** | **`10,754 tok/s`** | Gate A PASS ✅ |

---

## Official FP64 B200 KLD Evaluation

Evaluated directly from the merged on-disk checkpoint and lossless-CSF sidecars in exact **FP64 full-vocabulary arithmetic** (`129,280` vocab) against the sealed B200 teacher logits published by Brandon M. Music (`brandonmusic/DeepSeek-V4.1-Flash-1017-Teacher-Logits`, rev `68379d81e1d7c4fd7569b8499adc3ff7c7179362`):

| Model / Configuration | `windows-8192` KLD (`128×8K`) | `windows-8192` Top-1 | `windows-8192` `p99 / p99.9` | `cuts-2048` KLD (`512×2K`) | `cuts-2048` Top-1 | On-GPU KV (`2×96 GB`) |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: |
| **This Release (`2.350 bpw` Hybrid TrellisMX + Full-Rank QAD-v5, Unified TP=1/2 + Vision)** | **`0.106979`** (`[0.0826, 0.1333]`) | **`90.34%`** | **`1.845 / 4.622`** | **`0.067734`** (`[0.0621, 0.0736]`) | **`91.10%`** | **`11.8 GiB` · `7.03M` tok** |
| Brandon Music `tr3-qec-flare` (`2.25 bpw` pure E2M1, rank-32 LoRA, TP=2) | `0.1264` (`[0.1001, 0.1582]`) | `89.51%` | `2.10 / 5.44` | `0.0790` | `90.68%` | `12.0 GiB` · `6.77M` tok |
| **Delta vs 2.25 bpw TP=2** | **`-0.0194` (`-15.4%`)** | **`+0.83 pp`** | **`-12.2% / -15.0%`** | **`-0.0113` (`-14.3%`)** | **`+0.42 pp`** | `7.03M` KV w/ `6K` chunks + Vision |
| *Reference: 3-card K3 (pre-QAD, 3×96 GB)* | *`0.1300`* | *—* | *—* | *`0.0664`* | *—* | *3× 96 GB* |
| *Reference: 4-card K4 (pre-QAD, 4×96 GB)* | *`0.1097`* | *—* | *—* | *`0.0498`* | *—* | *4× 96 GB* |

### 11-Domain KLD Breakdown (Sealed B200 FP64 Full Eval)

| Domain | `windows-8192` KLD | `cuts-2048` KLD |
| :--- | ---: | ---: |
| `longctx` | `0.008323` | `0.015386` |
| `chat_if` | `0.025032` | `0.040798` |
| `code` | `0.026076` | `0.035530` |
| `math` | `0.027297` | `0.028452` |
| `multilingual` | `0.028596` | `0.043045` |
| `science` | `0.032462` | `0.039548` |
| `safety` | `0.049371` | `0.056972` |
| `legal` | `0.059965` | `0.068387` |
| `pretrain` | `0.092732` | `0.097041` |
| `swe` | `0.197522` | `0.084802` |
| `agentic` | `0.423465` | `0.185955` |
| **Overall Mean (Median)** | **`0.106979` (`0.00557`)** | **`0.067734` (`0.00830`)** |

### Live End-to-End Verification (Signed Core, Zero Accuracy Regression)
- **2-Hour Multi-Server Continuous Soak:** `estonia` `100.0%` (`11/11`), `lavd` `100.0%` (`12/12`), `vision` `100.0%` (`144/144`), `hotel` `98.5%`, `0` errors / `0` hangs.
- **Tool Calling & Multi-Turn Parity (`14` cases):** `14 / 14` (**100.0%**, `10/10` tools + `4/4` multi-turn) on both `TP=2` and `TP=1`.
- **Long-Context Needle Recall (`8K / 24K / 48K`):** `24 / 24` (**100.0%**)
- **Paired 100-Task `SWE-bench_Verified` (65-turn agentic harness):** `51 / 100` (`0` broken JSON payloads across `4,301` tool calls)
- **Live Top-5 Token Agreement vs Native MXFP4 TP=4 (`146` probes):** **`97.3%`** (vs `92.5%` on 2.25 bpw TP=2)

---

## How This Model & Runtime Were Built

### 1. Quantization & Full-Rank QAD-v5 Pipeline
Built on top of [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (MIT) and Brandon M. Music's **TrellisMX** procedural NPK format:
- **Hybrid 4-Rate TrellisMX Alphabet (`2.350 bpw` raw / `2.389 bpw` lossless inline CSF):** Exact Multiple-Choice Knapsack (MCKP) allocation across all `40 × 384 = 15,360` routed experts (`k2 = 9,328`, `p25 = 3,012`, `k3 = 2,170` using `E2M1` with pregain `1.40`, plus `k4 = 850` using higher-precision `E4M3`), quantized via H128 + Viterbi/LDLQ (`alpha_max=0.75, denom=256, percdamp=0.30`) with zero expert pruning.
- **Zero-VRAM-Overhead `[1, 32]` MXFP8 Dense Carriers:** Upgrades trainable attention (`wq_b, wkv, wo_a, wo_b`) and `shared_experts` from `[32, 32]` to `[1, 32]` per-row UE8M0 blocks (`32×` finer scale granularity; `0 B` extra resident VRAM).
- **Full-Rank MXFP8-STE + 5-Scale QAD-v5 (`100.66M` tokens):** Direct full-rank Straight-Through Estimation over `~7.0B` non-routed parameters plus all 5 coupled Hadamard-boundary scales under a two-wave curriculum (`50.33M` Wave 1 + `50.33M` Wave 2) using exact `(K+1)`-bucket tail-exact sparse KL distillation, preserving full Vision encoder & aligner weights, DSpark MTP, and DSA components.

### 2. SM120 P8 Roofline, Decode Micro-Fusions, PDL & Tiered Offload Stack
- **TrellisMX P8 Roofline (`flashinfer#222`, `#228`, `#381`):** Bit-exact `HMUL2+HFMA2+E2M1` packed decode & native `e2m1` QMMA, register-direct 1-bit CSF decode (`flashinfer#191`), Lamport epoch isolation (`flashinfer#381`), and zero-copy GPU-driven tiered offload unpack kernels.
- **Cold Wave (`wave_cap=64`) Double-Buffered Offload & Flat VRAM Packing:** Eliminates cold-wave stalls on single-GPU prefill (`7,238 → 10,754 tok/s`, **`+48.6%`**), GPU-side abort-safety, and export-time flat memory pool strip-packing (`7.03M` KV on `TP=2`, 100% compatible with unmodified `flare:release`).

---

## Credits & Attribution

See [CREDITS.md](CREDITS.md) for full technical attribution across DeepSeek AI, NVIDIA Hyperflare, Luke Alonso, Brandon M. Music, Joshua Cartu, AzallazA, Martin Vit, and the Local Inference Lab community.
