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

This repository publishes a production-signed, **unified multi-TP Hyperflare (Flare)** multimodal runtime package for **DeepSeek-V4.1-Flash-1017**, compressed to **2.350 bpw Hybrid TrellisMX** (`2.389 bpw` with lossless inline CSF scales) with full-rank Quantization-Aware Distillation (QAD-v5), preserving **all 384 routed experts/layer** (zero expert pruning) and **full multimodal Vision** in **one single `gb202` core** (`370.52 GiB`, canonical `LCM=2` shared weights — zero weight duplication across `TP=1` and `TP=2`, **100% compatible with unmodified `ghcr.io/local-inference-lab/flare:release` `v0.7.4`**):

- **`TP=2` Resident (`gb202-tp2`, 2× 96 GB SM120 GPUs):** 100% resident in VRAM with **`8,192`-token** prefill chunks, vocabulary-parallel sampling, lossless SM120 kernel optimizations (`flashinfer#444, #476–#480, #381`), and zero-ABI SM120 recipe improvements — **`11.8 GiB` KV cache (`7.03M` KV tokens · `1,663` snapshots)**, **`31.8K tok/s`** cold prefill, **`264 tok/s`** `C=1`, **`568 tok/s`** `C=4`, **`803 tok/s`** `C=8`, and **`1,123–1,144 tok/s`** `C=16` sustained aggregate decode across `32K–128K` context!
- **`TP=2` Pooled Offload (`gb202-tp2-pool`, 2× 96 GB GPUs with `--pool-vram`):** Massive offload upgrade via [`hyperflare-recipes#366`](https://github.com/local-inference-lab/hyperflare-recipes/pull/366) + [`hyperflare-recipes#385`](https://github.com/local-inference-lab/hyperflare-recipes/pull/385) (exclusive 2-level `DEV_TO_HOST` swap + disjoint varrate RAM placement + offload VRAM diet) — **`42.8–42.9 GiB` (`25.72M–25.79M` KV tokens, `+3.5M` KV!)** at `--pool-vram 60G`, **`23,977 tok/s`** `128K` cold prefill (**`+23%`**), and **`1,022–1,045 tok/s`** `C=16` aggregate decode (**`+98%` / nearly 2×** prior `527.5 tok/s`, and `783–813 tok/s` even with `120G` RAM + Disk Engram!).
- **`TP=1` Tiered Offload (`gb202-tp1-pool`, 1× 96 GB SM120 GPU):** Zero-copy GPU-driven 3-tier MoE offload with Cold Wave (`wave_cap=64`) double-buffered prefill, learned V3 expert predictor, and capped 16-slot TrellisMX unpack — **`9.5–9.6 GiB` KV (`11.45M–11.59M` KV tokens — nearly 2× the prior `5.91M`!)** at `--pool-vram 64G`, **`11,392 tok/s`** `128K` cold prefill (**`+7%`**), **`175 tok/s`** `C=4` (`+52%`), **`186 tok/s`** `C=8` (`+86%`), and **`238–243 tok/s`** `C=16` (**`+105%` — over 2×** prior `118.8 tok/s` on a single 96 GB GPU!).

**Runtime package only:** This repository publishes the signed Flare runtime core on the [`gb202`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-2.35bpw-FLARE/tree/gb202) revision. Raw quantized checkpoints and quantization scripts are not published here. Flare is NVIDIA's native Rust inference runtime (no Python, no runtime compilation); Transformers, vLLM, SGLang, and llama.cpp cannot load this format.

### What's New in This Release (`gb202-tp1+tp2-202612140310` — Verified on Unmodified `flare:release v0.7.4`)

- **Exclusive 2-Level `DEV_TO_HOST` Swap & Disjoint Varrate RAM Placement ([`hyperflare-recipes#385`](https://github.com/local-inference-lab/hyperflare-recipes/pull/385)):** Eliminates duplicate VRAM/RAM expert copies on tight host-RAM workstations (`128–192 GiB` RAM) so `--pool-ram 60G` / `120G` keeps MoE experts disjoint across VRAM + RAM with zero NVMe thrashing.
- **Massive Offload Speed & KV Leap (`TP=1-pool` `+96%` KV / `2.05×` `C=16`, `TP=2-pool` `+3.5M` KV / `1.98×` `C=16`):**
  - Combines [`hyperflare-recipes#366`](https://github.com/local-inference-lab/hyperflare-recipes/pull/366) (demand-only knapsack placement, capped 16-slot parallel TrellisMX unpack, `-991 MiB/GPU` scratch reduction) with offload fixed-VRAM trimming (`12.08 GiB/GPU` on `gb202-tp2-pool`, `19.89 GiB` on `gb202-tp1-pool`).
  - `gb202-tp1-pool` (`--pool-vram 64G`): **`5.91M → 11.45M–11.59M` KV tokens (`+96%`)**, `128K` prefill **`10.6K → 11.4K`**, `C=16` decode **`118.8 → 243.3 tok/s` (`+105%`)**.
  - `gb202-tp2-pool` (`--pool-vram 60G`, RAM Engram): **`22.28M → 25.72M` KV tokens (`+3.44M`)**, `128K` prefill **`19.4K → 24.0K` (`+23%`)**, `C=16` decode **`527.5 → 1,044.9 tok/s` (`+98%`)**.
- **Lossless SM120 Kernel & Recipe Winners Integrated:**
  - [`flashinfer#444`](https://github.com/local-inference-lab/flashinfer/pull/444) (KV read-side tail masking & bounds hardening), [`flashinfer#381`](https://github.com/local-inference-lab/flashinfer/pull/381) (Lamport epoch collision fix), [`flashinfer#476–#480`](https://github.com/local-inference-lab/flashinfer/pull/476) + `#364/#265/#358/#263` (SM120 dense GEMM / MLA / MoE lossless optimizations), and [`hyperflare-recipes#281/#282/#285`](https://github.com/local-inference-lab/hyperflare-recipes/pull/281) (zero-ABI SM120 components & pure-GPU Triton `HostRowGather`).
  - Prefill chunk upgraded from `6,144` to **`8,192` tokens** across all 3 deployments while maintaining **`7.03M` KV tokens (`11.8 GiB`)** on `gb202-tp2` and boosting `128K C=16` decode to **`1,131–1,140 tok/s`**.
- **2× Full Verification Cycles Passed on Unmodified `flare:release v0.7.4` (`0` Failures, `0` Hangs):**
  - `gb202-tp2` passed **10/10** consecutive verification runs across 2 full cycles (`2× estonia 30/30`, `2× hotel 30/30`, `2× lavd 10/10`, `2× vision 12/12`, `2× llm_maxc C=16`: `1,144 @ 0K / 1,139 @ 32K`) with **0 errors, 0 stalls, and 0 server log errors**.
  - `gb202-tp2-pool` (both RAM and Disk Engram) and `gb202-tp1-pool` (both RAM and Disk Engram) all verified end-to-end (`'391'`, `'8'`, `8K–128K` prefill + `32K/128K` decode).
- **Sealed FP64 B200 KLD (`128 × 8,192`):** **`0.106979`** (`Top-1 = 90.34%`) — **-15.4% lower KLD** than prior 2.25 bpw TP=2 baselines (`0.1264`).

---

## Quick Start (`gb202`, Unmodified `ghcr.io/local-inference-lab/flare:release`)

Flare automatically selects the matching deployment (`gb202-tp2`, `gb202-tp2-pool`, or `gb202-tp1-pool`) from `--gpus` and `--pool-vram`, downloading only the shared canonical weights and the selected deployment's executables.

> **Required Environment Variable for Multi-GPU on `flare <= v0.7.4`:** Pass **`-e CUDA_DEVICE_MAX_CONNECTIONS=32`** on `TP=2` to prevent SM120 Copy-Engine queue aliasing under CUDA's default 8-connection limit.
>
> **Docker `io_uring` Note:** Whenever using **`--pool-vram` (offload / `-pool` deployments)** or **`--embedding-table-storage disk`**, always include **`--security-opt seccomp=unconfined`** so Flare's `io_uring` async transfer backend is permitted inside Docker. On Linux 6.8 kernels running `flare v0.7.4`, multi-100 GiB `io_uring` fixed-buffer registration can stall (fixed upstream in [`hyperflare-inference#1026`](https://github.com/NVIDIA/hyperflare-inference/pull/1026)); use Linux 6.12+ or `--embedding-table-storage ram` on `TP=2` resident.

### 1. `TP=2` Resident — Disk Engram (`2× 96 GB` SM120 GPUs, `~96–192 GiB` Host RAM, Fast NVMe)

```sh
docker run --pull=always --rm -it \
  --gpus '"device=0,1"' --ulimit memlock=-1:-1 \
  --security-opt seccomp=unconfined \
  -e CUDA_DEVICE_MAX_CONNECTIONS=32 \
  -p 127.0.0.1:8000:8000 \
  -v flare-home:/home/flare \
  ghcr.io/local-inference-lab/flare:release \
  run local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-2.35bpw-FLARE \
  --revision gb202 --filename model.safetensors \
  --gpus 0,1 --max-concurrency 16 --mtp-draft-tokens 7 \
  --mtp-adaptive-verification --mtp-max-verification-token-budget 64 \
  --mtp-adaptive-verification-alpha 1.0 --scheduler-policy balanced \
  --embedding-table-storage disk --embedding-table-cache-size 32G \
  --prefix-cache-memory 16G --kv-cache-limit memory \
  --host 0.0.0.0 --port 8000
```

*(Increase `--embedding-table-cache-size` up to `112G` on 192–256 GiB hosts to keep hot Engram rows cached in RAM.)*

### 2. `TP=2` Resident — RAM Engram (`2× 96 GB` SM120 GPUs, `>= 320 GiB` Host RAM)

Replace `--embedding-table-storage disk --embedding-table-cache-size 32G` with `--embedding-table-storage ram` (and omit `--security-opt seccomp=unconfined`) for maximum short-prompt TTFT, **`31.8K tok/s`** cold prefill, **`7.03M` KV tokens (`11.8 GiB`)**, and **`1,123–1,144 tok/s`** `C=16` decode.

### 3. `TP=2` Pooled Offload (`2× 96 GB` SM120 GPUs — Ultra-Large KV `25.7M` Tokens & `1,045 tok/s` `C=16`!)

```sh
docker run --pull=always --rm -it \
  --gpus '"device=0,1"' --ulimit memlock=-1:-1 \
  --security-opt seccomp=unconfined \
  -e CUDA_DEVICE_MAX_CONNECTIONS=32 \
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

*(For 192 GiB RAM hosts, use `--pool-ram 120G --embedding-table-storage disk --embedding-table-cache-size 8G --prefix-cache-memory 4G` — still delivers **`25.79M` KV tokens** and **`783–813 tok/s`** at `C=16`!)*

### 4. `TP=1` Single-GPU Tiered Offload (`1× 96 GB` SM120 GPU — `11.5M` KV Tokens & `243 tok/s` `C=16`!)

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
  --embedding-table-storage ram --prefix-cache-memory 12G \
  --kv-cache-limit memory --host 0.0.0.0 --port 8000
```

*(On 192–256 GiB RAM hosts, switch Engram to `--embedding-table-storage disk --embedding-table-cache-size 8G --prefix-cache-memory 4G`: delivers **`11.59M` KV tokens (`9.6 GiB`)**, `11.3K` `128K` prefill, and `180.8 tok/s` at `C=8`.)*

---

## Verified Serving Benchmarks (`RTX PRO 6000 Blackwell 96 GB`, Unmodified `flare:release v0.7.4`)

Measured on RTX PRO 6000 Blackwell GPUs (`600W` TDP, `PCIe 5.0 ×16`, `NVreg_EnablePCIERelaxedOrderingMode=1`, `llm_decode_bench.py --no-resume`):

### 1. `gb202-tp2` Resident (`2× 96 GB`, RAM Engram, `8,192` Prefill Chunk, `MTP-7`)

- **Live KV Cache Budget:** **`11.8 GiB` · `7,026,816` KV tokens** (`1,663` shared snapshot slots)
- **Standalone Cold Prefill (`C=1`, Client / Server GPU tok/s):**
  - `8K`: `27,831` / **`28,605 tok/s`** (`0.29 s`)
  - `32K`: `31,515` / **`31,817 tok/s`** (`1.04 s`)
  - `64K`: `31,645` / **`31,833 tok/s`** (`2.07 s`)
  - `128K`: `31,228` / **`31,355 tok/s`** (`4.20 s`)
- **Sustained Aggregate Decode (`tok/s`, 20s/cell):**

| Context | `C=1` | `C=4` | `C=8` | `C=16` |
|---|---:|---:|---:|---:|
| **`32K` ctx** | **`264.1`** | **`561.6`** | **`781.7`** | **`1,122.7`** *(soak `llm_maxc` `1,139`, `0K` `1,144`)* |
| **`128K` ctx** | **`261.3`** | **`568.1`** | **`803.0`** | **`1,131.3`** *(up to `1,139.7`)* |

### 2. Tiered Offload Deployments (`gb202-tp2-pool`, `gb202-tp1-pool`)

| Deployment / Config | GPUs | On-GPU KV Cache | `32K / 128K` `C=1` | `32K / 128K` `C=4` | `32K / 128K` `C=8` | `32K / 128K` `C=16` | `128K` Cold Prefill (Server) | Status |
|---|---|---:|---:|---:|---:|---:|---:|:-:|
| **`gb202-tp2-pool`** (`60G` VRAM, `160G` RAM, RAM Engram) | `2× 96 GB` | **`42.8 GiB` (`25.72M` tok)** | **`176.7 / 167.4`** | **`533.1 / 529.3`** | **`740.6 / 757.5`** | **`1,044.9 / 1,022.1`** | **`23,977 tok/s`** | PASS ✅ |
| **`gb202-tp2-pool`** (`60G` VRAM, `120G` RAM, Disk Engram `8G`) | `2× 96 GB` | **`42.9 GiB` (`25.79M` tok)** | `135.9 / 153.0` | `385.6 / 402.8` | `570.4 / 594.4` | **`783.4 / 813.4`** | `14,677 tok/s` | PASS ✅ |
| **`gb202-tp1-pool`** (`64G` VRAM, `160G` RAM, RAM Engram) | `1× 96 GB` | **`9.5 GiB` (`11.45M` tok)** | **`92.6 / 94.9`** | **`175.3 / 170.8`** | **`185.5 / 176.5`** | **`237.8 / 243.3`** | **`11,392 tok/s`** | PASS ✅ |
| **`gb202-tp1-pool`** (`64G` VRAM, `195G` RAM, Disk Engram `8G`) | `1× 96 GB` | **`9.6 GiB` (`11.59M` tok)** | `90.5 / 97.2` | `169.6 / 166.6` | `172.7 / 180.8` | — | `11,304 tok/s` | PASS ✅ |

---

## Official FP64 B200 KLD Evaluation

Evaluated directly from the merged on-disk checkpoint and lossless-CSF sidecars in exact **FP64 full-vocabulary arithmetic** (`129,280` vocab) against the sealed B200 teacher logits published by Brandon M. Music (`brandonmusic/DeepSeek-V4.1-Flash-1017-Teacher-Logits`, rev `68379d81e1d7c4fd7569b8499adc3ff7c7179362`):

| Model / Configuration | `windows-8192` KLD (`128×8K`) | `windows-8192` Top-1 | `windows-8192` `p99 / p99.9` | `cuts-2048` KLD (`512×2K`) | `cuts-2048` Top-1 | On-GPU KV (`2×96 GB`) |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: |
| **This Release (`2.350 bpw` Hybrid TrellisMX + Full-Rank QAD-v5, Unified TP=1/2 + Vision)** | **`0.106979`** (`[0.0826, 0.1333]`) | **`90.34%`** | **`1.845 / 4.622`** | **`0.067734`** (`[0.0621, 0.0736]`) | **`91.10%`** | **`11.8 GiB` · `7.03M` tok** |
| Brandon Music `tr3-qec-flare` (`2.25 bpw` pure E2M1, rank-32 LoRA, TP=2) | `0.1264` (`[0.1001, 0.1582]`) | `89.51%` | `2.10 / 5.44` | `0.0790` | `90.68%` | `12.0 GiB` · `6.77M` tok |
| **Delta vs 2.25 bpw TP=2** | **`-0.0194` (`-15.4%`)** | **`+0.83 pp`** | **`-12.2% / -15.0%`** | **`-0.0113` (`-14.3%`)** | **`+0.42 pp`** | `7.03M` KV w/ `8K` chunks + Vision |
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
- **2-Cycle Multi-Server Continuous Verification (`flare:release v0.7.4`):** **10/10 PASS** — `estonia` **`100.0%` (`60/60`)**, `hotel` **`100.0%` (`60/60`)**, `lavd` **`100.0%` (`20/20`)**, multimodal `vision` **`100.0%` (`24/24`)**, `C=16` burst (`1,142–1,144 @ 0K`, `1,123–1,139 @ 32K`) — **`0` errors, `0` hangs, `0` server log errors**.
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

### 2. SM120 P8 Roofline, Lossless Kernel Winners & Tiered Offload Stack
- **TrellisMX P8 Roofline & SM120 Kernels (`flashinfer#222, #228, #381, #444, #476–#480`):** Bit-exact `HMUL2+HFMA2+E2M1` packed decode & native `e2m1` QMMA, register-direct 1-bit CSF decode (`flashinfer#191`), Lamport epoch isolation (`flashinfer#381`), KV read-side tail masking (`flashinfer#444`), and lossless SM120 dense/MLA/MoE optimizations.
- **Exclusive 2-Level Offload & VRAM Diet (`hyperflare-recipes#366, #385, #281, #282, #285`):** Exclusive `DEV_TO_HOST` swap + disjoint varrate RAM placement, Cold Wave (`wave_cap=64`) double-buffered offload, capped 16-slot TrellisMX unpack, and pure-GPU zero-ABI Triton `HostRowGather`.

---

## Credits & Attribution

See [CREDITS.md](CREDITS.md) for full technical attribution across DeepSeek AI, NVIDIA Hyperflare, Luke Alonso, Brandon M. Music, Joshua Cartu, AzallazA, Martin Vit, and the Local Inference Lab community.
