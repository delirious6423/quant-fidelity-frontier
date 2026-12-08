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

This repository publishes a production-signed, **unified multi-TP Hyperflare (Flare)** multimodal runtime package for **DeepSeek-V4.1-Flash-1017**, compressed to **2.350 bpw Hybrid TrellisMX** (`2.389 bpw` with lossless inline CSF scales) with full-rank Quantization-Aware Distillation (QAD-v5), preserving **all 384 routed experts/layer** (zero expert pruning) and **full multimodal Vision** in **one single `gb202` core** (`370.58 GiB`, canonical `LCM=2` shared weights — zero weight duplication across `TP=1` and `TP=2`):

- **`TP=2` Resident (`gb202-tp2`, 2× 96 GB SM120 GPUs):** 100% resident in VRAM with vocabulary-parallel sampling, `6,144`-token prefill chunks, export-time flat VRAM packing, and SM120 decode/PDL micro-fusions — **`11.5 GiB` KV cache (`6.86M` KV tokens · `1,622` snapshots)**, **`29,886 tok/s`** cold prefill (RAM) / **`27,963 tok/s`** (Disk 112G), **`332.7–338.4 tok/s`** `C=1` (`339.4–342.2` per-user, **`8.11–8.28 ms/round`**), **`569.4 tok/s`** `C=4`, **`756.1 tok/s`** `C=8`, and **`1,092.2 tok/s`** (`1,111.7` peak) `C=16` aggregate decode.
- **`TP=2` Pooled Offload (`gb202-tp2-pool`, 2× 96 GB GPUs with `--pool-vram`):** Optional pooled offload deployment for ultra-large KV capacity — **`37.0 GiB` (`22.28M` KV tokens · `5,270` snapshots)** at `--pool-vram 60G`, **`19,442 tok/s`** prefill, **`188.4 tok/s`** `C=1` per-user, **`527.5 tok/s`** `C=16` aggregate.
- **`TP=1` Tiered Offload (`gb202-tp1-pool`, 1× 96 GB SM120 GPU):** Zero-copy GPU-driven 3-tier MoE offload (`0.000 MB` D2D, `0` runtime D2H) with Cold Wave (`wave_cap=64`) double-buffered prefill and learned V3 expert predictor — **`4.9 GiB` KV (`5.91M` KV tokens)** at `--pool-vram 64G` (`10,630 tok/s` prefill, **`120.0 tok/s`** `C=1` per-user, `118.8 tok/s` `C=16`), or **`1.7 GiB` KV (`1.94M` KV tokens)** at `--pool-vram 68900M` (**`10,754 tok/s`** prefill, **`129.7 tok/s`** `C=16` aggregate, `115.5 tok/s` at 9K context).

**Runtime package only:** This repository publishes the signed Flare runtime core on the [`gb202`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-2.35bpw-FLARE/tree/gb202) revision. Raw quantized checkpoints and quantization scripts are not published here. Flare is NVIDIA's native Rust inference runtime (no Python, no runtime compilation); Transformers, vLLM, SGLang, and llama.cpp cannot load this format.

### Highlights (`gb202` — Verified on Unmodified Upstream `flare:release`, RTX PRO 6000 Blackwell 96 GB)

- **Sealed FP64 B200 KLD (`128 × 8,192`):** **`0.106979`** (`Top-1 = 90.34%`) — **-15.4% lower KLD** than prior 2.25 bpw TP=2 baselines (`0.1264`), and lower than pre-QAD 4-card K4 (`0.1097`) on only 2 GPUs.
- **Sealed FP64 B200 KLD (`512 × 2,048`):** **`0.067734`** (`Top-1 = 91.10%`) — **-14.3% lower KLD** than 2.25 bpw TP=2 (`0.0790`).
- **SM120 Decode Micro-Fusions + PDL + Flat VRAM Packing:** Single-launch `ReadOnlyFnFusedM18` + `ClusterMhcAR` PDL overlap, single-launch `FusedRouterTopK` with `LDG.E.NA` prefetch, `P8CoupledTopKSum` & KV-cache PDL chaining, `dma_sm_copy` local D2D replacement, and export-time flat pool compaction — delivering **`-11.3%` lower `C=1` step latency (`9.33 → 8.28 ms/round`)**, **`+14%` to `+23%` higher `C=16` throughput (`1,092–1,112 tok/s`)**, and **`+190K` more on-GPU KV tokens (`11.2 → 11.5 GiB` / `6.86M` tokens)** even while upgrading prefill chunks from `5,120` to `6,144` tokens!
- **Full Multimodal Vision Enabled:** Native DeepSeek-V4.1 Vision encoder + spatial aligner (`--image-concurrency 1`, patch graphs `576 / 1,152 / 2,304 / 4,608 / 9,216`) live-verified **`12/12 PASS`** on both `TP=2` resident and `TP=1` offload (`bar-chart reasoning` in `0.20 s` on `TP=2`).
- **Zero-Copy `nsys`-Verified Execution:** `0.000 MB` CUDA D2D copies on both `TP=2` and `TP=1`, and `0` runtime D2H writebacks (`0.95 MB` telemetry only on `TP=1`), verified directly with unmodified public `ghcr.io/local-inference-lab/flare:release` (`v0.7.0`).

---

## Quick Start (`gb202`, Unmodified `ghcr.io/local-inference-lab/flare:release`)

Flare automatically selects the matching deployment (`gb202-tp2`, `gb202-tp2-pool`, or `gb202-tp1-pool`) from `--gpus` and `--pool-vram`, downloading only the shared canonical weights and the selected deployment's executables.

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

Replace `--embedding-table-storage disk --embedding-table-cache-size 112G` with `--embedding-table-storage ram` (and omit `--security-opt seccomp=unconfined`) for maximum short-prompt TTFT, **`29,886 tok/s`** cold prefill, and **`1,092–1,112 tok/s`** `C=16` decode.

### 3. `TP=1` Single-GPU Tiered Offload (`1× 96 GB` SM120 GPU + `>= 256–384 GiB` Host RAM)

```sh
docker run --pull=always --rm -it \
  --gpus '"device=0"' --ulimit memlock=-1:-1 \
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

*(Use `--pool-vram 64G` for **`4.9 GiB` / `5.91M` KV tokens** and `120.0 tok/s` `C=1` per-user decode, or `--pool-vram 68900M` for **`1.7 GiB` / `1.94M` KV tokens**, `10,754 tok/s` prefill, and `129.7 tok/s` `C=16` decode. For hosts with `< 384 GiB` RAM, switch Engram to `--embedding-table-storage disk --embedding-table-cache-size 112G` with `--security-opt seccomp=unconfined`. For `TP=2` ultra-large KV capacity (`37.0 GiB / 22.28M` KV tokens), pass `--gpus 0,1 --pool-vram 60G --pool-ram 160G`.)*

---

## Official FP64 B200 KLD Evaluation

Evaluated directly from the merged on-disk checkpoint and lossless-CSF sidecars in exact **FP64 full-vocabulary arithmetic** (`129,280` vocab) against the sealed B200 teacher logits published by Brandon M. Music (`brandonmusic/DeepSeek-V4.1-Flash-1017-Teacher-Logits`, rev `68379d81e1d7c4fd7569b8499adc3ff7c7179362`):

| Model / Configuration | `windows-8192` KLD (`128×8K`) | `windows-8192` Top-1 | `windows-8192` `p99 / p99.9` | `cuts-2048` KLD (`512×2K`) | `cuts-2048` Top-1 | On-GPU KV (`2×96 GB`) |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: |
| **This Release (`2.350 bpw` Hybrid TrellisMX + Full-Rank QAD-v5, Unified TP=1/2 + Vision)** | **`0.106979`** (`[0.0826, 0.1333]`) | **`90.34%`** | **`1.845 / 4.622`** | **`0.067734`** (`[0.0621, 0.0736]`) | **`91.10%`** | **`11.5 GiB` · `6.86M` tok** |
| Brandon Music `tr3-qec-flare` (`2.25 bpw` pure E2M1, rank-32 LoRA, TP=2) | `0.1264` (`[0.1001, 0.1582]`) | `89.51%` | `2.10 / 5.44` | `0.0790` | `90.68%` | `12.0 GiB` · `6.77M` tok |
| **Delta vs 2.25 bpw TP=2** | **`-0.0194` (`-15.4%`)** | **`+0.83 pp`** | **`-12.2% / -15.0%`** | **`-0.0113` (`-14.3%`)** | **`+0.42 pp`** | `6.86M` KV w/ `6K` chunks + Vision |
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

---

## Measured Serving Performance (`RTX PRO 6000 Blackwell 96 GB`, Unmodified `flare:release`)

All numbers measured on dedicated GPUs (`PCIe 5.0 ×16`, `NVreg_EnablePCIERelaxedOrderingMode=1`, `MTP-7` adaptive verification, `6,144`-token prefill chunks, `0` prefix cache, `--image-concurrency 1`). `TP=2` resident decode figures report warm-scheduler 3-run median (and peak):

### Decode & KV Capacity (`TP=2` Resident, `TP=2` Offload, `TP=1` Offload)

| Deployment / Config | GPUs | On-GPU KV Cache | `C=1` Agg (`per-user`) | `C=4` Agg | `C=8` Agg | `C=16` Agg | `9K` Long-Ctx Decode | Vision / Tool+MT |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`TP=2` Resident RAM (`gb202-tp2`)** | `2× 96 GB` | **`11.5 GiB` (`6.86M` tok)** | **`332.7`** (`339.4`, `8.28 ms/rd`) | **`569.4`** (`574.7` pk) | **`756.1`** (`767.0` pk) | **`1,092.2`** (`1,111.7` pk) | **`315.3 tok/s`** (`346.7` pk) | `12/12` · `14/14` |
| **`TP=2` Resident Disk `112G` (`gb202-tp2`)** | `2× 96 GB` | **`11.5 GiB` (`6.86M` tok)** | `301.8–326.6` (`342.2` pk, `8.11 ms/rd`) | `539.9` (`542.8` pk) | `731.1` (`753.4` pk) | **`1,074.1`** (`1,087.7` pk) | — | — |
| `TP=2` Offload `60G` RAM (`gb202-tp2-pool`) | `2× 96 GB` | **`37.0 GiB` (`22.28M` tok)** | `175.5` (`188.4`) | `326.5` | `371.4` | `527.5` | — | — |
| **`TP=1` Offload `64G` RAM (`gb202-tp1-pool`)** | `1× 96 GB` | **`4.9 GiB` (`5.91M` tok)** | **`103.7`** (`120.0`) | `115.1` | `99.7` | `118.8` (`148.4` nsys) | — | `12/12` · `14/14` |
| **`TP=1` Offload `68900M` RAM (`gb202-tp1-pool`)** | `1× 96 GB` | **`1.7 GiB` (`1.94M` tok)** | `96.9` (`110.0`) | `115.4` | `110.4` | **`129.7`** | **`115.5 tok/s`** (`121.3` pk) | — |

### Cold Prefill Throughput (`cached = 0–1`, `6,144`-token chunks)

| Prompt Length | `TP=2` Resident RAM | `TP=2` Resident Disk `112G` | `TP=2` Offload `60G` RAM | `TP=1` Offload `64G` RAM | `TP=1` Offload `68900M` RAM |
|---:|---:|---:|---:|---:|---:|
| `3.0K` tok | **`19,823 tok/s`** (`0.151 s`) | — | — | — | — |
| `5.9K` tok | **`25,812 tok/s`** (`0.230 s`) | — | — | — | — |
| `11.8K` tok | **`27,188 tok/s`** (`0.434 s`) | — | `17,287 tok/s` (`0.676 s`) | `9,003 tok/s` (`1.298 s`) | `8,965 tok/s` (`1.303 s`) |
| `23.4K` tok | **`29,290 tok/s`** (`0.800 s`) | — | — | — | — |
| `46.5K` tok | **`29,886 tok/s`** (`1.556 s`) | `26,393 tok/s` (`1.762 s`) | `19,211 tok/s` (`2.430 s`) | `10,451 tok/s` (`4.466 s`) | `10,536 tok/s` (`4.430 s`) |
| `93.1K` tok | **`29,745 tok/s`** (`3.128 s`) | **`27,963 tok/s`** (`3.328 s`) | **`19,442 tok/s`** (`4.807 s`) | **`10,630 tok/s`** (`8.792 s`) | **`10,754 tok/s`** (`8.690 s`) |
| `186.3K` tok | **`28,754 tok/s`** (`6.478 s`) | `27,589 tok/s` (`6.751 s`) | — | — | — |

### Live End-to-End Verification (Signed Core, Zero Accuracy Regression)
- **Multimodal Vision E2E (`image_url` PNGs):** `12 / 12` (**100.0%**) on both `TP=2` resident and `TP=1` offload (`bar-chart reasoning` in `0.20 s`).
- **Tool Calling & Multi-Turn Parity (`14` cases):** `14 / 14` (**100.0%**, `10/10` tools + `4/4` multi-turn) on both `TP=2` and `TP=1`.
- **Long-Context Needle Recall (`8K / 24K / 48K`):** `24 / 24` (**100.0%**)
- **Long-Context `64K / 96K` + Code Trace + K2 + Ultra Math:** `40 / 40` (**100.0%**)
- **Niche Precision (`36` tasks):** `36 / 36` (**100.0%**)
- **Paired 100-Task `SWE-bench_Verified` (65-turn agentic harness):** `51 / 100` (`0` broken JSON payloads across `4,301` tool calls)
- **Hard Reasoning (`15` math + `15` algo):** `28 / 30` (**93.3%**)
- **Live Top-5 Token Agreement vs Native MXFP4 TP=4 (`146` probes):** **`97.3%`** (vs `92.5%` on 2.25 bpw TP=2)

---

## How This Model & Runtime Were Built

### 1. Quantization & Full-Rank QAD-v5 Pipeline
Built on top of [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (MIT) and Brandon M. Music's **TrellisMX** procedural NPK format:
- **Hybrid 4-Rate TrellisMX Alphabet (`2.350 bpw` raw / `2.389 bpw` lossless inline CSF):** Exact Multiple-Choice Knapsack (MCKP) allocation across all `40 × 384 = 15,360` routed experts (`k2 = 9,328`, `p25 = 3,012`, `k3 = 2,170` using `E2M1` with pregain `1.40`, plus `k4 = 850` using higher-precision `E4M3`), quantized via H128 + Viterbi/LDLQ (`alpha_max=0.75, denom=256, percdamp=0.30`) with zero expert pruning.
- **Zero-VRAM-Overhead `[1, 32]` MXFP8 Dense Carriers:** Upgrades trainable attention (`wq_b, wkv, wo_a, wo_b`) and `shared_experts` from `[32, 32]` to `[1, 32]` per-row UE8M0 blocks (`32×` finer scale granularity; `0 B` extra resident VRAM).
- **Full-Rank MXFP8-STE + 5-Scale QAD-v5 (`100.66M` tokens):** Direct full-rank Straight-Through Estimation over `~7.0B` non-routed parameters plus all 5 coupled Hadamard-boundary scales under a two-wave curriculum (`50.33M` Wave 1 + `50.33M` Wave 2) using exact `(K+1)`-bucket tail-exact sparse KL distillation, while preserving full Vision encoder & aligner weights, DSpark MTP, and DSA components. All 3 MTP draft layers stay in native MXFP4 + lossless CSF, the draft LM head uses an NVFP4 copy (target keeps full BF16 + FP32 logits), and the Markov head runs in FP8 with TP=2 vocabulary-parallel sampling.

### 2. SM120 P8 Roofline, Decode Micro-Fusions, PDL & Tiered Offload Stack
- **TrellisMX P8 Roofline (`flashinfer#222` & `#228`):** Bit-exact `HMUL2+HFMA2+E2M1` packed decode & native `e2m1` QMMA, register-direct 1-bit CSF decode (`flashinfer#191`), `K8` H128 factoring, `K1 split_k = 10/5`, `L2::evict_first` streaming loads, `nt == 1` cold-M16 offload, and zero-copy GPU-driven tiered offload unpack kernels (`CCTL.IVALL` storm eliminated).
- **SM120 Decode Micro-Fusions & PDL:** Single-launch `ReadOnlyFnFusedM18` (`-80` launches/step) + `ClusterMhcAR` PDL wait/early-release + symmetric Post-Attn/Post-MoE mHC stream overlap, single-launch `FusedRouterTopK` with `LDG.E.NA` weight prefetch, `P8CoupledTopKSum` & KV-cache PDL chaining, `dma_sm_copy` (`13.7×` local D2D), and deferred CR MLP1 scheduling.
- **Cold Wave (`wave_cap=64`) Double-Buffered Offload & Flat VRAM Packing:** Eliminates cold-wave stalls on single-GPU prefill (`7,238 → 10,754 tok/s`, **`+48.6%`**), GPU-side abort-safety, and export-time flat memory pool strip-packing + cuBLAS workspace trimming (`+190K` KV on `TP=2`, 100% compatible with unmodified `flare:release`).

---

## Credits & Attribution

See [CREDITS.md](CREDITS.md) for full technical attribution across DeepSeek AI, NVIDIA Hyperflare, Luke Alonso, Brandon M. Music, Joshua Cartu, AzallazA, Martin Vit, and the Local Inference Lab community.
