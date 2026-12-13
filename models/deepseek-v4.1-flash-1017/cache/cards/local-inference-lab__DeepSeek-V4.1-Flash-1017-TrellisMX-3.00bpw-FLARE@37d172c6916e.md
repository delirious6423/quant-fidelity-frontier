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
- tp3
- unified-core
- tiered-offload
- tensor-parallel
---

# DeepSeek-V4.1-Flash-1017 Hybrid TrellisMX 3.00 bpw (Unified `TP=1 / TP=2 / TP=3 C=32` Multimodal FLARE Core)

This repository publishes a production-signed, **unified multi-TP Hyperflare (Flare)** multimodal runtime package for **DeepSeek-V4.1-Flash-1017**, compressed to **3.000 bpw Hybrid TrellisMX** (`3.039 bpw` with lossless inline CSF scales) with full-rank Quantization-Aware Distillation (QAD-v5), preserving **all 384 routed experts/layer** (zero pruning) and **full multimodal Vision** in **one single `gb202` core** (`434.17 GiB`, canonical `LCM=6` shared weights — zero weight duplication across `TP=1`, `TP=2`, and `TP=3`, **100% compatible with unmodified `ghcr.io/local-inference-lab/flare:release` `v0.7.4`**):

- **`TP=3` Resident `C=32` (`gb202-tp3`, 3× 96 GB SM120 GPUs):** 100% resident in VRAM with `--max-concurrency 32`, `--row-shard-prefill --row-shard-attention`, vocabulary-parallel sampling, single-launch `H24` MLA decode, SM120 micro-fusions/PDL, and the [`flashinfer#381`](https://github.com/local-inference-lab/flashinfer/pull/381) Lamport epoch fix — **`51.2 GiB` KV cache (`20.46M` KV tokens)**, **`49.4K–50.6K tok/s`** cold prefill, **`328–340 tok/s`** `C=1`, **`737 tok/s`** `C=4`, **`1,040 tok/s`** `C=8`, **`1,533 tok/s`** `C=16`, and **`2,029–2,097 tok/s`** `C=32` sustained decode.
- **`TP=3` Pooled Offload (`gb202-tp3-pool`, 3× GPUs with `--pool-vram`):** Optional pooled offload deployment with **`50.1 GiB` (`20.10M` KV tokens)** at `--pool-vram 68G` (VRAM-pool resident, **`328.8 tok/s`** `C=1`, **`729.9 tok/s`** `C=4`, up to **`62.3 GiB` / `25.00M` KV tokens** at `--pool-vram 60G`).
- **`TP=2` Tiered Offload (`gb202-tp2-pool`, 2× 96 GB SM120 GPUs — MAJOR SPEED + VRAM UPGRADE via [`hyperflare-recipes#366`](https://github.com/local-inference-lab/hyperflare-recipes/pull/366)):** Zero-copy GPU-driven 3-tier MoE offload (`0.000 MB` D2D) with demand-only knapsack placement and capped 16-slot parallel TrellisMX unpack — **`-1.17 GiB/GPU` lower model VRAM (`16.86 GiB/GPU`)**, **`17.9 GiB` (`10.73M` KV tokens)** at `--pool-vram 68G` (**`+1.41M` / `+15.2%`**), **`207.0–225.1 tok/s`** `C=1` (**`+34%–43%`** vs prior `151–161`!), **`422–442 tok/s`** `C=4` (**`+22%–24%`**), **`572–605 tok/s`** `C=8`, **`845.8 tok/s`** `C=16` (`32K`), and up to **`19,190 tok/s`** cold prefill!
- **`TP=1` Tiered Offload (`gb202-tp1-pool`, 1× 96 GB SM120 GPU):** Cold Wave (`wave_cap=64`) double-buffered RAM offload with learned predictor and capped 16-slot TrellisMX unpack — **`2.5 GiB` (`2.91M` KV tokens)** at `--pool-vram 68G` (nearly **3×** the prior `0.98M` KV at `68G`, or **`5.80M` KV tokens** at `--pool-vram 64G`), **`79.6 tok/s`** `32K C=1` decode, saturating PCIe 5.0 ×16.

**Runtime package only:** This repository publishes the signed Flare runtime core on the [`gb202`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-3.00bpw-FLARE/tree/gb202) revision. Raw quantized checkpoints and quantization scripts are not published here. Flare is NVIDIA's native Rust inference runtime (no Python, no runtime compilation); Transformers, vLLM, SGLang, and llama.cpp cannot load this format.

### What's New in This Rebuild (`gb202-tp1+tp2+tp3-202612130105` — Verified on Unmodified `flare:release v0.7.4`)

- **Massive `TP=2` Offload Speedup (`+34%` to `+43%` `C=1`, `+22%–24%` `C=4`, `+12%` `C=16`) & `-1.17 GiB/GPU` VRAM Reduction ([`hyperflare-recipes#366`](https://github.com/local-inference-lab/hyperflare-recipes/pull/366)):**
  - Removes the ShadowRecur predictor overhead (~800 small-grid kernels/step, ~4.6 ms/step) on high-residency multi-GPU TrellisMX offload (`TP=2` / `TP=3`) while preserving pinned knapsack hot-expert placement (`TP=1` retains the learned predictor).
  - Caps persistent `trellis_unpack_scratch` from 128 to 16 slabs (`-991 MiB/GPU`), adds parallel `__syncthreads_or` `K==0` early-exit and race-free 1024-thread multi-CTA unpack, and unlocks demand-only TrellisMX P8 decode width up to 21 tokens.
  - On `gb202-tp2-pool` (`--pool-vram 68G`): **`154.2 → 207.0 tok/s`** (`32K C=1`, `+34.2%`), **`151.0 → 215.8 tok/s`** (`128K C=1`, `+42.9%`), **`357.5 → 441.7 tok/s`** (`32K C=4`, `+23.6%`), **`754.2 → 845.8 tok/s`** (`32K C=16`, `+12.1%`), and **`9.32M → 10.73M` KV tokens** (`+1.41M`). On default auto-pool: **`161.0 → 225.1 tok/s`** (`32K C=1`, **`+39.8%`**, `+48.4%` raw step rate) with `+2.34 GiB` larger hot-expert VRAM pool (`151.24 → 153.58 GiB`).
- **Critical Multi-GPU Deadlock Fix ([`flashinfer#381`](https://github.com/local-inference-lab/flashinfer/pull/381)):** Fixes the Lamport epoch offset collision (`0x90c` vs `0x914`) between `OneshotLaunch` and `ClusterMhcAllReducePostYNorm`.
- **All 4 Unified Deployments Gate-A Verified on Unmodified `flare:release v0.7.4`:** `gb202-tp3`, `gb202-tp3-pool`, `gb202-tp2-pool`, and `gb202-tp1-pool` all verified end-to-end (`Sanity '391'`, bit-identical `top0`, Vision **`6/6` PASS** across `64x64..512x512`).
- **Official FP64 B200 KLD (`128 × 8,192`):** **`0.091991`** (`Top-1 = 91.27%`) — **-14.0% lower KLD** than `2.350 bpw` QAD-v5 (`0.106979`).
- **Paired 100-Task `SWE-bench_Verified` (Live Flare Serving, 65-turn agentic harness):** **`53/100` (`53.0%`)** vs **`57/100` (`57.0%`)** for native MXFP4 (`TP=4`) (`p = 0.344`, **`0` broken JSON payloads** across `4,184` tool calls).

---

## Quick Start (`gb202`, Unmodified `ghcr.io/local-inference-lab/flare:release`)

Flare automatically selects the matching deployment (`gb202-tp3`, `gb202-tp3-pool`, `gb202-tp2-pool`, or `gb202-tp1-pool`) from `--gpus` and `--pool-vram`, downloading only the shared canonical weights and the selected deployment's executables.

> **Required Environment Variable for Multi-GPU on `flare <= v0.7.4`:** Always pass **`-e CUDA_DEVICE_MAX_CONNECTIONS=32`** on `TP=2` and `TP=3` to prevent SM120 Copy-Engine queue aliasing under default CUDA hardware connection limits (`8`).
>
> **Docker `io_uring` & Linux 6.8 Note:** Whenever using **`--pool-vram` (offload / `-pool` deployments)** or **`--embedding-table-storage disk`**, always include **`--security-opt seccomp=unconfined`** so Flare's `io_uring` async transfer backend is permitted inside Docker. On **Linux 6.8 kernels** running `flare v0.7.4`, multi-100 GiB `io_uring` fixed-buffer registration can trigger a kernel memory-pinning stall; this is fixed upstream in [`hyperflare-inference#1026`](https://github.com/NVIDIA/hyperflare-inference/pull/1026) (`Ready To Merge`, caps fixed buffers at 1 GiB) — until `v0.7.5`, upgrade to Linux 6.12+ or use `--embedding-table-storage ram` on `TP=3` resident.

### 1. `TP=3` Resident `C=32` (3× 96 GB SM120 GPUs — Fastest, `51.2 GiB` / `20.46M` KV, `50K` Prefill, `>2,000 tok/s` at `C=32`)

```sh
docker run --pull=always --rm -it \
  --gpus '"device=0,1,2"' --ulimit memlock=-1:-1 \
  -e CUDA_DEVICE_MAX_CONNECTIONS=32 \
  -p 127.0.0.1:8000:8000 \
  -v flare-home:/home/flare \
  ghcr.io/local-inference-lab/flare:release \
  run local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-3.00bpw-FLARE \
  --revision gb202 --filename model.safetensors \
  --gpus 0,1,2 --max-concurrency 32 --mtp-draft-tokens 7 \
  --mtp-adaptive-verification --mtp-max-verification-token-budget 64 \
  --mtp-adaptive-verification-alpha 1.0 --scheduler-policy balanced \
  --embedding-table-storage ram --prefix-cache-memory 32G \
  --kv-cache-limit memory --host 0.0.0.0 --port 8000
```

*(For hosts with `< 320 GiB` RAM, replace `--embedding-table-storage ram` with `--embedding-table-storage disk --embedding-table-cache-size 112G` and add `--security-opt seccomp=unconfined`.)*

### 2. `TP=3` Pooled Offload (3× 96 GB SM120 GPUs — Ultra-Large KV up to `25M` Tokens)

```sh
docker run --pull=always --rm -it \
  --gpus '"device=0,1,2"' --ulimit memlock=-1:-1 \
  --security-opt seccomp=unconfined \
  -e CUDA_DEVICE_MAX_CONNECTIONS=32 \
  -p 127.0.0.1:8000:8000 \
  -v flare-home:/home/flare \
  ghcr.io/local-inference-lab/flare:release \
  run local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-3.00bpw-FLARE \
  --revision gb202 --filename model.safetensors \
  --gpus 0,1,2 --deployment gb202-tp3-pool --pool-vram 68G --pool-ram 205G \
  --max-concurrency 32 --mtp-draft-tokens 7 \
  --mtp-adaptive-verification --mtp-max-verification-token-budget 64 \
  --mtp-adaptive-verification-alpha 1.0 --scheduler-policy balanced \
  --embedding-table-storage ram --prefix-cache-memory 32G \
  --kv-cache-limit memory --host 0.0.0.0 --port 8000
```

*(At `--pool-vram 68G`, all `189.84 GiB` of experts fit resident in the VRAM pool with `50.1 GiB / 20.10M` KV tokens and `328.8 tok/s` `C=1`; use `--pool-vram 60G` for up to `62.3 GiB / 25.00M` KV tokens.)*

### 3. `TP=2` Tiered Offload (2× 96 GB SM120 GPUs + `>= 256–512 GiB` Host RAM — Now `207–225 tok/s` `C=1`, `846 tok/s` `C=16`!)

```sh
docker run --pull=always --rm -it \
  --gpus '"device=0,1"' --ulimit memlock=-1:-1 \
  --security-opt seccomp=unconfined \
  -e CUDA_DEVICE_MAX_CONNECTIONS=32 \
  -p 127.0.0.1:8000:8000 \
  -v flare-home:/home/flare \
  ghcr.io/local-inference-lab/flare:release \
  run local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-3.00bpw-FLARE \
  --revision gb202 --filename model.safetensors \
  --gpus 0,1 --pool-vram 68G --pool-ram 205G \
  --max-concurrency 16 --mtp-draft-tokens 7 \
  --mtp-adaptive-verification --mtp-max-verification-token-budget 64 \
  --mtp-adaptive-verification-alpha 1.0 --scheduler-policy balanced \
  --embedding-table-storage ram --prefix-cache-memory 32G \
  --kv-cache-limit memory --host 0.0.0.0 --port 8000
```

*(Note: `--pool-vram` is **per GPU**. `--pool-vram 68G` gives **`17.9 GiB` / `10.73M` KV tokens** and `207–216 tok/s` `C=1` / `846 tok/s` `C=16` at `32K`. Omit `--pool-vram` or raise to `74G–76G` for peak `C=1` **`225.1 tok/s`** and `19.2K` cold prefill. For hosts with ~320 GiB RAM, switch Engram to `--embedding-table-storage disk --embedding-table-cache-size 112G`.)*

### 4. `TP=1` Tiered Offload (1× 96 GB SM120 GPU + `>= 256–512 GiB` Host RAM)

```sh
docker run --pull=always --rm -it \
  --gpus '"device=0"' --ulimit memlock=-1:-1 \
  --security-opt seccomp=unconfined \
  -p 127.0.0.1:8000:8000 \
  -v flare-home:/home/flare \
  ghcr.io/local-inference-lab/flare:release \
  run local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-3.00bpw-FLARE \
  --revision gb202 --filename model.safetensors \
  --gpus 0 --pool-vram 68G --pool-ram 205G \
  --max-concurrency 16 --mtp-draft-tokens 7 \
  --mtp-adaptive-verification --mtp-max-verification-token-budget 64 \
  --mtp-adaptive-verification-alpha 1.0 --scheduler-policy balanced \
  --embedding-table-storage ram --prefix-cache-memory 32G \
  --kv-cache-limit memory --host 0.0.0.0 --port 8000
```

*(With `HR #366`'s `-991 MiB` TrellisMX unpack scratch savings, `--pool-vram 68G` now gives **`2.5 GiB` / `2.91M` KV tokens** — nearly 3× prior `0.98M` — and **`79.6 tok/s`** at `32K C=1`; use `--pool-vram 64G` for `~5.8M+` KV tokens.)*

---

## Verified Serving Benchmarks (`RTX PRO 6000 Blackwell 96 GB`, Unmodified `flare:release v0.7.4`)

### 1. `gb202-tp2-pool` Matched Live A/B (`HR #366` vs Prior Release, RAM Engram, `MTP-7`)

| Config / Context | `C=1` Agg (`step/s`) | `C=4` Agg (`step/s`) | `C=8` Agg (`step/s`) | `C=16` Agg (`step/s`) | Cold Prefill (`8K / 32K / 128K` client) | Live KV Cache |
|---|---:|---:|---:|---:|---|---:|
| **`TP=2` Auto-Pool (New)** | **`225.1`** (`104.9`) **+39.8%** | — | — | — | **`13.2K / 19.1K`** / — | `0.3 GiB` (`131K` tok) · `153.6 GiB` pool |
| *`TP=2` Auto-Pool (Prior)* | *`161.0`* *(`70.7`)* | — | — | — | *`12.7K / 18.5K` / —* | *`0.3 GiB` · `151.2 GiB` pool* |
| **`TP=2` `--pool-vram 68G` `32K` (New)** | **`207.0`** (`95.2`) **+34.2%** | **`441.7`** (`243.1`) **+23.6%** | **`604.9`** (`323.2`) **+7.4%** | **`845.8`** (`432.1`) **+12.1%** | **`10.5K / 16.2K / 18.7K`** | **`17.9 GiB` (`10.73M` tok)** **+15.2%** |
| *`TP=2` `--pool-vram 68G` `32K` (Prior)* | *`154.2`* *(`68.8`)* | *`357.5`* *(`187.5`)* | *`563.1`* *(`297.9`)* | *`754.2`* *(`410.3`)* | *`10.1K / 15.8K / 18.3K`* | *`15.6 GiB` (`9.32M` tok)* |
| **`TP=2` `--pool-vram 68G` `128K` (New)** | **`215.8`** (`97.2`) **+42.9%** | **`422.3`** (`229.0`) **+22.1%** | **`571.7`** (`396.5`) **+10.7%** | **`740.9`** (`347.8`) `-0.4%` | *(see above)* | **`17.9 GiB` (`10.73M` tok)** |
| *`TP=2` `--pool-vram 68G` `128K` (Prior)* | *`151.0`* *(`73.4`)* | *`345.9`* *(`200.8`)* | *`516.3`* *(`241.8`)* | *`744.2`* *(`485.2`)* | *(see above)* | *`15.6 GiB` (`9.32M` tok)* |

### 2. All 4 Unified Deployments Gate-A Matrix (`gb202-tp1+tp2+tp3-202612130105`, RAM Engram)

| Deployment / Config | GPUs | On-GPU KV Cache | `32K C=1` | `32K C=4` | `32K C=8` | `32K C=16` | `32K C=32` | Cold Prefill (Server) | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|:-:|
| **`gb202-tp3`** (Resident `C=32`) | `3× 96 GB` | **`51.2 GiB` (`20.46M` tok)** | **`327.9`** | **`737.0`** | **`1,039.9`** | **`1,532.5`** | **`2,029–2,097`** | **`40.3K / 49.4K / 50.6K`** | Gate A PASS ✅ |
| **`gb202-tp3-pool`** (`--pool-vram 68G`) | `3× 96 GB` | **`50.1 GiB` (`20.10M` tok)** *(up to `25M` @ `60G`)* | **`328.8`** | **`729.9`** | — | — | — | — | Gate A PASS ✅ |
| **`gb202-tp2-pool`** (`--pool-vram 68G`) | `2× 96 GB` | **`17.9 GiB` (`10.73M` tok)** | **`207.0`** | **`441.7`** | **`604.9`** | **`845.8`** | — | **`10.6K / 16.3K / 18.8K`** | Gate A PASS ✅ |
| **`gb202-tp2-pool`** (Auto-Pool) | `2× 96 GB` | `0.3 GiB` (`131K` tok) · `153.6 GiB` pool | **`225.1`** | — | — | — | — | **`13.3K / 19.2K`** | Gate A PASS ✅ |
| **`gb202-tp1-pool`** (`--pool-vram 68G`) | `1× 96 GB` | **`2.5 GiB` (`2.91M` tok)** *(up to `~5.8M+` @ `64G`)* | **`79.6`** | — | — | — | — | **`8.2K`** | Gate A PASS ✅ |

---

## Official FP64 B200 KLD Evaluation

Evaluated directly from the merged on-disk checkpoint and lossless-CSF sidecars in exact **FP64 full-vocabulary arithmetic** (`129,280` vocab) against the sealed B200 teacher logits published by Brandon M. Music (`brandonmusic/DeepSeek-V4.1-Flash-1017-Teacher-Logits`, rev `68379d81e1d7c4fd7569b8499adc3ff7c7179362`):

| Model / Configuration | `windows-8192` KLD (`128×8K`) | `windows-8192` Top-1 | `windows-8192` `p99 / p99.9` | `cuts-2048` KLD (`512×2K`) | `cuts-2048` Top-1 | `cuts-2048` `p99 / p99.9` |
|---|---:|---:|---:|---:|---:|---:|
| **3.000 bpw Hybrid TrellisMX + QAD-v5 (This Release)** | **`0.091991`** | **`91.27%`** | **`1.69 / 4.33`** | **`0.052844`** | **`92.11%`** | **`0.88 / 2.75`** |
| 2.350 bpw Hybrid TrellisMX + QAD-v5 | `0.106979` | `90.34%` | `2.05 / 5.01` | `0.067734` | `91.10%` | `1.19 / 3.49` |
| Pre-QAD 4-card K4 Baseline | `0.1097` | — | — | — | — | — |
| 2.25 bpw Uniform E2M1 + QEC | `0.1264` | — | — | `0.0790` | — | — |

### Per-Domain FP64 KLD (`3.000 bpw` QAD-v5)

| Domain | `windows-8192` (`128×8K`) | `cuts-2048` (`512×2K`) |
|---|---:|---:|
| `longctx` | `0.004439` | `0.011593` |
| `chat_if` | `0.015227` | `0.028345` |
| `multilingual` | `0.018934` | `0.029353` |
| `code` | `0.020676` | `0.028829` |
| `math` | `0.023701` | `0.024426` |
| `science` | `0.026650` | `0.032311` |
| `safety` | `0.033507` | `0.040727` |
| `legal` | `0.036979` | `0.044780` |
| `pretrain` | `0.053467` | `0.056904` |
| `swe` | `0.182705` | `0.067926` |
| `agentic` | `0.383820` | `0.156035` |

---

## Paired 100-Task `SWE-bench_Verified` Evaluation

Evaluated end-to-end on the exact same stratified 100-task `SWE-bench_Verified` subset using identical Docker sandboxes, 65-turn agentic tool loop, and live native Flare serving:

| Model | Resolved (`n=100`) | Wilson 95% CI | `<15m` (`n=39`) | `15m–1h` (`n=52`) | `1–4h` (`n=8`) | Broken JSONs | Valid Tool Calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native MXFP4 (`TP=4`, Reference) | `57/100` (`57.0%`) | `[47.2%, 66.3%]` | `30/39` | `26/52` | `1/8` | `0` | `4,159 / 4,159` (`100.0%`) |
| **3.000 bpw TrellisMX QAD-v5 (This Release)** | **`53/100` (`53.0%`)** | `[43.3%, 62.5%]` | `28/39` | **`25/52`** | `0/8` | **`0`** | `4,172 / 4,184` (`99.71%`) |
| 2.350 bpw TrellisMX QAD-v5 | `51/100` (`51.0%`) | `[41.4%, 60.6%]` | `31/39` | `19/52` | `1/8` | `0` | `4,277 / 4,301` (`99.44%`) |

*Paired McNemar vs native MXFP4: `50` both pass, `7` MXFP4-only, `3` 3.00-bpw-only (`delta = -4.0 pp`, `95% CI [-10.15, +2.15]`, `p = 0.344`).*

---

## Credits & Attribution

See [CREDITS.md](CREDITS.md) for full technical attribution across DeepSeek AI, NVIDIA Hyperflare, Luke Alonso, Brandon M. Music, Joshua Cartu, AzallazA, Martin Vit, and the Local Inference Lab community.
