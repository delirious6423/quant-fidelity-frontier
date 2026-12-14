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

- **`TP=3` Resident `C=32` (`gb202-tp3`, 3× 96 GB SM120 GPUs):** 100% resident in VRAM with `--max-concurrency 32`, `12,288`-token prefill chunks, vocabulary-parallel sampling, lossless SM120 kernel optimizations (`flashinfer#444, #476–#480, #381`), and zero-ABI recipe improvements — **`51.1 GiB` KV cache (`20.45M` KV tokens · `4,836` snapshots)**, **`51.4K tok/s`** `128K` server cold prefill, **`323 tok/s`** `C=1`, **`724 tok/s`** `C=4`, **`1,044 tok/s`** `C=8`, **`1,510 tok/s`** `C=16`, and **`2,094–2,166 tok/s`** `C=32` sustained decode (over `2,100 tok/s` even at `128K` context!).
- **`TP=3` Pooled Offload (`gb202-tp3-pool`, 3× 96 GB GPUs with `--pool-vram`):** Ultra-large KV capacity up to **`71.5 GiB` (`28.69M` KV tokens · `6,786` snapshots)** at `--pool-vram 60G` (`+3.69M` more KV than prior `25.0M`!), **`24.6K tok/s`** `128K` prefill, **`314.7 tok/s`** `C=1`, and **`1,257–1,290 tok/s`** `C=16`!
- **`TP=2` Tiered Offload (`gb202-tp2-pool`, 2× 96 GB SM120 GPUs — MAJOR FIX FOR 128–192 GiB RAM WORKSTATIONS via [`hyperflare-recipes#385`](https://github.com/local-inference-lab/hyperflare-recipes/pull/385)):**
  - Exclusive 2-level `DEV_TO_HOST` swap + disjoint varrate RAM placement **eliminates MoE NVMe thrashing completely (`0.000 GiB` MoE NVMe reads)** on **128 GiB (`--pool-ram 60G`)** and **192 GiB (`--pool-ram 120G`)** RAM hosts!
  - Fixed offload VRAM slashed by **`-4.14 GiB/GPU`** (`16.86 → 12.72 GiB/GPU`) — delivering **`25.3 GiB` (`15.18M` KV tokens, `+4.45M` / `+41.5%`!)** at `--pool-vram 68G`, **`13.6–13.8 GiB` (`8.13M–8.27M` KV tokens)** at `--pool-vram 74G` (`120G`/`60G` RAM), **`200–228 tok/s`** `C=1`, **`829–922 tok/s`** `C=16`, and **`18.0K–19.4K` warm `32K` / `20.0K–21.4K` `128K` prefill**!
- **`TP=1` Tiered Offload (`gb202-tp1-pool`, 1× 96 GB SM120 GPU):** Cold Wave (`wave_cap=64`) double-buffered RAM offload with learned V3 predictor and trimmed fixed VRAM (`20.49 GiB`) — **`4.9 GiB` (`5.80M` KV tokens)** at `--pool-vram 68G` (**2.0×** the prior `2.91M` KV at `68G`!), **`11.2K tok/s`** `128K` prefill, and **`150–180 tok/s`** `C=16`!

**Runtime package only:** This repository publishes the signed Flare runtime core on the [`gb202`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-3.00bpw-FLARE/tree/gb202) revision. Raw quantized checkpoints and quantization scripts are not published here. Flare is NVIDIA's native Rust inference runtime (no Python, no runtime compilation); Transformers, vLLM, SGLang, and llama.cpp cannot load this format.

### What's New in This Release (`gb202-tp1+tp2+tp3-202612140655` — Verified on Unmodified `flare:release v0.7.4`)

- **Zero-NVMe-Thrash `128–192 GiB` Host-RAM Offload Fix ([`hyperflare-recipes#385`](https://github.com/local-inference-lab/hyperflare-recipes/pull/385)):**
  - Previously, on `2× 96 GB` GPUs with `128 GiB` (`--pool-ram 60G`) or `192 GiB` (`--pool-ram 120G`) RAM, inclusive VRAM+RAM expert placement duplicated VRAM-resident experts inside the RAM pool, pushing cold experts onto NVMe (`~100+ GiB` disk reads during decode & warm prefill, collapsing warm `32K` prefill to `~8.5K tok/s`).
  - Now, **exclusive 2-level `DEV_TO_HOST` swap + disjoint varrate RAM placement** stores the ~`148 GiB` hot experts in VRAM and the remaining ~`42 GiB` disjointly in CPU RAM — fitting **100% of all `190 GiB` 3.00 bpw MoE experts across VRAM + RAM even with `--pool-ram 60G`!**
  - Verified live on `RTX PRO 6000 Blackwell` (`flare v0.7.4`):
    - **`192 GiB` RAM rig (`--pool-vram 74G --pool-ram 120G`, Disk Engram `16G`):** **`8.13M` KV (`13.6 GiB`)**, **`199.8 / 421.8 / 553.8 / 829.4 tok/s`** (`C=1/4/8/16`), **`20.0K`** `128K` cold prefill, **`18.0K`** warm `32K` prefill (`0.006 GiB` read — **0 GB MoE NVMe**), **Vision `12/12` PASS**!
    - **`128 GiB` RAM rig (`--pool-vram 74G --pool-ram 60G`, Disk Engram `16G`):** **`8.27M` KV (`13.8 GiB`)**, **`201.4 / 424.5 / 573.3 / 840.9 tok/s`** (`C=1/4/8/16`), **`19.9K`** `128K` cold prefill, **`18.4K`** warm `32K` prefill (`0.006 GiB` read — **0 GB MoE NVMe**)!
    - **`256+ GiB` RAM rig (`--pool-vram 76450M --pool-ram 195G`, RAM Engram):** **`7.15M` KV (`12.0 GiB`)**, **`227.6 / 475.7 / 622.4 / 922.1 tok/s`**, **`21.4K`** `128K` prefill, **`19.4K`** warm `32K` prefill (`0.000 GiB` read)!
- **Massive Offload Fixed-VRAM Reduction Across All `-pool` Deployments:**
  - `gb202-tp2-pool`: fixed Device VRAM drops **`16.86 → 12.72 GiB/GPU`** (`-4.14 GiB/GPU`) -> **`15.18M` KV tokens (`25.3 GiB`)** at `--pool-vram 68G` (**`+4.45M` / `+41.5%`** vs prior `10.73M`!).
  - `gb202-tp1-pool`: fixed Device VRAM `20.49 GiB` -> **`5.80M` KV tokens (`4.9 GiB`)** at `--pool-vram 68G` (**`2.0×`** prior `2.91M`!) and **`11.2K`** `128K` prefill.
  - `gb202-tp3-pool`: fixed Device VRAM `9.53 GiB/GPU` -> **`28.69M` KV tokens (`71.5 GiB`)** at `--pool-vram 60G` (**`+3.69M`** vs prior `25.00M`!).
- **Lossless SM120 Kernel & Recipe Winners Integrated:**
  - [`flashinfer#444`](https://github.com/local-inference-lab/flashinfer/pull/444) (KV read-side tail masking & bounds hardening), [`flashinfer#381`](https://github.com/local-inference-lab/flashinfer/pull/381) (Lamport epoch fix), [`flashinfer#476–#480`](https://github.com/local-inference-lab/flashinfer/pull/476) + `#364/#265/#358/#263` (SM120 dense GEMM / MLA / MoE lossless optimizations), and [`hyperflare-recipes#281/#282/#285/#366/#385`](https://github.com/local-inference-lab/hyperflare-recipes/pull/385).
  - `gb202-tp3` resident hits **`51,357 tok/s`** `128K` server prefill and **`2,094–2,104 tok/s`** (`32K`/`128K`) / **`2,127–2,166 tok/s`** (`llm_maxc`) at `C=32`!
- **2× Continuous Verification Passed on Unmodified `flare:release v0.7.4` (`0` Failures, `0` Hangs):**
  - `gb202-tp3` passed **10/10** consecutive runs across 2 full cycles (`2× estonia 30/30` 100%, `2× hotel 30/30` 100%, `2× lavd 10/10` 100%, `2× vision 12/12` 100%, `2× llm_maxc C=32`: `2,130–2,166 @ 0K / 2,106–2,127 @ 32K`) with **0 errors, 0 stalls, and 0 server log errors**.
  - All 4 unified deployments (`gb202-tp3`, `gb202-tp3-pool`, `gb202-tp2-pool` across 4 RAM/VRAM profiles, and `gb202-tp1-pool`) verified end-to-end (`'391'`, `'8'`, Vision `12/12`).
- **Official FP64 B200 KLD (`128 × 8,192`):** **`0.091991`** (`Top-1 = 91.27%`) — **-14.0% lower KLD** than `2.350 bpw` QAD-v5 (`0.106979`).
- **Paired 100-Task `SWE-bench_Verified` (Live Flare Serving, 65-turn agentic harness):** **`53/100` (`53.0%`)** vs **`57/100` (`57.0%`)** for native MXFP4 (`TP=4`) (`p = 0.344`, **`0` broken JSON payloads** across `4,184` tool calls).

---

## Quick Start (`gb202`, Unmodified `ghcr.io/local-inference-lab/flare:release`)

Flare automatically selects the matching deployment (`gb202-tp3`, `gb202-tp3-pool`, `gb202-tp2-pool`, or `gb202-tp1-pool`) from `--gpus` and `--pool-vram`, downloading only the shared canonical weights and the selected deployment's executables.

> **Required Environment Variable for Multi-GPU on `flare <= v0.7.4`:** Always pass **`-e CUDA_DEVICE_MAX_CONNECTIONS=32`** on `TP=2` and `TP=3` to prevent SM120 Copy-Engine queue aliasing under default CUDA hardware connection limits (`8`).
>
> **Docker `io_uring` & Linux 6.8 Note:** Whenever using **`--pool-vram` (offload / `-pool` deployments)** or **`--embedding-table-storage disk`**, always include **`--security-opt seccomp=unconfined`** so Flare's `io_uring` async transfer backend is permitted inside Docker. On **Linux 6.8 kernels** running `flare v0.7.4`, multi-100 GiB `io_uring` fixed-buffer registration can trigger a kernel memory-pinning stall; this is fixed upstream in [`hyperflare-inference#1026`](https://github.com/NVIDIA/hyperflare-inference/pull/1026) (`Ready To Merge`, caps fixed buffers at 1 GiB) — until `v0.7.5`, upgrade to Linux 6.12+ or use `--embedding-table-storage ram` on `TP=3` resident.

### 1. `TP=3` Resident `C=32` (3× 96 GB SM120 GPUs — Fastest, `51.1 GiB` / `20.45M` KV, `51.4K` Prefill, `2,104–2,166 tok/s` `C=32`)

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

### 2. `TP=3` Pooled Offload (3× 96 GB SM120 GPUs — Ultra-Large KV **`28.69M` Tokens**!)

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
  --gpus 0,1,2 --deployment gb202-tp3-pool --pool-vram 60G --pool-ram 195G \
  --max-concurrency 16 --mtp-draft-tokens 7 \
  --mtp-adaptive-verification --mtp-max-verification-token-budget 64 \
  --mtp-adaptive-verification-alpha 1.0 --scheduler-policy balanced \
  --embedding-table-storage ram --prefix-cache-memory 32G \
  --kv-cache-limit memory --host 0.0.0.0 --port 8000
```

### 3. `TP=2` Tiered Offload — `128 GiB` or `192 GiB` Host RAM (`2× 96 GB` GPUs, **0 GB MoE NVMe**, `8.1M–8.3M` KV, `200 tok/s` `C=1`, `830–841 tok/s` `C=16`!)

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
  --gpus 0,1 --pool-vram 74G --pool-ram 60G \
  --max-concurrency 16 --mtp-draft-tokens 7 \
  --mtp-adaptive-verification --mtp-max-verification-token-budget 64 \
  --mtp-adaptive-verification-alpha 1.0 --scheduler-policy balanced \
  --embedding-table-storage disk --embedding-table-cache-size 16G \
  --prefix-cache-memory 4G --kv-cache-limit memory \
  --host 0.0.0.0 --port 8000
```

- **128 GiB RAM workstation:** Use **`--pool-vram 74G --pool-ram 60G`** (shown above) — `148 GiB VRAM + 60 GiB RAM = 208 GiB > 190 GiB` total MoE weights, so **100% of MoE experts stay in VRAM+RAM with `0 GB` MoE NVMe reads**, `8.27M` KV tokens (`13.8 GiB`), `201 tok/s` `C=1`, `841 tok/s` `C=16`, and `18.4K` warm `32K` prefill!
- **192 GiB RAM workstation:** Raise to **`--pool-ram 120G`** (and optionally `--embedding-table-cache-size 32G`) for `8.13M` KV tokens (`13.6 GiB`) or lower `--pool-vram 68G` for **`15.18M` KV tokens (`25.3 GiB`)**!

### 4. `TP=2` Tiered Offload — `>= 384 GiB` Host RAM (RAM Engram, Peak `228 tok/s` `C=1` / `922 tok/s` `C=16`)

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
  --gpus 0,1 --pool-vram 76450M --pool-ram 195G \
  --max-concurrency 16 --mtp-draft-tokens 7 \
  --mtp-adaptive-verification --mtp-max-verification-token-budget 64 \
  --mtp-adaptive-verification-alpha 1.0 --scheduler-policy balanced \
  --embedding-table-storage ram --prefix-cache-memory 12G \
  --kv-cache-limit memory --host 0.0.0.0 --port 8000
```

*(Use `--pool-vram 76450M` for peak **`227.6 tok/s`** `C=1` / **`922.1 tok/s`** `C=16` / `21.4K` `128K` prefill with `7.15M` KV, or `--pool-vram 68G` for **`15.18M` KV tokens (`25.3 GiB`)** and `211.3 tok/s` `C=1` / `783.9 tok/s` `C=16`.)*

### 5. `TP=1` Tiered Offload (1× 96 GB SM120 GPU + `>= 256 GiB` Host RAM — Now **`5.80M` KV** at `68G`!)

```sh
docker run --pull=always --rm -it \
  --gpus '"device=0"' --ulimit memlock=-1:-1 \
  --security-opt seccomp=unconfined \
  -p 127.0.0.1:8000:8000 \
  -v flare-home:/home/flare \
  ghcr.io/local-inference-lab/flare:release \
  run local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-3.00bpw-FLARE \
  --revision gb202 --filename model.safetensors \
  --gpus 0 --pool-vram 68G --pool-ram 195G \
  --max-concurrency 16 --mtp-draft-tokens 7 \
  --mtp-adaptive-verification --mtp-max-verification-token-budget 64 \
  --mtp-adaptive-verification-alpha 1.0 --scheduler-policy balanced \
  --embedding-table-storage disk --embedding-table-cache-size 8G \
  --prefix-cache-memory 4G --kv-cache-limit memory \
  --host 0.0.0.0 --port 8000
```

*(Delivers **`4.9 GiB` / `5.80M` KV tokens** — 2.0× the prior `2.91M` at `--pool-vram 68G` — `11.2K` `128K` cold prefill, and `150–180 tok/s` at `C=16`.)*

---

## Verified Serving Benchmarks (`RTX PRO 6000 Blackwell 96 GB`, Unmodified `flare:release v0.7.4`)

### 1. All 4 Unified Deployments Verified Matrix (`gb202-tp1+tp2+tp3-202612140655`, `MTP-7`)

| Deployment / Profile | GPUs | On-GPU KV Cache | `32K` `C=1` | `32K` `C=4` | `32K` `C=8` | `32K` `C=16` | `32K` `C=32` | Cold Prefill (`8K / 32K / 128K` Server) | Warm `32K` Prefill / MoE NVMe | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|---|:-:|
| **`gb202-tp3`** (Resident `C=32`, RAM Engram) | `3× 96 GB` | **`51.1 GiB` (`20.45M` tok)** | **`322.0`** *(128K: `322.9`)* | **`724.1`** | **`1,040.0`** | **`1,509.8`** | **`2,094.0`** *(128K: **`2,103.6`**, soak **`2,166`**)* | **`40.6K / 49.8K / 51.4K`** | `0.000 GiB` | 2× Soak PASS ✅ |
| **`gb202-tp3-pool`** (`60G` VRAM, `195G` RAM, RAM Engram) | `3× 96 GB` | **`71.5 GiB` (`28.69M` tok)** | **`293.1`** *(128K: `314.7`)* | **`669.5`** | **`984.9`** | **`1,289.5`** | — | **`20.2K / 23.9K / 24.6K`** | `0.000 GiB` | PASS ✅ |
| **`gb202-tp2-pool`** (`76450M` VRAM, `195G` RAM, RAM Engram) | `2× 96 GB` | **`12.0 GiB` (`7.15M` tok)** | **`227.6`** | **`475.7`** | **`622.4`** | **`922.1`** | — | **`12.5K / 18.5K / 21.4K`** | **`19.4K`** / **`0.000 GiB`** | PASS ✅ |
| **`gb202-tp2-pool`** (`68G` VRAM, `195G` RAM, RAM Engram) | `2× 96 GB` | **`25.3 GiB` (`15.18M` tok)** | **`211.3`** | **`407.5`** | **`545.0`** | **`783.9`** | — | **`10.3K / 16.3K / 19.0K`** | **`17.2K`** / **`0.000 GiB`** | PASS ✅ |
| **`gb202-tp2-pool`** (`74G` VRAM, **`120G` RAM**, Disk Engram `16G`) | `2× 96 GB` | **`13.6 GiB` (`8.13M` tok)** | **`199.8`** | **`421.8`** | **`553.8`** | **`829.4`** | — | **`11.2K / 17.2K / 20.0K`** | **`18.0K`** / **`0.006 GiB`** *(Engram only)* | PASS + Vision `12/12` ✅ |
| **`gb202-tp2-pool`** (`74G` VRAM, **`60G` RAM**, Disk Engram `16G`) | `2× 96 GB` | **`13.8 GiB` (`8.27M` tok)** | **`201.4`** | **`424.5`** | **`573.3`** | **`840.9`** | — | **`11.1K / 17.1K / 19.9K`** | **`18.4K`** / **`0.006 GiB`** *(Engram only)* | PASS ✅ |
| **`gb202-tp1-pool`** (`68G` VRAM, `195G` RAM, Disk Engram `8G`) | `1× 96 GB` | **`4.9 GiB` (`5.80M` tok)** | **`68.7`** *(128K: `72.1`)* | **`119.5`** *(128K: `147.2`)* | **`125.0`** *(128K: `140.2`)* | **`150.0`** *(128K: **`180.0`**)* | — | **`5.0K / 9.0K / 11.2K`** | — | PASS ✅ |

### 2. 2-Cycle Continuous Verification (`gb202-tp3`, `flare:release v0.7.4`)

- **`gb202-tp3` (`10/10 PASS`):** **`0` failures, `0` hangs, `0` stalls, `0` server log errors** — `estonia` **`100.0%` (`60/60`)**, `hotel` **`100.0%` (`60/60`)**, `lavd` **`100.0%` (`20/20`)**, multimodal `vision` **`100.0%` (`24/24`)**, `C=32` burst **`2,130 / 2,166 tok/s`** @ `0K` and **`2,106 / 2,127 tok/s`** @ `32K`.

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
