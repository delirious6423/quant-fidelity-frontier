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

This repository publishes a production-signed, **unified multi-TP Hyperflare (Flare)** multimodal runtime package for **DeepSeek-V4.1-Flash-1017**, compressed to **3.000 bpw Hybrid TrellisMX** (`3.039 bpw` with lossless inline CSF scales) with full-rank Quantization-Aware Distillation (QAD-v5), preserving **all 384 routed experts/layer** (zero pruning) and **full multimodal Vision** in **one single `gb202` core** (`435.21 GiB`, canonical `LCM=6` shared weights — zero weight duplication across `TP=1`, `TP=2`, and `TP=3`, **100% compatible with unmodified `ghcr.io/local-inference-lab/flare:release` `v0.7.4`**):

- **`TP=3` Resident `C=32` (`gb202-tp3`, 3× 96 GB SM120 GPUs):** 100% resident in VRAM with `--max-concurrency 32`, `--row-shard-prefill --row-shard-attention`, vocabulary-parallel sampling, single-launch `H24` MLA decode, SM120 micro-fusions/PDL, and the [`flashinfer#381`](https://github.com/local-inference-lab/flashinfer/pull/381) Lamport epoch fix — **`51.2 GiB` KV cache (`20.46M` KV tokens)**, **`50,605 tok/s`** 128K cold prefill (**`+17.1%`** over prior `43.2K`!), **`340 tok/s`** `C=1`, **`717 tok/s`** `C=4`, **`1,015 tok/s`** `C=8`, **`1,453 tok/s`** `C=16`, and **`2,029–2,097 tok/s`** `C=32` sustained decode (at both `32K` and `128K` context!).
- **`TP=3` Pooled Offload (`gb202-tp3-pool`, 3× GPUs with `--pool-vram`):** Optional pooled offload deployment for even larger KV budgets (`19.03M` KV default, up to **`62.3 GiB` / `25.00M` KV tokens** at `--pool-vram 60G`).
- **`TP=2` Tiered Offload (`gb202-tp2-pool`, 2× 96 GB SM120 GPUs):** Zero-copy GPU-driven 3-tier MoE offload (`0.000 MB` D2D) — **`185.4 tok/s`** `C=1`, **`360.3 tok/s`** `C=4`, **`418.7 tok/s`** `C=8`, **`564.1 tok/s`** `C=16`, **`20,884 tok/s`** prefill, up to **`10.7 GiB` (`6.38M` KV tokens)** at `--pool-vram 72G`.
- **`TP=1` Tiered Offload (`gb202-tp1-pool`, 1× 96 GB SM120 GPU):** Cold Wave (`wave_cap=64`) double-buffered RAM offload with zero runtime D2H/D2D — **`4.9 GiB` KV cache (`5.80M` KV tokens)** at `--pool-vram 64G`, **`8,225 tok/s`** cold prefill, **`73.5–74.6 tok/s`** `C=1` (`86.0–86.7` per-user), saturating PCIe 5.0 ×16 (`54.5 GB/s`).

**Runtime package only:** This repository publishes the signed Flare runtime core on the [`gb202`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-3.00bpw-FLARE/tree/gb202) revision. Raw quantized checkpoints and quantization scripts are not published here. Flare is NVIDIA's native Rust inference runtime (no Python, no runtime compilation); Transformers, vLLM, SGLang, and llama.cpp cannot load this format.

### What's New in This Rebuild (`gb202` — Verified on Unmodified `flare:release v0.7.4`)

- **Critical Multi-GPU Deadlock Fix ([`flashinfer#381`](https://github.com/local-inference-lab/flashinfer/pull/381)):** Fixes a Lamport epoch offset collision (`0x90c` vs `0x914`) between `OneshotLaunch` and `ClusterMhcAllReducePostYNorm` on the shared 2-slot Lamport buffer — eliminating multi-GPU CUDA-graph replay deadlocks under sustained `C=32` serving.
- **`+17.1%` Faster Cold Prefill on `TP=3` (`43.2K → 50.6K tok/s`):** Upgraded to our latest zero-ABI SM120 prefill & collective stack (`8K: 39.6K`, `32K: 48.7K`, **`128K: 50,605 tok/s`** server).
- **2-Hour Multi-Server Continuous Soak Verified (`0` Failures, `0` Hangs):** Ran continuously for **>2 hours (`7,285 s`)** simultaneously with MXFP4 `TP=4`, MXFP4 `TP=3`, and TrellisMX 2.35 on the same host (`75` completed runs / `15` full cycles): `estonia` **`100.0%` (`15/15`)**, `hotel` `98.4%`, `lavd` **`100.0%` (`15/15`)**, `vision` **`100.0%` (`180/180` images)**, `C=32` burst avg **`2,075`** (max **`2,097`**) @ `0K` / **`2,071`** (max **`2,097`**) @ `32K` — **zero errors, zero stalls, zero hangs**.
- **All 4 Unified Deployments Gate-A Verified on `flare:release v0.7.4`:** `gb202-tp3`, `gb202-tp3-pool`, `gb202-tp2-pool`, and `gb202-tp1-pool` all verified end-to-end (`Sanity '391'`, `Vision 'Red'`).
- **Official FP64 B200 KLD (`128 × 8,192`):** **`0.091991`** (`Top-1 = 91.27%`) — **-14.0% lower KLD** than `2.350 bpw` QAD-v5 (`0.106979`).
- **Paired 100-Task `SWE-bench_Verified` (Live Flare Serving, 65-turn agentic harness):** **`53/100` (`53.0%`)** vs **`57/100` (`57.0%`)** for native MXFP4 (`TP=4`) (`p = 0.344`, **`0` broken JSON payloads** across `4,184` tool calls).

---

## Quick Start (`gb202`, Unmodified `ghcr.io/local-inference-lab/flare:release`)

Flare automatically selects the matching deployment (`gb202-tp3`, `gb202-tp3-pool`, `gb202-tp2-pool`, or `gb202-tp1-pool`) from `--gpus` and `--pool-vram`, downloading only the shared canonical weights and the selected deployment's executables.

> **Docker `io_uring` Note:** Whenever using **`--pool-vram` (offload / `-pool` deployments)** or **`--embedding-table-storage disk`**, always include **`--security-opt seccomp=unconfined`** so Flare's `io_uring` async transfer backend is permitted inside Docker.

### 1. `TP=3` Resident `C=32` (3× 96 GB SM120 GPUs — Fastest, `51.2 GiB` / `20.46M` KV, `50.6K` Prefill, `>2,000 tok/s` at `C=32`)

```sh
docker run --pull=always --rm -it \
  --gpus '"device=0,1,2"' --ulimit memlock=-1:-1 \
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
  -p 127.0.0.1:8000:8000 \
  -v flare-home:/home/flare \
  ghcr.io/local-inference-lab/flare:release \
  run local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-3.00bpw-FLARE \
  --revision gb202 --filename model.safetensors \
  --gpus 0,1,2 --pool-vram 60G --pool-ram 205G \
  --max-concurrency 32 --mtp-draft-tokens 7 \
  --mtp-adaptive-verification --mtp-max-verification-token-budget 64 \
  --mtp-adaptive-verification-alpha 1.0 --scheduler-policy balanced \
  --embedding-table-storage ram --prefix-cache-memory 32G \
  --kv-cache-limit memory --host 0.0.0.0 --port 8000
```

### 3. `TP=2` Tiered Offload (2× 96 GB SM120 GPUs + `>= 256–512 GiB` Host RAM)

```sh
docker run --pull=always --rm -it \
  --gpus '"device=0,1"' --ulimit memlock=-1:-1 \
  --security-opt seccomp=unconfined \
  -p 127.0.0.1:8000:8000 \
  -v flare-home:/home/flare \
  ghcr.io/local-inference-lab/flare:release \
  run local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-3.00bpw-FLARE \
  --revision gb202 --filename model.safetensors \
  --gpus 0,1 --pool-vram 72G --pool-ram 205G \
  --max-concurrency 16 --mtp-draft-tokens 7 \
  --mtp-adaptive-verification --mtp-max-verification-token-budget 64 \
  --mtp-adaptive-verification-alpha 1.0 --scheduler-policy balanced \
  --embedding-table-storage ram --prefix-cache-memory 32G \
  --kv-cache-limit memory --host 0.0.0.0 --port 8000
```

*(Use `--pool-vram 76G` for peak throughput `564 tok/s` `C=16`, or `--pool-vram 72G` for `10.7 GiB` / `6.38M` KV tokens. For hosts with ~320 GiB RAM, switch Engram to `--embedding-table-storage disk --embedding-table-cache-size 112G`.)*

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
  --gpus 0 --pool-vram 64G --pool-ram 205G \
  --max-concurrency 16 --mtp-draft-tokens 7 \
  --mtp-adaptive-verification --mtp-max-verification-token-budget 64 \
  --mtp-adaptive-verification-alpha 1.0 --scheduler-policy balanced \
  --embedding-table-storage ram --prefix-cache-memory 32G \
  --kv-cache-limit memory --host 0.0.0.0 --port 8000
```

*(Gives **`4.9 GiB` / `5.80M` KV tokens**, **`8,225 tok/s`** cold prefill, and **`82.2 tok/s`** 9K-context decode on a single RTX PRO 6000! Use `--pool-vram 68G` for peak multi-user throughput with `0.98M` KV tokens.)*

---

## Verified Serving Benchmarks (`RTX PRO 6000 Blackwell 96 GB`, Unmodified `flare:release v0.7.4`)

### 1. New `gb202-tp3` Resident Gate-A & 2h Soak Matrix (`llm_decode_bench.py`, RAM Engram)

- **Live KV Cache Budget:** **`51.2 GiB` · `20,461,696` KV tokens** (`4,840` shared snapshot slots)
- **Standalone Cold Prefill (`C=1`, Server GPU tok/s):** **`8K`: `39,600`** · **`32K`: `48,700`** · **`128K`: `50,605 tok/s`** (**`+17.1%`** vs prior `43.2K`!)
- **Sustained Aggregate Decode (`tok/s`):**

| Context | `C=1` | `C=4` | `C=8` | `C=16` | `C=32` |
|---|---:|---:|---:|---:|---:|
| **`32K` ctx** | **`340.3`** | **`717.3`** | **`1,014.6`** | **`1,452.7`** | **`2,029.4`** *(soak avg `2,071`, max **`2,097`**)* |
| **`128K` ctx** | **`318.5`** | **`710.7`** | **`989.1`** | **`1,446.5`** | **`2,009.7`** |

### 2. Tiered Offload Deployments (`gb202-tp3-pool`, `gb202-tp2-pool`, `gb202-tp1-pool`)

| Deployment / Config | GPUs | On-GPU KV Cache | `C=1` Agg (`per-user`) | `C=4` Agg | `C=8` Agg | `C=16` Agg | Cold Prefill | Status |
|---|---|---:|---:|---:|---:|---:|---:|:-:|
| `TP=3` Offload `60G` RAM (`gb202-tp3-pool`) | `3× 96 GB` | **`62.3 GiB` (`25.00M` tok)** *(default `19.03M`)* | — | — | — | — | — | Gate A PASS ✅ |
| `TP=2` Offload `76G` RAM (`gb202-tp2-pool`) | `2× 96 GB` | `2.7 GiB` (`1.56M` tok) | **`185.4`** (`196.5`) | **`360.3`** | **`418.7`** | **`564.1`** | **`20,884 tok/s`** | Gate A PASS ✅ |
| `TP=2` Offload `72G` RAM (`gb202-tp2-pool`) | `2× 96 GB` | **`10.7 GiB` (`6.38M` tok)** | `173.1` (`183.7`) | `316.4` | `375.7` | `519.5` | — | Gate A PASS ✅ |
| `TP=1` Offload `64G` RAM (`gb202-tp1-pool`) | `1× 96 GB` | **`4.9 GiB` (`5.80M` tok)** | `73.5` (`86.0`) | `75.6` | `59.5` | `63.8` | **`8,225 tok/s`** | Gate A PASS ✅ |
| `TP=1` Offload `68G` RAM (`gb202-tp1-pool`) | `1× 96 GB` | `0.9 GiB` (`0.98M` tok) | **`74.6`** (`86.7`) | **`80.3`** | `61.8` | **`72.0`** | — | Gate A PASS ✅ |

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
