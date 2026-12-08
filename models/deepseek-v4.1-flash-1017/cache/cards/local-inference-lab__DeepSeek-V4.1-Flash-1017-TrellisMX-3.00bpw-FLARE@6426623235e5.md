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

# DeepSeek-V4.1-Flash-1017 Hybrid TrellisMX 3.00 bpw (Unified `TP=1 / TP=2 / TP=3` Multimodal FLARE Core)

This repository publishes a production-signed, **unified multi-TP Hyperflare (Flare)** multimodal runtime package for **DeepSeek-V4.1-Flash-1017**, compressed to **3.000 bpw Hybrid TrellisMX** (`3.039 bpw` with lossless inline CSF scales) with full-rank Quantization-Aware Distillation (QAD-v5), preserving **all 384 routed experts/layer** (zero pruning) and **full multimodal Vision** in **one single `gb202` core** (`435.64 GiB`, canonical `LCM=6` shared weights — zero weight duplication across `TP=1`, `TP=2`, and `TP=3`):

- **`TP=3` Resident (`gb202-tp3`, 3× 96 GB SM120 GPUs):** 100% resident in VRAM with `--row-shard-prefill --row-shard-attention` — **`53.0 GiB` KV cache (`21.26M` KV tokens)**, **`42,315 tok/s`** cold prefill, **`356.3 tok/s`** `C=1` decode (`376.3` per-user), **`947.5 tok/s`** `C=16` aggregate decode.
- **`TP=3` Pooled Offload (`gb202-tp3-pool`, 3× GPUs with `--pool-vram`):** Optional pooled offload deployment for even larger KV budgets (`62.6 GiB` / `25.11M` KV tokens at `--pool-vram 60G`).
- **`TP=2` Tiered Offload (`gb202-tp2-pool`, 2× 96 GB SM120 GPUs):** Zero-copy GPU-driven 3-tier MoE offload (`0.000 MB` D2D) — **`184.3 tok/s`** `C=1` (`196.1` per-user), **`586.1 tok/s`** `C=16` aggregate, **`194.1 tok/s`** at 9K context, up to **`10.7 GiB` (`6.39M` KV tokens)** at `--pool-vram 72G`.
- **`TP=1` Tiered Offload (`gb202-tp1-pool`, 1× 96 GB SM120 GPU):** Startup-canonicalized RAM offload with zero runtime D2H/D2D — **`4.9 GiB` KV cache (`5.90M` KV tokens)** at `--pool-vram 64G`, **`75.2 tok/s`** `C=1` (`88.6` per-user), **`79.0 tok/s`** at 9K context, up to **`92.1 tok/s`** `C=16` saturating PCIe 5.0 ×16 (`55.6 GB/s`).

> **Runtime package only:** This repository publishes the signed Flare runtime core on the [`gb202`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-3.00bpw-FLARE/tree/gb202) revision. Raw quantized checkpoints and quantization scripts are not published here. Flare is NVIDIA's native Rust inference runtime (no Python, no runtime compilation); Transformers, vLLM, SGLang, and llama.cpp cannot load this format.

### Highlights (`gb202` — Verified on Unmodified Upstream `flare:release`, RTX PRO 6000 Blackwell 96 GB)

- **Official FP64 B200 KLD (`128 × 8,192`):** **`0.091991`** (`Top-1 = 91.27%`) — **-14.0% lower KLD** than `2.350 bpw` QAD-v5 (`0.106979`) and **-16.1% lower** than pre-QAD 4-card K4 (`0.1097`).
- **Official FP64 B200 KLD (`512 × 2,048`):** **`0.052844`** (`Top-1 = 92.11%`) — **-22.0% lower KLD** than `2.350 bpw` QAD-v5 (`0.067734`).
- **Paired 100-Task `SWE-bench_Verified` (Live Flare Serving, 65-turn agentic harness):** **`53/100` (`53.0%`)** vs **`57/100` (`57.0%`)** for lossless native MXFP4 (`TP=4`) and **`51/100` (`51.0%`)** for `2.350 bpw` QAD-v5 (McNemar `p = 0.344` vs MXFP4; **`25/52` vs `26/52`** on medium `15m–1h` tasks, **`+6`** resolved over `2.350 bpw`; **`0` broken JSON payloads** across `4,184` tool calls).
- **Full Multimodal Vision Enabled:** Native DeepSeek-V4.1 Vision encoder + spatial aligner (`--image-concurrency 1`, patch graphs `576 / 1,152 / 2,304 / 4,608 / 9,216`) live-verified **`12/12 PASS`** on both `TP=3` resident and `TP=1` offload (`bar-chart reasoning` in `0.177 s` on `TP=3`).
- **Export-Time Flat VRAM Packing:** All 80 CUDA graphs (`6,144`-token prefill chunks) pack into just `2.32 GiB` reserved VRAM per rank, unlocking **`53.0 GiB` (`21.26M` KV tokens)** on `TP=3` and **`4.9 GiB` (`5.90M` KV tokens)** on `TP=1 64G` even on **unmodified upstream `flare:release`**.
- **Zero-Copy `nsys`-Verified Execution:** `0.000 MB` CUDA D2D copies across `TP=3`, `TP=2`, and `TP=1`, and `0` runtime D2H writebacks (`0.97 MB` telemetry only on `TP=1`).

---

## Quick Start (`gb202`, Unmodified `ghcr.io/local-inference-lab/flare:release`)

Flare automatically selects the matching deployment (`gb202-tp3`, `gb202-tp3-pool`, `gb202-tp2-pool`, or `gb202-tp1-pool`) from `--gpus` and `--pool-vram`, downloading only the shared canonical weights and the selected deployment's executables.

### 1. `TP=3` Resident (3× 96 GB SM120 GPUs — Fastest, `53.0 GiB` / `21.26M` KV)

```sh
docker run --pull=always --rm -it \
  --gpus '"device=0,1,2"' --ulimit memlock=-1:-1 \
  -p 127.0.0.1:8000:8000 \
  -v flare-home:/home/flare \
  ghcr.io/local-inference-lab/flare:release \
  run local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-3.00bpw-FLARE \
  --revision gb202 --filename model.safetensors \
  --gpus 0,1,2 --max-concurrency 16 --mtp-draft-tokens 7 \
  --mtp-adaptive-verification --mtp-max-verification-token-budget 64 \
  --mtp-adaptive-verification-alpha 1.0 --scheduler-policy balanced \
  --embedding-table-storage ram --prefix-cache-memory 32G \
  --kv-cache-limit memory --host 0.0.0.0 --port 8000
```

*(For hosts with `< 320 GiB` RAM, replace `--embedding-table-storage ram` with `--embedding-table-storage disk --embedding-table-cache-size 112G` and add `--security-opt seccomp=unconfined`.)*

### 2. `TP=2` Tiered Offload (2× 96 GB SM120 GPUs + `>= 256–512 GiB` Host RAM)

```sh
docker run --pull=always --rm -it \
  --gpus '"device=0,1"' --ulimit memlock=-1:-1 \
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

*(Use `--pool-vram 76G` for peak `C=16` throughput `586 tok/s`, or `--pool-vram 72G` for `10.7 GiB` / `6.39M` KV tokens. For hosts with ~320 GiB RAM, switch Engram to `--embedding-table-storage disk --embedding-table-cache-size 112G`.)*

### 3. `TP=1` Tiered Offload (1× 96 GB SM120 GPU + `>= 256–512 GiB` Host RAM)

```sh
docker run --pull=always --rm -it \
  --gpus '"device=0"' --ulimit memlock=-1:-1 \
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

*(Gives **`4.9 GiB` / `5.90M` KV tokens** and **`75.2 tok/s`** `C=1` decode on a single RTX PRO 6000! Use `--pool-vram 68G` for peak multi-user throughput with `1.08M` KV tokens.)*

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

## SOLO Serving Benchmarks (`RTX PRO 6000 Blackwell 96 GB`, Unmodified `flare:release`)

All numbers measured SOLO on dedicated idle GPUs (`PCIe 5.0 ×16`, `NVreg_EnablePCIERelaxedOrderingMode=1`, `MTP-7` adaptive verification, `6,144`-token prefill chunks, `0` prefix cache):

### Decode & KV Capacity

| Deployment / Config | GPUs | On-GPU KV Cache | `C=1` Agg (`per-user`) | `C=4` Agg | `C=8` Agg | `C=16` Agg | `9K` Long-Ctx Decode | Vision / Tool+MT |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`TP=3` Resident (`gb202-tp3`, RAM Engram)** | `3× 96 GB` | **`53.0 GiB` (`21.26M` tok)** | **`356.3`** (`376.3`) | **`551.9`** | **`726.4`** | **`947.5`** | **`360.7 tok/s`** | `12/12` · `14/14` |
| `TP=2` Offload NODE `76G` RAM (`gb202-tp2-pool`) | `2× 96 GB` | `2.7 GiB` (`1.57M` tok) | `180.4` (`189.4`) | `338.1` | `404.2` | **`586.1`** | `194.1 tok/s` | `12/12` · `14/14` |
| `TP=2` Offload NODE `72G` RAM (`gb202-tp2-pool`) | `2× 96 GB` | **`10.7 GiB` (`6.39M` tok)** | **`184.3`** (`196.1`) | `336.1` | `384.1` | `538.7` | — | — |
| `TP=2` Offload PIX `76G` Disk `112G` | `2× 96 GB` | `2.7 GiB` (`1.57M` tok) | `163.9` (`175.9`) | `273.8` | `314.4` | `440.9` | — | — |
| **`TP=1` Offload `64G` RAM (`gb202-tp1-pool`)** | `1× 96 GB` | **`4.9 GiB` (`5.90M` tok)** | **`75.2`** (`88.6`) | `75.3` | `64.0` | `68.9` (`92.1` nsys) | **`79.0 tok/s`** | `12/12` · `14/14` |
| `TP=1` Offload `68G` RAM (`gb202-tp1-pool`) | `1× 96 GB` | `0.9 GiB` (`1.08M` tok) | `73.7` (`85.0`) | **`79.5`** | `63.4` | **`75.8`** | — | — |

### Cold Prefill Throughput (`cached = 0–1`, `6,144`-token chunks)

| Prompt Length | `TP=3` Resident (`--row-shard-attention ON`) | `TP=3` Resident (`OFF`, A/B ref) | `TP=2` Offload (`76G` RAM) | `TP=1` Offload (`64G` RAM) |
|---:|---:|---:|---:|---:|
| `5.8K` tok | **`33,191 tok/s`** (`0.177 s`) | `27,819 tok/s` (`0.211 s`) | `16,797 tok/s` (`0.349 s`) | — |
| `11.7K` tok | **`37,804 tok/s`** (`0.310 s`) | `29,282 tok/s` (`0.400 s`) | `18,242 tok/s` (`0.642 s`) | `6,356 tok/s` (`1.838 s`) |
| `23.5K` tok | **`39,042 tok/s`** (`0.601 s`) | `32,271 tok/s` (`0.727 s`) | `20,166 tok/s` (`1.163 s`) | — |
| `46.7K` tok | **`41,851 tok/s`** (`1.117 s`) | `33,171 tok/s` (`1.409 s`) | `21,018 tok/s` (`2.224 s`) | `7,559 tok/s` (`6.175 s`) |
| `93.0K` tok | **`42,315 tok/s`** (`2.199 s`) | `33,105 tok/s` (`2.810 s`) | `21,160 tok/s` (`4.397 s`) | `7,711 tok/s` (`12.119 s`) |
| `186.5K` tok | **`41,888 tok/s`** (`4.453 s`) | `32,127 tok/s` (`5.806 s`) | `20,808 tok/s` (`8.964 s`) | `7,748 tok/s` (`24.067 s`) |

*Enabling `--row-shard-attention` on `TP=3` trades just `2.39 GiB/GPU` (still leaving `53.0 GiB` / `21.26M` KV tokens) for **`+26%` to `+30.4%` faster cold prefill**.*

---

## Credits & Attribution

See [CREDITS.md](CREDITS.md) for full technical attribution across DeepSeek AI, NVIDIA Hyperflare, Luke Alonso, Brandon M. Music, Joshua Cartu, AzallazA, Martin Vit, and the Local Inference Lab community.
