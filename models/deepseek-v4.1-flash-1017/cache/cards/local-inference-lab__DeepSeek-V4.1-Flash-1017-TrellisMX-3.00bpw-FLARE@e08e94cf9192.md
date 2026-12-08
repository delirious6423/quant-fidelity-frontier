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

This repository publishes a production-signed, **unified multi-TP Hyperflare (Flare)** multimodal runtime package for **DeepSeek-V4.1-Flash-1017**, compressed to **3.000 bpw Hybrid TrellisMX** (`3.039 bpw` with lossless inline CSF scales) with full-rank Quantization-Aware Distillation (QAD-v5), preserving **all 384 routed experts/layer** (zero pruning) and **full multimodal Vision** in **one single `gb202` core** (`435.92 GiB`, canonical `LCM=6` shared weights — zero weight duplication across `TP=1`, `TP=2`, and `TP=3`):

- **`TP=3` Resident `C=32` (`gb202-tp3`, 3× 96 GB SM120 GPUs):** 100% resident in VRAM with `--max-concurrency 32`, `--row-shard-prefill --row-shard-attention`, vocabulary-parallel sampling, single-launch `H24` MLA decode, and SM120 micro-fusions/PDL — **`51.5 GiB` KV cache (`20.58M` KV tokens)** (`52.2 GiB / 20.88M` with `#849` stack sizing), **`43,210 tok/s`** cold prefill, **`392.8–415.6 tok/s`** `C=1` (`7.32 ms/round`), **`700.5–755.6 tok/s`** `C=4`, **`946.1–964.6 tok/s`** `C=8`, **`1,402.8–1,425.9 tok/s`** `C=16`, **`1,991.5–2,034.5 tok/s`** `C=32` (**`73.4 tok/s`** per user at 32 concurrent streams!), and **`392.7 tok/s`** (`420.8` peak) at 9K context.
- **`TP=3` Pooled Offload (`gb202-tp3-pool`, 3× GPUs with `--pool-vram`):** Optional pooled offload deployment for even larger KV budgets (**`62.3 GiB` / `25.00M` KV tokens** at `--pool-vram 60G`).
- **`TP=2` Tiered Offload (`gb202-tp2-pool`, 2× 96 GB SM120 GPUs):** Zero-copy GPU-driven 3-tier MoE offload (`0.000 MB` D2D) — **`185.4 tok/s`** `C=1` (`196.5` per-user), **`360.3 tok/s`** `C=4`, **`418.7 tok/s`** `C=8`, **`564.1 tok/s`** `C=16`, **`193.5 tok/s`** at 9K context, **`20,884 tok/s`** prefill, up to **`10.7 GiB` (`6.38M` KV tokens)** at `--pool-vram 72G`.
- **`TP=1` Tiered Offload (`gb202-tp1-pool`, 1× 96 GB SM120 GPU):** Cold Wave (`wave_cap=64`) double-buffered RAM offload with zero runtime D2H/D2D — **`4.9 GiB` KV cache (`5.80M` KV tokens)** at `--pool-vram 64G`, **`8,225 tok/s`** cold prefill (`+6.7%`), **`73.5–74.6 tok/s`** `C=1` (`86.0–86.7` per-user), **`82.2 tok/s`** at 9K context, `80.3 tok/s` `C=4` (`68G`), saturating PCIe 5.0 ×16 (`54.5 GB/s`).

**Runtime package only:** This repository publishes the signed Flare runtime core on the [`gb202`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-3.00bpw-FLARE/tree/gb202) revision. Raw quantized checkpoints and quantization scripts are not published here. Flare is NVIDIA's native Rust inference runtime (no Python, no runtime compilation); Transformers, vLLM, SGLang, and llama.cpp cannot load this format.

### Highlights (`gb202` — Verified on Unmodified Upstream `flare:release`, RTX PRO 6000 Blackwell 96 GB)

- **Official FP64 B200 KLD (`128 × 8,192`):** **`0.091991`** (`Top-1 = 91.27%`) — **-14.0% lower KLD** than `2.350 bpw` QAD-v5 (`0.106979`) and **-16.1% lower** than pre-QAD 4-card K4 (`0.1097`).
- **Official FP64 B200 KLD (`512 × 2,048`):** **`0.052844`** (`Top-1 = 92.11%`) — **-22.0% lower KLD** than `2.350 bpw` QAD-v5 (`0.067734`).
- **Paired 100-Task `SWE-bench_Verified` (Live Flare Serving, 65-turn agentic harness):** **`53/100` (`53.0%`)** vs **`57/100` (`57.0%`)** for lossless native MXFP4 (`TP=4`) and **`51/100` (`51.0%`)** for `2.350 bpw` QAD-v5 (McNemar `p = 0.344` vs MXFP4; **`25/52` vs `26/52`** on medium `15m–1h` tasks, **`+6`** resolved over `2.350 bpw`; **`0` broken JSON payloads** across `4,184` tool calls).
- **SM120 Decode Micro-Fusions, Single-Launch `H24` MLA & `C=32` Capacity:** Cuts `-212` graph nodes on `TP=3` `B1W8` (`1,478 → 1,266`) via single-launch `ReadOnlyFnFusedM18` + `ClusterMhcAR` PDL overlap, single-launch ragged-tail `H24` MLA `UnifiedDecode` (`-45%` MLA latency), single-launch `FusedRouterTopK` with `LDG.E.NA` weight prefetch, `P8CoupledTopKSum` & KV-cache PDL chaining, `dma_sm_copy` local D2D replacement, and `TP=3` vocabulary-parallel sampling — pushing `TP=3` decode to **`415.6 tok/s` `C=1`**, **`1,425.9 tok/s` `C=16` (`+50.5%`)**, and **`2,034.5 tok/s` `C=32`**.
- **Full Multimodal Vision Enabled:** Native DeepSeek-V4.1 Vision encoder + spatial aligner (`--image-concurrency 1`, patch graphs `576 / 1,152 / 2,304 / 4,608 / 9,216`) live-verified **`12/12 PASS`** on both `TP=3` resident (`bar-chart reasoning` in `0.152 s`) and `TP=1` offload.
- **Zero-Copy `nsys`-Verified Execution:** `0.000 MB` CUDA D2D copies across `TP=3` and `TP=1`, and `0` runtime D2H writebacks, verified directly on unmodified public `ghcr.io/local-inference-lab/flare:release` (`v0.7.0`).

---

## Quick Start (`gb202`, Unmodified `ghcr.io/local-inference-lab/flare:release`)

Flare automatically selects the matching deployment (`gb202-tp3`, `gb202-tp3-pool`, `gb202-tp2-pool`, or `gb202-tp1-pool`) from `--gpus` and `--pool-vram`, downloading only the shared canonical weights and the selected deployment's executables.

### 1. `TP=3` Resident `C=32` (3× 96 GB SM120 GPUs — Fastest, `51.5 GiB` / `20.58M` KV, `>2,000 tok/s` at `C=32`)

```sh
docker run --pull=always --rm -it \
  --gpus '"device=0,1,2"' --ulimit memlock=-1:-1 \
  -p 127.0.0.1:8000:8000 \
  -v flare-home:/home/flare \
  ghcr.io/local-inference-lab/flare:release \
  run local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-3.00bpw-FLARE \
  --revision gb202 --filename model.safetensors \
  --gpus 0,1,2 --max-concurrency 32 --mtp-draft-tokens 7 \
  --mtp-adaptive-verification --mtp-max-verification-token-budget 128 \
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

*(Use `--pool-vram 76G` for peak throughput `564 tok/s` `C=16`, or `--pool-vram 72G` for `10.7 GiB` / `6.38M` KV tokens. For hosts with ~320 GiB RAM, switch Engram to `--embedding-table-storage disk --embedding-table-cache-size 112G`.)*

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

*(Gives **`4.9 GiB` / `5.80M` KV tokens**, **`8,225 tok/s`** cold prefill, and **`82.2 tok/s`** 9K-context decode on a single RTX PRO 6000! Use `--pool-vram 68G` for peak multi-user throughput with `0.98M` KV tokens.)*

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

All numbers measured on dedicated GPUs (`PCIe 5.0 ×16`, `NVreg_EnablePCIERelaxedOrderingMode=1`, `MTP-7` adaptive verification, `6,144`-token prefill chunks, `0` prefix cache). `TP=3` resident decode figures report warm-scheduler 3-run median (and peak):

### Decode & KV Capacity

| Deployment / Config | GPUs | On-GPU KV Cache | `C=1` Agg (`per-user`) | `C=4` Agg | `C=8` Agg | `C=16` Agg | `C=32` Agg | `9K` Long-Ctx Decode | Vision / Tool+MT |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`TP=3` Resident `C=32` (`gb202-tp3`, RAM)** | `3× 96 GB` | **`51.5 GiB` (`20.58M` tok)** | **`392.8`** (`415.6` pk, `7.32 ms/rd`) | **`700.5`** (`755.6` pk) | **`946.1`** (`964.6` pk) | **`1,402.8`** (`1,425.9` pk) | **`1,991.5`** (`2,034.5` pk) | **`392.7 tok/s`** (`420.8` pk) | `12/12` · `14/14` |
| `TP=3` Offload `60G` RAM (`gb202-tp3-pool`) | `3× 96 GB` | **`62.3 GiB` (`25.00M` tok)** | — | — | — | — | — | — | Verified |
| `TP=2` Offload NODE `76G` RAM (`gb202-tp2-pool`) | `2× 96 GB` | `2.7 GiB` (`1.56M` tok) | **`185.4`** (`196.5`) | **`360.3`** | **`418.7`** | **`564.1`** | — | `193.5 tok/s` | `14/14` |
| `TP=2` Offload NODE `72G` RAM (`gb202-tp2-pool`) | `2× 96 GB` | **`10.7 GiB` (`6.38M` tok)** | `173.1` (`183.7`) | `316.4` | `375.7` | `519.5` | — | — | — |
| `TP=2` Offload PIX `76G` Disk `112G` | `2× 96 GB` | `2.7 GiB` (`1.56M` tok) | `175.0` (`189.6`) | `298.7` | `310.4` | `440.3` | — | — | — |
| **`TP=1` Offload `64G` RAM (`gb202-tp1-pool`)** | `1× 96 GB` | **`4.9 GiB` (`5.80M` tok)** | `73.5` (`86.0`) | `75.6` | `59.5` | `63.8` | — | **`82.2 tok/s`** | `12/12` · `14/14` |
| `TP=1` Offload `68G` RAM (`gb202-tp1-pool`) | `1× 96 GB` | `0.9 GiB` (`0.98M` tok) | **`74.6`** (`86.7`) | **`80.3`** | `61.8` | **`72.0`** | — | — | — |

### Cold Prefill Throughput (`cached = 0–1`, `6,144`-token chunks)

| Prompt Length | `TP=3` Resident `C=32` (`RSA=ON`) | `TP=2` Offload (`76G` RAM) | `TP=1` Offload (`64G` RAM) |
|---:|---:|---:|---:|
| `5.9K` tok | **`34,220 tok/s`** (`0.172 s`) | `16,384 tok/s` (`0.358 s`) | — |
| `11.7K` tok | **`39,025 tok/s`** (`0.300 s`) | `17,695 tok/s` (`0.662 s`) | `6,707 tok/s` (`1.742 s`) |
| `23.5K` tok | **`40,172 tok/s`** (`0.584 s`) | `19,829 tok/s` (`1.183 s`) | — |
| `46.7K` tok | **`42,896 tok/s`** (`1.089 s`) | `20,734 tok/s` (`2.254 s`) | `8,059 tok/s` (`5.792 s`) |
| `93.0K` tok | **`43,210 tok/s`** (`2.153 s`) | **`20,884 tok/s`** (`4.455 s`) | **`8,225 tok/s`** (`11.361 s`) |
| `186.5K` tok | **`42,883 tok/s`** (`4.350 s`) | `20,574 tok/s` (`9.066 s`) | `8,219 tok/s` (`22.686 s`) |

---

## Credits & Attribution

See [CREDITS.md](CREDITS.md) for full technical attribution across DeepSeek AI, NVIDIA Hyperflare, Luke Alonso, Brandon M. Music, Joshua Cartu, AzallazA, Martin Vit, and the Local Inference Lab community.
