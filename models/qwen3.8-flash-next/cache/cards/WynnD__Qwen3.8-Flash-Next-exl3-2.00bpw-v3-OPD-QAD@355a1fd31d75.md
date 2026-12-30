---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model:
  - Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
quantized_by: WynnD
library_name: exllamav3
pipeline_tag: text-generation
tags:
  - qwen
  - qwen3.8
  - qsa
  - gdn
  - moe
  - exl3
  - exllamav3
  - qad
  - opd
  - dynamic-lru
  - quantization
  - tp1-3090
  - rtx-3090
  - 24gb
---

# Qwen3.8-Flash-Next — EXL3 2.00 bpw V3 (TP1 RTX 3090, Uniform 2.00 bpw + 50% OPD QAD + Dynamic-LRU)

An ExLlamaV3 (`MUL1`) uniform **2.00 bpw** + On-Policy Distillation & Quantization-Aware Distillation (OPD+QAD) release of [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (`125B` total / `6B` active hybrid GDN + QSA MoE + `51B` n-gram embedding + `4B` MTP). Designed to run on a single **24 GiB RTX 3090** via GPU-native **Dynamic-LRU** expert caching (`224/512` resident VRAM slots) and **`--int8-kv`** (`104,832` pure-VRAM KV tokens, `262,272` total with `2.2 GiB` host RAM), as well as 48–96 GiB GPUs with all experts resident in VRAM.

- **Live QAD Telemetry Hub:** [qad.wynndrahorad.com](https://qad.wynndrahorad.com/)
- **Ampere/Ada Flare Recipe (`main`):** [`local-inference-lab/hyperflare-ampere-ada-recipes`](https://github.com/local-inference-lab/hyperflare-ampere-ada-recipes)
- **Unified QAD Pipeline (`main`):** [`WynnD/exl3-qad`](https://github.com/WynnD/exl3-qad)
- **Previous 1.32 bpw Release:** [`WynnD/Qwen3.8-Flash-Next-exl3-1.32bpw-v2-EidoCal-QAD`](https://huggingface.co/WynnD/Qwen3.8-Flash-Next-exl3-1.32bpw-v2-EidoCal-QAD)

---

## Highlights

- **GPQA Diamond (198 items, paired A/B):** **`90.91% (180/198)`** (`+5.05 pp` over V2 `1.32 bpw`'s `85.86%`, `+8.59 pp` over V1 `1.28 bpw`'s `82.32%`; Wilson 95% CI `86.09%–94.17%`; paired flips `16` gained vs `6` lost, McNemar `p=0.0525`):
  - **Biology `78.9%` (`15/19`, `+10.5 pp`)**, **Chemistry `89.2%` (`83/93`, `+8.6 pp`)**, **Physics `95.3%` (`82/86`, `0.0 pp`)**.
  - Average completions dropped **`-24.6%`** (`19,535 → 14,724` tokens) and `hit max_tokens` dropped from **`19 → 1`**.
- **Estonia 136K Long-Context Chain (30 runs):** **`30/30` (`100.0%` PASS)**, `0` decoys, `0` fails, avg `2,993` tokens (`-21.7%` vs V2 `3,823`).
- **LAVD (10 runs, EXACT-only):**
  - **1× RTX PRO 6000 (SM120 FP8 KV, `C=10`):** **`10/10` (`100.0%` PASS) — `9` EXACT / `1` NEAR / `0` FAIL** (up from V2 `8/2/0`), avg `25,309` tokens (`-28.4%` vs V2 `35,325`), `118.6` mean / `119.6` agg gen tok/s.
  - **1× RTX 3090 (SM86 `--int8-kv`, Dynamic-LRU `224/512`, `C=2`):** **`9/9` completed runs (`8` EXACT / `1` NEAR `72, 45.75` / `0` FAIL)** at **`88.1` mean per-req / `84.9` agg gen tok/s**, avg `23,362` tokens (`-33.9%` vs V2), TTFT `8.77s` (run #10 had derived `72, 46.0` in its reasoning trace when the test host hit PCIe `Xid 79`).
- **Exact IEEE-754 FP64 KLD vs Lossless BF16 Teacher:**
  - **24×4096 GPQA Diamond FP64 gate:** **`0.02506` Assistant KLD** (`-60.4%` vs V2 `0.06320`, `-74.7%` vs V1 `0.09914`), **`93.30%` Top-1** (`+3.43 pp`), `high_H = 0.04834`, `p99.9 = 0.490`.
  - **4-domain 4K serving OOD panel:** **`0.03591` Assistant KLD** (`-38.3%` vs V2 `0.05821`), **`94.04%` Top-1** (`+1.61 pp`), `high_H = 0.08923`, `p99 = 0.217`.
- **RTX 3090 (24 GiB, SM86) Live Speed with `--int8-kv` + Dynamic-LRU `224/512` + `chunk=2048` + MTP (`width=6`):**
  - **`104,832` pure-VRAM 8-bit KV tokens** (`2.69×` vs BF16 KV's `38,912`) + `157,440` host-RAM KV tokens (`2.2 GiB` RAM) = **`262,272` total KV tokens** (`17.5s` cold boot, `20.7 GiB` GPU weights + `1.9 GiB` VRAM KV, `20 GiB` free on a 60 GiB host).
  - **Prefill (`C=1`):** **`2,096 tok/s`** (`8K`, `+28.4%` vs V2), **`2,267 tok/s`** (`16K`, `+37.8%`), **`2,292 tok/s`** (`64K`, `+38.3%` vs V2 / `1.84×` vs V3 BF16-KV), **`1,006 tok/s`** (`128K` ext, `+41.5%` vs V3 BF16-KV).
  - **Decode (`C=1` / `C=2` agg):** **`84.5 / 102.3 tok/s`** (`0` ctx), **`83.9 / 104.5 tok/s`** (`16K`), **`77.4 / 101.9 tok/s`** (`64K`), **`77.3 tok/s`** (`128K` ext — faster than V2 `1.32 bpw`'s `75.9 tok/s`), **`69.4 tok/s`** (`240K` ext).

---

## Quantization & Checkpoint Architecture

| Component | Precision / Format | Details |
|---|---|---|
| **Routed Experts** (`24,576` total, 48 layers) | **Uniform `2.00 bpw` EXL3 (`MUL1`)** | Uniform 2-bit trellis quantization across all 512 routed experts per layer (`30.37 GB` routed expert pool) — enables uniform-stride GPU-native Dynamic-LRU slot caching with zero mixed-rate fragmentation |
| **Dense Backbone & `lm_head`** (`301` linears) | **`6.0 bpw` EXL3 (`MUL1`)** | Post-QAD activation-Hessian re-quantized (`mean_proxy_err = 6.88e-5`, `max_proxy_err = 2.17e-4`, `+0.00112` Asst KLD delta) |
| **MTP Draft Head** | **`10/10` BF16 dense** + `1.5 bpw` MTP experts | Lossless BF16 MTP projections (`0.66 GB`) for `width=6` speculative decoding |
| **GDN Decay States** (`A_log`, `dt_bias`) | **FP32** (`72/72` tensors) | Preserved in full FP32 precision |
| **Routers, Indexers, Norms, Hyper-connections, `embed_tokens`** | **BF16** | `embed_tokens` (`1.18 GiB`) mapped in pinned host RAM on 24 GiB GPUs |
| **N-gram PLE Table** (`ngram_embedding.safetensors`) | **4-bit EXL3 (`EXL3_NGRAM_4BIT`)** | `26.24 GB` (`24.44 GiB`) — streams from host RAM or automatic `4 GiB` disk row-cache |
| **Expert Routing Stats** (`expert_stats_v3_25m.safetensors`) | **Safetensors** (`385 KiB`) | Per-layer expert hit counts over the `25.03M`-token teacher cache for hot-seeding `--exl3-dynamic-lru-capacity` |
| **Total Footprint** | **`37.36 GB`** model + **`26.24 GB`** n-gram | **`63.60 GB` (`59.23 GiB`)** total on disk (`35.53 GB` GPU device bytes before Dynamic-LRU offload) |

---

## Calibration & OPD+QAD Recipe

1. **Uniform 2.00 bpw EXL3 PTQ:** Calibrated with native-length EidoCal sequences (`scaled_hessian=True`, `max_scale_ratio=8.0` guard) using our 2.20× accelerated MoE PTQ path ([`turboderp-org/exllamav3#872`](https://github.com/turboderp-org/exllamav3/pull/872)).
2. **Balanced 33/33/33 + 50% On-Policy Distillation (OPD) Teacher Cache:** `25.03M` tokens generated from the lossless BF16 `Qwen3.8-Flash-Next` teacher combining 50% teacher on-policy completions with balanced 33/33/33 Biology / Chemistry / Physics science and canonical multi-domain data (`topk=128` + exact tail bucket = `exact_129bucket_chunked_kl` + `rtr16` router targets), correcting the Biology under-weighting observed in earlier recipes.
3. **BF16-Backbone DDP QAD (`fla-core` GDN):** Sparse row-masked `Blockwise8BitAdamW_FP32Master` with frozen indexers and `lm_head`, trained for `434` steps (`130` Wave 1 + `304` Wave 2, `25,029,646` tokens seen), exporting the best checkpoint at step **`425`** (`best_assistant_kld = 0.03479`). Implemented in the open-source [`WynnD/exl3-qad`](https://github.com/WynnD/exl3-qad) pipeline.
4. **Post-QAD Serving Conversion:** Hessian-calibrated **`6.0/6.0 bpw`** dense backbone + `lm_head` EXL3 re-quantization (`+0.00112` Asst KLD delta) + `10/10` lossless BF16 MTP transplant.

---

## Exact IEEE-754 FP64 KLD Verification (Teacher = Lossless BF16 QFN)

### 4-Domain 4K OOD Panel (`code`, `reasoning`, `tool_use`, `prose`)

| Checkpoint | Asst KLD | Asst Top-1 | `high_H` KLD | `p99` / `p99.9` | `code` | `reasoning` | `tool_use` | `prose` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V1 `1.28 bpw` Serving | `0.06385` | `91.86%` | — | — | — | — | — | — |
| V2 `1.32 bpw` Serving (`5/5` + MTP) | `0.05821` | `92.43%` | `0.14641` | `0.374` / `1.123` | `0.02979` | `0.02955` | `0.11530` | `0.16745` |
| V3 Step 425 (BF16 backbone) | `0.03479` | `94.28%` | `0.08632` | `0.214` / `0.668` | `0.01843` | `0.01371` | `0.07223` | `0.07645` |
| **V3 `2.00 bpw` Serving (`6/6` + MTP)** | **`0.03591`** | **`94.04%`** | **`0.08923`** | **`0.217` / `0.692`** | **`0.01920`** | **`0.01443`** | **`0.07411`** | **`0.07787`** |
| **Delta (V3 vs V2 Serving)** | **`-38.3%`** | **`+1.61 pp`** | **`-39.1%`** | **`-42.0%` / `-38.4%`** | **`-35.5%`** | **`-51.2%`** | **`-35.7%`** | **`-53.5%`** |

### 24×4096 GPQA Diamond FP64 Gate (`70,516` Assistant Tokens)

| Checkpoint | Asst KLD | Asst Top-1 | `high_H` KLD | `p90` / `p99` / `p99.9` | Biology | Chemistry | Physics |
|---|---:|---:|---:|---:|---:|---:|---:|
| V1 `1.28 bpw` Serving | `0.09914` | `88.22%` | `0.18420` | `0.255` / `0.974` / `2.418` | `0.09904` | `0.10913` | `0.08443` |
| V2 `1.32 bpw` Serving | `0.06320` | `89.86%` | `0.12052` | `0.161` / `0.532` / `1.420` | `0.07250` | `0.06300` | `0.05136` |
| **V3 `2.00 bpw` Serving** | **`0.02506`** | **`93.30%`** | **`0.04834`** | **`0.065` / `0.202` / `0.490`** | **`0.02682`** | **`0.02567`** | **`0.02184`** |
| **Delta (V3 vs V2 Serving)** | **`-60.4%`** | **`+3.43 pp`** | **`-59.9%`** | **`-59.7%` / `-62.1%` / `-65.5%`** | **`-63.0%`** | **`-59.3%`** | **`-57.5%`** |

---

## Downstream Benchmarks

Evaluated with `llm_decode_bench.py` (`--completion-stats-save-text`).

| Benchmark | Hardware & KV | V1 `1.28 bpw` | V2 `1.32 bpw` | **V3 `2.00 bpw`** | Notes |
|---|---|---:|---:|---:|---|
| **GPQA Diamond** (`198` items, `T=1.0`, `top_p=0.95`, `seed=42`, `max_tokens=65536`) | 1× RTX PRO 6000 (SM120 FP8 KV, `C=16`) | `82.32% (163/198)` | `85.86% (170/198)` | **`90.91% (180/198)`** | `+5.05 pp` vs V2 (`+16` gained / `-6` lost, McNemar `p=0.0525`) · **Bio `78.9%` (`15/19`, `+10.5 pp`)**, **Chem `89.2%` (`83/93`, `+8.6 pp`)**, **Phys `95.3%` (`82/86`)** · avg `14,724` tok (`-24.6%`), `hit max_tokens` `19 → 1` |
| **Estonia** (`30` runs, `136,584`-tok prompt, `max_tokens=40000`) | 1× RTX PRO 6000 (SM120 FP8 KV, `C=10`) | `30/30` (`100%`) | `30/30` (`100%`) | **`30/30` (`100.0%`)** | `0` decoys, `0` fails · avg `2,993` tok (`-21.7%` vs V2 `3,823`), `89.0` mean / `91.7` agg gen tok/s |
| **LAVD** (`10` runs, `48.3K` chars, no `max_tokens` cap, EXACT-only) | 1× RTX PRO 6000 (SM120 FP8 KV, `C=10`) | `6/10` | `8/10` (`8` EXACT / `2` NEAR) | **`9/10` EXACT (`10/10` PASS)** | `9` EXACT, `1` NEAR, `0` FAIL · avg `25,309` tok (`-28.4%` vs V2 `35,325`), `118.6` mean / `119.6` agg gen tok/s |
| **LAVD** (`10` runs, `48.3K` chars, no `max_tokens` cap, EXACT-only) | **1× RTX 3090 (SM86 `--int8-kv`, Dynamic-LRU `224/512`, `C=2`)** | `6/10` (KIVI 3-bit) | `8/10` (`8` EXACT / `2` NEAR) | **`8/9` EXACT (`9/9` completed)** | `8` EXACT, `1` NEAR (`72, 45.75`), `0` FAIL across the 9 completed runs at **`88.1` mean / `84.9` agg gen tok/s**, avg `23,362` tok (`-33.9%` vs V2), TTFT `8.77s`; run #10 had derived `72, 46.0` mid-trace before host PCIe `Xid 79` |

---

## RTX 3090 (24 GiB, SM86) Throughput — `--int8-kv` vs BF16 KV (Dynamic-LRU `224/512`)

Measured head-to-head on identical V3 `2.00 bpw` weights on a single RTX 3090 (`ga102-tp1`, `--exl3-dynamic-lru-capacity 224`, `--prefill-chunk-size 2048`, `--max-concurrency 2`, MTP `width=6`, `expert_stats_v3_25m.safetensors`, `4 GiB` disk PLE row-cache).

| Metric | V3 `2.00 bpw` BF16 KV | **V3 `2.00 bpw` `--int8-kv`** | V2 `1.32 bpw` `--int8-kv` (ref) |
|---|---:|---:|---:|
| **Pure-VRAM KV tier** | `38,912` tok | **`104,832` tok (`2.69×`)** | `120,960` tok (`96,768` w/ ext) |
| **Total KV (VRAM + Host RAM)** | `262,272` tok (`5.6 GiB` RAM) | **`262,272` tok (`2.2 GiB` RAM)** | `512K` (`5.6 GiB` RAM) |
| **Cold Boot Time** | `17.8s` | **`17.5s`** | — |
| **8K Prefill** (`C=1`) | `2,088 tok/s` (`3.93s`) | **`2,096 tok/s` (`3.91s`)** | `1,632 tok/s` (`+28.4%`) |
| **16K Prefill** (`C=1`) | `2,257 tok/s` (`7.17s`) | **`2,267 tok/s` (`7.13s`)** | `1,645 tok/s` (`+37.8%`) |
| **64K Prefill** (`C=1`) | `1,243 tok/s` (`51.58s`) | **`2,292 tok/s` (`27.97s`, `1.84×`)** | `1,657 tok/s` (`+38.3%`) |
| **128K Prefill** (`C=1`, ext) | `711 tok/s` (`179.99s`) | **`1,006 tok/s` (`127.30s`, `+41.5%`)** | `1,411 tok/s` |
| **0 ctx Decode** (`C=1` / `C=2` agg) | `83.1 tok/s` / — | **`84.5 tok/s` / `102.3 tok/s`** | `91.0` / `136.4 tok/s` |
| **16K Decode** (`C=1` / `C=2` agg) | `81.1 tok/s` / — | **`83.9 tok/s` / `104.5 tok/s`** | `88.9` / `139.1 tok/s` |
| **64K Decode** (`C=1` / `C=2` agg) | `72.2 tok/s` / — | **`77.4 tok/s` / `101.9 tok/s`** | `80.9 tok/s` / — |
| **128K Decode** (`C=1`, ext) | `69.2 tok/s` | **`77.3 tok/s` (`+11.7%`)** | `75.9 tok/s` (V3 faster!) |
| **240K Decode** (`C=1`, ext) | `62.9 tok/s` | **`69.4 tok/s` (`+10.3%`)** | — |
| **512-tok e2e** (`C=1` / `C=2` agg) | `73.6` / `96.0 tok/s` | **`77.3` / `99.1 tok/s`** | `73.4` (`1.05×`) / `115.3 tok/s` |

Because V3 generates **`22%–34%` fewer tokens per answer** than V2 across GPQA, Estonia, and LAVD, full answers typically complete in less wall-clock time on an RTX 3090 than V2 `1.32 bpw` even at short contexts, while delivering `1.38×` faster 16K–64K prefill and beating V2 raw decode speed at 128K context.

---

## Quick Start (RTX 3090 / Ampere & Ada via Flare)

1. Install [`local-inference-lab/hyperflare-ampere-ada-recipes`](https://github.com/local-inference-lab/hyperflare-ampere-ada-recipes) (`main`):
   ```bash
   git clone https://github.com/local-inference-lab/hyperflare-ampere-ada-recipes.git
   cd hyperflare-ampere-ada-recipes
   uv sync
   ```
   > **Note on `EXL3_NGRAM_4BIT`:** Serving the 4-bit EXL3 `ngram_embedding.safetensors` table in the native `flare` binary currently requires [`NVIDIA/hyperflare-inference#1361`](https://github.com/NVIDIA/hyperflare-inference/pull/1361) until merged upstream.

2. Export the native `ga102-tp1` core for a single 24 GiB RTX 3090 (optionally passing `--exl3-expert-stats` pointing at the bundled `expert_stats_v3_25m.safetensors` to hot-seed the 224 VRAM LRU slots):
   ```bash
   .venv/bin/ignition-ampere-ada export qwen3.8-flash-exl3-2.00bpw \
     --gpus 0 \
     --prefill-chunk-size 2048 \
     --max-concurrency 2 \
     --int8-kv \
     --exl3-dynamic-lru-capacity 224 \
     --exl3-expert-stats /path/to/snapshot/expert_stats_v3_25m.safetensors
   ```

3. Serve the exported core with native `flare` (zero Python at runtime):
   ```bash
   flare run <EXPORTED_CORE_PATH> --host 0.0.0.0 --port 8000
   ```

---

## License

This quantized derivative is distributed under the upstream [`qwen-community-1.0`](LICENSE) license from `Qwen/Qwen3.8-Flash-Next`.
