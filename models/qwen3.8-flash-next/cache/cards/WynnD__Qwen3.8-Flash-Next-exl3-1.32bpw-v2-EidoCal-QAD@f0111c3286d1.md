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
  - eidocal
  - mckp
  - latticeq
  - quantization
  - tp1-3090
  - rtx-3090
  - 24gb
---

# Qwen3.8-Flash-Next — EXL3 1.32 bpw V2 (TP1 3090, EidoCal 55/20/25 + Damped MCKP + 17-Domain Canonical QAD)

An ExLlamaV3 (`MUL1`) + Quantization-Aware Distillation (QAD) release of [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (`125B` total / `6B` active hybrid GDN + QSA MoE + `51B` n-gram embedding + `4B` MTP), built to fit a single **24 GiB RTX 3090** (with `--int8-kv` and cold-expert host mapping) as well as 32–96 GiB cards at full VRAM speed.

- **Live QAD Telemetry Hub:** [qad.wynndrahorad.com/qfn](https://qad.wynndrahorad.com/qfn/)

---

## Highlights

- **GPQA Diamond (198 items, paired A/B):** **`85.86% (170/198)`** (`+3.54 pp` over V1 `1.28 bpw`'s `82.32%`), with **Physics `95.3%` (`82/86`)**, **Chemistry `80.6%` (`75/93`)**, `0` truncated, `0` unparseable, and `-2.4%` shorter average completions (`19,535` tokens).
- **Estonia 136K Long-Context Chain (30 runs):** **`30/30` (`100.0%` PASS)**, `0` decoys, `0` fails.
- **LAVD (10 runs, EXACT-only) — Live on 1× RTX 3090 (`--int8-kv`):** **`8/10` (`80%` EXACT)**, **`10/10` exact `72`-ticket count**, `2` NEAR (`+/-0.25h`), `0` FAIL at **`93.1 tok/s/req`** (`C=2`) — matching SM120 native FP8 KV (`8/10`) 1-for-1 and beating KIVI 3-bit (`6/10`) by `+20 pp`.
- **Exact FP64 KLD vs Lossless BF16 Teacher:**
  - **4-domain 4K serving OOD panel:** **`0.05821` Assistant KLD** (`-8.8%` vs V1 `0.06385`), **`92.43%` Top-1** (`+0.57 pp`).
  - **24×4096 GPQA Diamond FP64 gate:** **`0.06331` Assistant KLD** (`-36.2%` vs V1 `0.09920`), **`89.87%` Top-1** (`+1.62 pp`), `p99.9 = 1.479` (`-38.8%`).
- **RTX 3090 (24 GiB, SM86) Live Speed with `--int8-kv` + `cold-100` + MTP (`width=6`):**
  - **`120,960` pure-VRAM 8-bit KV tokens** (`2.01 GiB` KV · `20.7 GiB` GPU + `4.2 GiB` mapped host · `24.4 GiB` n-gram RAM) — or **`512K` extended context** (`96,768` VRAM + `415,232` host RAM in only `5.6 GiB` RAM).
  - **Decode:** **`91.0 tok/s`** (`C=1`, 0 ctx), **`88.9 tok/s`** (`C=1`, 16K ctx), **`80.9 tok/s`** (`C=1`, 64K ctx), **`75.9 tok/s`** (`C=1`, 128K extended), **`139.1 tok/s`** (`C=2` agg, 16K ctx).
  - **Prefill:** **`1,632 tok/s`** (8K), **`1,645 tok/s`** (16K), **`1,657 tok/s`** (64K), **`1,411 tok/s`** (128K extended — **`2.92×` faster** than lossless BF16 KV on the same hardware).

---

## Quantization & Checkpoint Architecture

| Component | Precision / Format | Details |
|---|---|---|
| **Routed Experts** (`24,576` total, 48 layers) | **`1.3200 bpw` EXL3 (`MUL1`)** | Damped `prob^0.30 × ‖W‖_F²` global MCKP with boundary protection (`L0 = 1.500 bpw`, `L47 = 1.525 bpw`): `r0_100` `2,493` (`10.1%`), `r1_117` `9,652` (`39.3%`), `r2_150` `12,351` (`50.3%`), `r3_200` `80` (`0.3%`) |
| **Dense Backbone & `lm_head`** (`301` linears) | **`5.0 bpw` EXL3 (`MUL1`)** | Post-QAD activation-Hessian re-quantized (`64` real training seqs; `mean_proxy_err = 0.000261`, `max_proxy_err = 0.000853`) |
| **MTP Draft Head** | **`10/10` BF16 dense** + `1.5 bpw` MTP experts | Lossless BF16 MTP projections (`0.66 GB`) for `width=6` speculative decoding |
| **GDN Decay States** (`A_log`, `dt_bias`) | **FP32** (`72/72` tensors) | Preserved in full FP32 precision |
| **Routers, Indexers, Norms, Hyper-connections, `embed_tokens`** | **BF16** | `embed_tokens` (`1.21 GiB`) mapped host on 24 GiB cards |
| **N-gram PLE Table** (`ngram_embedding.safetensors`) | **4-bit EXL3 (`EXL3_NGRAM_4BIT`)** | `26.24 GB` (`24.44 GiB`) — runs in host RAM (`--embedding-table-storage ram`) or disk row-cache |
| **Total Footprint** | **`26.65 GB`** model + **`26.24 GB`** n-gram | **`52.89 GB` (`49.26 GiB`)** total on disk |

---

## Calibration & QAD Recipe

1. **PTQ Calibration (`EidoCal 55/20/25`):** `933` native-length sequences (`1,085,488` active tokens, zero padding/noise): `56.61%` raw text, `20.42%` assistant, `22.97%` agentic reasoning across 20 domains (`scaled_hessian=True`, `max_scale_ratio=8.0` guard).
2. **Lossless BF16 Teacher Cache:** `21.60M` unique tokens (`9,124` packed 4K chunks) spanning 17 canonical domains plus `12.94%` prose (`topk=128` + exact tail bucket + `rtr16` router targets); routing balance QC `mean_gini = 0.3363`, `median_p99_p10 = 7.82×` across `10.36B` expert hits.
3. **BF16-Backbone DDP QAD:** Sparse row-masked `Blockwise8BitAdamW_FP32Master`, split Hadamard-scale LR (`suh=1e-5`, `svh=2e-4`), `carrier_lr=5e-6`, `dense_lr=5e-6`, `router_lr=2e-6`, `gdn_decay_lr=1e-6`, unweighted `prompt_loss_weight=1.0` (protects prose), `router_kl_weight=0.02`, frozen indexers & `lm_head`. Exported at step 250 (`85` Wave 1 + `165` Wave 2, `18.93M` tokens, 10/10 monotonic eval improvements).
4. **Post-QAD Serving Conversion:** Hessian-calibrated `5.0/5.0 bpw` dense + `lm_head` EXL3 re-quantization (`+0.00148` Asst KLD delta) + `10/10` lossless BF16 MTP transplant.

---

## Exact IEEE-754 FP64 KLD Verification (Teacher = Lossless BF16 QFN)

### 4-Domain 4K OOD Panel (`code`, `reasoning`, `tool_use`, `prose`)

| Checkpoint | Asst KLD | Asst Top-1 | `high_H` KLD | `p99` / `p99.9` | `code` | `reasoning` | `tool_use` | `prose` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V2 Pre-QAD (EidoCal PTQ) | `0.09551` | `90.14%` | `0.24183` | `0.654` / `1.937` | — | — | — | — |
| V2 Step 250 (BF16 backbone) | `0.05673` | `92.58%` | `0.14251` | `0.369` / `1.121` | `0.02855` | `0.02881` | `0.11284` | `0.16489` |
| **V2 `1.32 bpw` Serving (`5/5` + MTP)** | **`0.05821`** | **`92.43%`** | **`0.14641`** | **`0.374` / `1.123`** | **`0.02979`** | **`0.02955`** | `0.11530` | **`0.16745`** |
| V1 `1.28 bpw` Serving (baseline) | `0.06385` | `91.86%` | — | — | — | — | — | — |
| **Delta (V2 vs V1 Serving)** | **`-8.8%`** | **`+0.57 pp`** | — | — | — | — | — | — |

### 24×4096 GPQA Diamond FP64 Gate (`70,516` Assistant Tokens)

| Checkpoint | Asst KLD | Asst Top-1 | `p90` / `p99` / `p99.9` | Biology | Chemistry | Physics |
|---|---:|---:|---:|---:|---:|---:|
| V1 `1.28 bpw` Serving | `0.09920` | `88.25%` | `0.254` / `0.968` / `2.417` | `0.09940` | `0.10897` | `0.08441` |
| **V2 `1.32 bpw` Serving** | **`0.06331` (`-36.2%`)** | **`89.87%` (`+1.62 pp`)** | **`0.161` / `0.534` / `1.479`** | **`0.07258` (`-27.0%`)** | **`0.06309` (`-42.1%`)** | **`0.05153` (`-39.0%`)** |

---

## Downstream Benchmarks

Evaluated with `llm_decode_bench.py` (`--completion-stats-save-text`).

| Benchmark | Hardware & KV | V1 `1.28 bpw` | **V2 `1.32 bpw`** | Notes |
|---|---|---:|---:|---|
| **GPQA Diamond** (`198` items, `T=1.0`, `top_p=0.95`, `seed=42`, `max_tokens=65536`) | 1× RTX PRO 6000 (SM120 FP8 KV, `C=16`) | `82.32% (163/198)` | **`85.86% (170/198)`** | `+3.54 pp` (`+21` gained / `-14` lost, McNemar `p=0.31`) · **Physics `95.3%` (`82/86`)**, **Chemistry `80.6%` (`75/93`)**, Biology `68.4%` (`13/19`) · `0` trunc, `0` unparseable · avg `19,535` tok (`-2.4%`) |
| **Estonia** (`30` runs, `136,584`-tok prompt, `max_tokens=40000`) | 1× RTX PRO 6000 (SM120 FP8 KV, `C=10`) | `30/30` (`100%`) | **`30/30` (`100.0%`)** | `0` decoys, `0` fails, `0` trunc · `6,107 tok/s` prefill |
| **LAVD** (`10` runs, `48.3K` chars, no `max_tokens` cap, EXACT-only) | **1× RTX 3090 (SM86 `--int8-kv`, `C=2`)** | `6/10` (KIVI 3-bit) · `9/10` (BF16) | **`8/10` (`80%` EXACT)** | **`10/10` exact `72`-ticket count**, `2` NEAR (`+/-0.25h`), `0` FAIL · **`93.1 tok/s/req`** (`177.4` wall tok/s, TTFT `6.31s`) |
| **LAVD** (`10` runs, `48.3K` chars, no `max_tokens` cap, EXACT-only) | 1× RTX PRO 6000 (SM120 FP8 KV, `C=10`) | `6/10` (KIVI) · `9/10` (BF16) | **`8/10` (`80%` EXACT)** | `8` EXACT, `2` NEAR (`-0.25h`), `0` FAIL — matches SM86 `--int8-kv` 1-for-1 |

---

## RTX 3090 (24 GiB, SM86) Throughput — `--int8-kv` vs Lossless BF16 KV

Measured head-to-head on identical V2 `1.32 bpw` weights (`cold-100` = `6.32%` host hits, `prefill512`, MTP `width=6`, `20.7 GiB` GPU + `4.2 GiB` mapped host + `24.4 GiB` n-gram RAM).

| Metric | Lossless BF16 KV (`--kv-cache-extend 512k`) | **`--int8-kv`** (Pure VRAM / `+ 512k ext`) | Delta |
|---|---:|---:|---:|
| **Pure-VRAM KV tier** | `38,912` tok | **`120,960` tok** (`96,768` w/ ext) | **`2.49×`–`3.11×` VRAM KV** |
| **Host RAM for `512K` ext** | `11.7 GiB` | **`5.6 GiB`** | **`2.1×` less RAM** |
| **8K Prefill** (`C=1`) | `1,615 tok/s` | **`1,632 tok/s`** | `+1.1%` |
| **16K Prefill** (`C=1`) | `1,637 tok/s` | **`1,645 tok/s`** | `+0.5%` |
| **64K Prefill** (`C=1`) | `1,058 tok/s` (`60.6s`) | **`1,657 tok/s` (`38.7s`)** | **`+56.6%` (`1.57×`)** |
| **128K Prefill** (`C=1`, ext) | `484 tok/s` (`264.4s`) | **`1,411 tok/s` (`90.7s`)** | **`+191.5%` (`2.92×`)** |
| **0 ctx Decode** (`C=1` / `C=2` agg) | `98.4 tok/s` / — | **`91.0 tok/s` / `136.4 tok/s`** | `-7.5%` (`C=1`) |
| **16K Decode** (`C=1` / `C=2` agg) | `91.3 tok/s` / — | **`88.9 tok/s` / `139.1 tok/s`** | `-2.6%` (`C=1`) |
| **64K Decode** (`C=1`) | `80.8 tok/s` | **`80.9 tok/s`** | `+0.1%` |
| **128K Decode** (`C=1`, ext) | Timed out | **`75.9 tok/s`** | **Clean `75.9 tok/s`** |

---

## License

This quantized derivative is distributed under the upstream [`qwen-community-1.0`](LICENSE) license from `Qwen/Qwen3.8-Flash-Next`.
