---
license: apache-2.0
base_model:
  - ynaru1203/gemma-4-26b-a4b-it-heretic
  - google/gemma-4-26B-A4B-it
base_model_relation: quantized
library_name: mlx
pipeline_tag: image-text-to-text
tags:
  - mlx
  - omlx
  - oq
  - gemma-4
  - gemma4
  - heretic
  - moe
  - quantized
  - apple-silicon
---

# gemma-4-26b-a4b-it-heretic-oQ3.5

Native **oMLX `oQ3.5`** mixed-precision quantization of [`ynaru1203/gemma-4-26b-a4b-it-heretic`](https://huggingface.co/ynaru1203/gemma-4-26b-a4b-it-heretic) (which is a Heretic-modified derivative of [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it)), built specifically for Apple Silicon via **oMLX 0.8.6rc1** (`omlx.oq.quantize_oq_streaming`).

- **Format**: MLX safetensors (3 shards, **12.83 GiB** vs 14.29 GiB for uniform RTN 4-bit — **-1.46 GiB / -10.2%**)
- **Effective bit-width**: **3.5002** packed bpw / **4.2704** physical bpw (including scales, biases, and preserved BF16 tensors; RTN 4-bit is 4.0017 / 4.7572)
- **License**: Apache 2.0 (inherited from `google/gemma-4-26B-A4B-it` and `ynaru1203/gemma-4-26b-a4b-it-heretic`)

---

## Quantization Details

Quantized with `omlx.oq.quantize_oq_streaming(oq_level=3.5, group_size=64, dtype="bfloat16")` using sensitivity calibration (`code_multilingual`, 128 samples × 256 tokens) on a uniform 4-bit affine proxy of the exact same BF16 checkpoint.

Unlike naive mixed-bit recipes that quantize routers or attention to 3-bit, native `oQ3.5` preserves sensitive modules at higher precision:

| Component | Precision | Module / Tensor Count |
|---|---|---:|
| MoE Routers (`router.*`) | **BF16 (unquantized)** | 90 tensors |
| Vision Tower (`vision_tower.*`) | **BF16 (unquantized)** | 355 tensors |
| Dense MLP `down_proj` | **8-bit** (29 layers) / **6-bit** (1 layer) | 30 modules |
| Dense MLP `gate_proj` / `up_proj` | **5-bit** (29 layers) / **4-bit** (1 layer) | 60 modules |
| Self-Attention `q/k/v/o_proj` | **5-bit / 8-bit** (select 4/6-bit) | 120 modules |
| Text & Vision Embeddings | **4-bit** | 2 modules |
| Routed MoE Experts `down_proj` | **4-bit** (Super Weights protection) | 30 modules |
| Routed MoE Experts `gate_proj` / `up_proj` | **3-bit** (group_size 64, affine) | 60 modules |

### Shard Checksums (SHA-256)

| File | Size (bytes) | SHA-256 |
|---|---:|---|
| `model-00001-of-00003.safetensors` | 5,020,865,114 | `0ef4fd98128b0e0f298411fd16260f26004fbffa20536aa4322cc0c77d2366b6` |
| `model-00002-of-00003.safetensors` | 5,106,845,545 | `e255644fe1edc6a887f410ed1dc753e00005583af2141c29725ab2500293ec49` |
| `model-00003-of-00003.safetensors` | 3,647,746,815 | `2e0f92423bd0599126369f5e0c6d1ae0c980f3248fc213898a43d52f027f674e` |

---

## Benchmarks (Apple M4 Mac mini, 24 GiB Unified Memory)

Evaluated head-to-head against a uniform RTN 4-bit (`group_size=64`, affine, 8-bit routers, 14.29 GiB) conversion of the same BF16 checkpoint on **oMLX 0.8.6rc1** with MoE expert offloading (`resident_fraction=0.5` = 64/128 experts resident; `0.625` = 80/128 resident), 6 GB paged SSD prefix cache, 15 GB memory guard, `temperature=0`, and `enable_thinking=false`.

### 1. Quality (Greedy Decoding, `enable_thinking=false`)

| Evaluation Task | RTN 4-bit (0.5) | **oQ3.5 (0.5)** | **oQ3.5 (0.625)** |
|---|---:|---:|---:|
| Korean instruction & JSON tasks (384 cap) | 3/4 | **4/4** | **4/4** |
| Executable Python/SQL coding tasks (620 cap, 506–614 fixtures each) | 2/4 | **3/4** | **3/4** |
| 40-tool catalog: valid finish & parseable JSON | 10/10 | **10/10** | **10/10** |
| 40-tool catalog: exact tool name, keys, types & values | 9/10 | **9/10** | **9/10** |
| Direct non-tool replies | 3/3 | **3/3** | **3/3** |
| Multi-step tool chains | 2/2 | **2/2** | **2/2** |

- On the Python mutable-default / exact-int grouping benchmark (500 fixtures), `oQ3.5` improved from `113/500` (RTN 4-bit) to **`500/500`**.
- On the 55-character Korean customer-notice rewrite, `oQ3.5` met the constraint (`54/55` chars vs RTN's `57/55`).
- Both RTN 4-bit and `oQ3.5` failed the single-statement SQLite query task under `enable_thinking=false`.

### 2. Speed & Memory

Each speed cell reports **TTFT (seconds) / decode throughput (tok/s)** on isolated single-request runs (100% prefix cache hit rate on follow-up and shared-prefix new-chat turns):

| Workload | RTN 4-bit (0.5) | **oQ3.5 (0.5)** | **oQ3.5 (0.625)** |
|---|---:|---:|---:|
| Korean explanation (160 out) | 0.90s / 28.29 tok/s | 0.85s / 28.30 tok/s | 0.87s / 29.72 tok/s |
| Travel itinerary (400 out) | 0.87s / 35.83 tok/s | 0.73s / 32.57 tok/s | 0.64s / 34.01 tok/s |
| Code explanation (1,387 in / 160 out) | 5.97s / 29.27 tok/s | 5.33s / 27.91 tok/s | 5.06s / 30.83 tok/s |
| 9k tool loop — cold (8,871 in) | 33.48s / 22.20 tok/s | 31.86s / 21.83 tok/s | 29.62s / 25.00 tok/s |
| 9k tool loop — 6 follow-ups (cached) | 0.85s / 23.01 tok/s | 0.82s / 22.50 tok/s | 0.74s / 23.42 tok/s |
| 19k agent loop — cold (18,841 in) | 74.49s / 19.67 tok/s | 71.07s / 19.84 tok/s | 67.25s / 23.30 tok/s |
| 19k agent loop — 5 follow-ups (cached) | 1.02s / 22.66 tok/s | 0.96s / 21.88 tok/s | 0.84s / 22.52 tok/s |
| 19k long prose (~400 out) | 0.98s / 23.23 tok/s | 0.91s / 22.35 tok/s | 0.84s / 22.81 tok/s |

**Physical Memory Footprint (sampled at 0.1 s, 0.000 s macOS warning/critical pressure across all runs):**

| Suite | RTN 4-bit (0.5) peak / idle | **oQ3.5 (0.5) peak / idle** | **oQ3.5 (0.625) peak / idle** |
|---|---:|---:|---:|
| Short & Code | 10.47 / 9.01 GiB | **9.91 / 8.40 GiB** | 11.22 / 9.71 GiB |
| 9k Tool Loop | 10.84 / 9.01 GiB | **10.43 / 8.41 GiB** | 11.80 / 9.71 GiB |
| 19k Agent Loop | 10.85 / 9.01 GiB | **10.34 / 8.40 GiB** | 11.72 / 9.71 GiB |

### 3. Long-Context Envelope on 24 GiB M4 (`oQ3.5`, `resident_fraction=0.5`)

| Input Tokens | Cached Prefix | TTFT | Decode | Peak / Idle Footprint | Min Free RAM | macOS Pressure | oMLX Soft Warning |
|---:|---:|---:|---:|---:|---:|---|---|
| 32,768 | 0 (cold) | 137.33 s | 19.52 tok/s | 11.72 / 8.43 GiB | 35% | Normal (0 s) | None |
| 65,536 | 31,744 | 203.39 s | 14.75 tok/s | 13.51 / 8.43 GiB | 25% | Normal (0 s) | 13.8 GB > 13.5 GB |
| 98,304 | 64,512 | 270.56 s | 12.21 tok/s | 14.39 / 8.43 GiB | 20% | Normal (0 s) | 14.4 GB > 13.5 GB |

---

## Recommended Usage (oMLX)

- **24 GiB Apple Silicon**: enable MoE expert offload with `moe_expert_offload_resident_fraction: 0.5` (~8.4 GiB idle footprint).
- **Context window**: `32768` for warning-free routine use, or `65536` for agentic coding workflows (with paged SSD prefix cache set to 16–20 GB to avoid tail eviction on long sessions).
- **Sampling**: `temperature: 0.2` (`top_p: 0.95`, `top_k: 64`) is recommended for coding and tool calling to minimize special-token omissions on long contexts.

## Notes & Limitations

- Benchmarks above are single-run, text-only evaluations on an Apple M4 24 GiB Mac mini and are not general academic benchmark scores.
- Vision tower weights are preserved in BF16 (unquantized), though vision accuracy was not separately scored in the tables above.
- This is a Heretic-ablated community model; use responsibly and in accordance with applicable laws and the Apache 2.0 License.
