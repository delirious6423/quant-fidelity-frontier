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
  - mlx-vlm
  - omlx
  - gemma-4
  - gemma4
  - heretic
  - moe
  - 4-bit
  - quantized
  - apple-silicon
---

# gemma-4-26b-a4b-it-heretic-mlx-4bit

Uniform **MLX 4-bit** (`affine`, `group_size=64`, 8-bit MoE routers) quantization of [`ynaru1203/gemma-4-26b-a4b-it-heretic`](https://huggingface.co/ynaru1203/gemma-4-26b-a4b-it-heretic) (a Heretic-modified derivative of [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it)), converted with `mlx_vlm.convert` for Apple Silicon (`mlx-vlm` / `oMLX`).

- **Format**: MLX safetensors (3 shards, **14.29 GiB**)
- **Effective bit-width**: **4.0017** packed bpw / **4.7572** physical bpw (including scales, biases, and 8-bit routers)
- **License**: Apache 2.0 (inherited from `google/gemma-4-26B-A4B-it` and `ynaru1203/gemma-4-26b-a4b-it-heretic`)
- **Related variant**: If you use **oMLX** and want lower memory/disk usage (**12.83 GiB**) with stronger Korean/coding scores, see [`gihyeon2/gemma-4-26b-a4b-it-heretic-oQ3.5`](https://huggingface.co/gihyeon2/gemma-4-26b-a4b-it-heretic-oQ3.5). This 4-bit RTN checkpoint retains slightly faster short-form decode (~+9% on 400-token travel prose) and standard uniform `mlx-vlm` layout.

---

## Quantization Details

Converted from BF16 using `mlx_vlm.convert(quantize=True, q_bits=4, q_group_size=64, q_mode="affine")`:

| Component | Precision | Module Count |
|---|---|---:|
| MoE Routers (`language_model.model.layers.*.router.proj`) | **8-bit** (`group_size=64`, affine) | 30 modules |
| All other quantized linear & expert projections | **4-bit** (`group_size=64`, affine) | 296 modules |

### Shard Checksums (SHA-256)

| File | Size (bytes) | SHA-256 |
|---|---:|---|
| `model-00001-of-00003.safetensors` | 5,320,218,461 | `03e97935491d4be035bcbb80ff70b740d2f5d97b23c091dd32bc2623d7a382a5` |
| `model-00002-of-00003.safetensors` | 5,363,328,390 | `7c7cf5c3b4a4d560253d430afa03af6a2ebc5929450b1fe6d7a4bb9b10ad5fe4` |
| `model-00003-of-00003.safetensors` | 4,662,322,081 | `161637d6fc40dfbfe9e94e67fde0580a511b7dc5dcc61a428c6820165da4e10e` |

---

## Benchmarks (Apple M4 Mac mini, 24 GiB Unified Memory)

Measured on **oMLX 0.8.6rc1** with MoE expert offloading (`moe_expert_offload_resident_fraction=0.5`, i.e. 64/128 experts resident), 6 GB paged SSD prefix cache, 15 GB memory guard, `temperature=0`, and `enable_thinking=false`.

### 1. Quality (Greedy Decoding, `enable_thinking=false`)

| Evaluation Task | RTN 4-bit (0.5) | oQ3.5 (0.5) Reference |
|---|---:|---:|
| Korean instruction & JSON tasks (384 cap) | 3/4 | 4/4 |
| Executable Python/SQL coding tasks (620 cap, 506–614 fixtures each) | 2/4 | 3/4 |
| 40-tool catalog: valid finish & parseable JSON | **10/10** | 10/10 |
| 40-tool catalog: exact tool name, keys, types & values | **9/10** | 9/10 |
| Direct non-tool replies | **3/3** | 3/3 |
| Multi-step tool chains | **2/2** | 2/2 |

- Passed Python free-interval clipping (`506/506`) and earliest longest Unicode substring (`506/506`); scored `113/500` on the mutable-default grouping fixture and `0/101` on the single-statement SQLite task (its final SQL query alone passed `101/101`, but the reply included two statements).
- Scored `3/4` on Korean tasks (the 55-char customer notice used 57 characters; clean Korean prose with no typos or garbled tokens).

### 2. Speed & Memory (`resident_fraction=0.5`)

Each speed cell reports **TTFT (seconds) / decode throughput (tok/s)** on isolated single-request runs (100% prefix cache hit rate on follow-up and shared-prefix new-chat turns):

| Workload | RTN 4-bit (0.5) | oQ3.5 (0.5) Reference |
|---|---:|---:|
| Korean explanation (160 out) | 0.90s / **28.29 tok/s** | 0.85s / 28.30 tok/s |
| Travel itinerary (400 out) | 0.87s / **35.83 tok/s** | 0.73s / 32.57 tok/s |
| Code explanation (1,387 in / 160 out) | 5.97s / **29.27 tok/s** | 5.33s / 27.91 tok/s |
| 9k tool loop — cold (8,871 in) | 33.48s / **22.20 tok/s** | 31.86s / 21.83 tok/s |
| 9k tool loop — 6 follow-ups (cached) | 0.85s / **23.01 tok/s** | 0.82s / 22.50 tok/s |
| 9k tool loop — 2 new chats (cached) | 0.81s / **24.47 tok/s** | 0.80s / 23.59 tok/s |
| 19k agent loop — cold (18,841 in) | 74.49s / 19.67 tok/s | 71.07s / 19.84 tok/s |
| 19k agent loop — 5 follow-ups (cached) | 1.02s / **22.66 tok/s** | 0.96s / 21.88 tok/s |
| 19k long prose (~359 out) | 0.98s / **23.23 tok/s** | 0.91s / 22.35 tok/s |

**Physical Memory Footprint (sampled at 0.1 s, 0.000 s macOS warning/critical pressure across all runs):**

| Suite | Peak / Idle Footprint | Min Free RAM | Prefix Hits |
|---|---:|---:|---:|
| Short & Code | 10.47 / 9.01 GiB | 38% | 0/3 |
| 9k Tool Loop | 10.84 / 9.01 GiB | 36% | 8/8 |
| 19k Agent Loop | 10.85 / 9.01 GiB | 35% | 6/6 |

### 3. Long-Context Envelope on 24 GiB M4 (`resident_fraction=0.5`)

| Input Tokens | Cached Prefix | TTFT | Decode | Peak Footprint | Min Free RAM | macOS Pressure |
|---:|---:|---:|---:|---:|---:|---|
| 32,768 | 0 (cold) | 140.57 s | 20.50 tok/s | 12.37 GiB | 26% | Normal (0 s) |
| 65,536 | 31,744 | 207.06 s | 15.12 tok/s | 13.97 GiB | 18% | Normal (0 s) |

---

## Recommended Usage (oMLX / mlx-vlm)

- **24 GiB Apple Silicon**: enable MoE expert offload with `moe_expert_offload_resident_fraction: 0.5` (~9.0 GiB idle footprint) and `max_context_window: 32768` (or `65536` with an expanded paged SSD prefix cache).
- **32 GiB+ Apple Silicon**: can run fully resident without expert offloading for higher decode speeds.
- **Sampling**: `temperature: 0.2` (`top_p: 0.95`, `top_k: 64`) works cleanly for coding and tool-calling workloads.

## Notes & Limitations

- Benchmarks above are single-run, text-only evaluations on an Apple M4 24 GiB Mac mini and are not general academic benchmark scores.
- Vision functionality is preserved in the checkpoint, though vision accuracy was not separately scored in the tables above.
- This is a Heretic-ablated community model; use responsibly and in accordance with applicable laws and the Apache 2.0 License.
