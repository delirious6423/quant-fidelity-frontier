---
license: apache-2.0
license_link: LICENSE
base_model:
  - Qwen/Qwen3.8-27B
  - z-lab/Qwen3.8-27B-DFlash2
base_model_relation: quantized
library_name: refract
pipeline_tag: image-text-to-text
tags:
  - refract
  - photon
  - hint8
  - hint8-pc
  - w8a8
  - hadamard
  - apple-silicon
  - metal
  - metal4
  - nax
  - qwen3.8
  - qwen3_5
  - gdn
  - mtp
  - dflash2
  - speculative-decoding
  - vision
  - 8-bit
  - experimental
---

# Qwen3.8-27B — Refract Pure 8-Bit (`HINT8-PC`)

A single-file pure 8-bit **`RFRT v1`** (`HINT8-PC`) checkpoint converted directly from the official BF16 [**Qwen/Qwen3.8-27B**](https://huggingface.co/Qwen/Qwen3.8-27B) release, bundling the full 64-layer hybrid Gated DeltaNet + full-attention backbone, embedded 27-layer multimodal Vision tower (`3D M-RoPE`), native MTP-1 head, and embedded [**z-lab/Qwen3.8-27B-DFlash2**](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) block-diffusion speculative drafter for [**Refract**](https://github.com/CerebralCoding/refract) on **Apple Silicon Metal 4** (`macOS 26.0+ arm64`).

> **Experimental Pre-Release Notice (`Refract 0.5.9-experimental`):** Refract and the `RFRT v1` binary checkpoint schema are experimental research software under active development and are not production-ready. Binary layouts, CLI flags, and serving APIs may change before `1.0`. This release is an independent community packaging with no affiliation with or endorsement by Qwen / Alibaba Cloud, z-lab, Fujitsu Limited, or Apple.

---

## 1. Overview

**Refract** is a hardware-native Zig + Metal 4 inference engine for Apple Silicon (featuring native Apple M5 `MTLGPUFamilyApple10` Neural Accelerator `W8A8` kernels and zero Python, MLX, PyTorch, or `llama.cpp` runtime dependencies).

This checkpoint packages official **Qwen3.8-27B** (26.9B dense hybrid LM + Vision + DFlash-2 + MTP-1, 256K native context, text + image input) into one self-contained `32.57 GiB` (`34,968,129,504` bytes) `RFRT v1` file (`qwen38-27b-hint8.rfrt`):

- **Canonical Pure 8-Bit `HINT8-PC` Weights (from Official BF16):** 256-point signed Fast Walsh–Hadamard Transform (`H_256 · D(seed)`) + symmetric per-channel FP32-scaled `int8` weights (`496` `hint8_pc` tensors) running native Apple M5 NAX `int8 × int8 → int32` (`W8A8`) matrix multiplication during prefill and speculative verification, with fused FWHT-256 decode GEMV.
- **Zero-Blit Ping-Pong GDN Verification + 32-Row GQA NAX SDPA:** Speculative verification writes tentative Gated DeltaNet recurrent states into alternating ping-pong buffers (0 capture blits, 0 restore blits, O(1) pointer swap on full acceptance, and single-pass WY-16 deferred commit replay on partial acceptance), paired with 32-row 8-SIMD-group GQA NAX Dense SDPA for both prefill and Split-K verification.
- **All-in-One Vision + Dual Embedded Speculative Drafters (`cascade` + Continuous-Batched Q4-G64 `mtp`):** Embeds the 27-layer multimodal Vision encoder (`333` tensors), native MTP head, and 5-layer `z-lab/Qwen3.8-27B-DFlash2` block-diffusion drafter (`81` tensors, running at `block_size = 16` + SuffixDecoding cascade) inside a single `.rfrt` file. In `0.5.9-experimental`, `--draft-mode mtp` compresses the native MTP body on the fly to Q4-G64 (`425 -> 239 MB`) with KV-only MTP prefill, windowed Coarse-2 + hardware indirect early-exit, and full continuous batched MTP-N (`B = 1..8`, `194.0 tok/s` greedy / `181.3 tok/s` creative 8-stream aggregate, `28.57 GiB` total GPU with `DFlash-2` unloaded).

---

## 2. Model & Checkpoint Specifications

Verified directly via `refract inspect` and live server startup on Apple M5 Max:

| Property | Value |
|---|---|
| **Checkpoint File** | `qwen38-27b-hint8.rfrt` |
| **Exact File Size** | `34,968,129,504` bytes (`32.57 GiB` / `34.97 GB`) |
| **Container Format** | `RFRT v1` (`magic = "RFRT"`, `format_version = 1`, `arch_tag = "qwen38-hybrid-photon"`) |
| **Feature Flags** | `0xee` (`hint8=true`, `embed_f16=true`, `coarse=true`, `mtp=true`, `tied=false`, `vision=true`, `drafter=true`) |
| **Tensor Count** | `1,370` tensors (`496` `hint8_pc`, `333` embedded vision, `81` embedded `dflash2`) |
| **Full-File SHA-256** | `bab5368b222eb18493ca76883dc08254f18776f552bc8715e52e45cf122889a1` |
| **GPU Weights / Total GPU Alloc (`32K` ctx)** | `29,571.5 MiB` (`28.88 GiB`) / `31,757.1 MiB` (`31.01 GiB`) |
| **Recommended Hardware** | Apple Silicon Mac with `>= 48 GiB` unified memory (Apple M5 series recommended for NAX W8A8), `macOS 26.0+` |

### Architecture Summary

- **Backbone (`Qwen3.8-27B`):** `64` layers = `48` Gated DeltaNet (GDN) linear-attention layers + `16` full-attention layers, `hidden_size = 5,120`, `intermediate_size = 17,408`, `vocab_size = 248,320`, `max_position_embeddings = 262,144` (`256K`), `rope_theta = 10,000,000`, untied `lm_head`.
- **Embedded Vision Tower (`333` tensors, `922.3 MB`):** 27-layer ViT (`hidden_size = 1,152`, `intermediate_size = 4,304`, `num_heads = 16`, `head_dim = 72`, `out_hidden_size = 5,120`, interleaved 3D M-RoPE `mrope_section = [11, 11, 10]`).
- **Embedded `DFlash-2` Drafter (`81` tensors, `3.85 GB`):** 5-layer block-diffusion draft model from `z-lab/Qwen3.8-27B-DFlash2` (taps `[5, 19, 33, 47, 61]`, `selector_top_k = 16`, runtime `block_size = 16` + SuffixDecoding cascade).
- **Hybrid PHOTON Coarse Layers:** `[15, 19, 55, 59]` (`swa_window = 128`, `chunk = 16`, `prefix = 2`); defaults to lossless `.exact` recall (`kv_quant = i8`).

---

## 3. Quantization Method (`HINT8-PC`)

Every 2D backbone linear projection with `K % 256 == 0` (`496` tensors across all 64 layers) is converted directly from the official BF16 safetensors into Refract's canonical **`HINT8-PC`** format:

1. **Deterministic 256-Point Signed Hadamard Rotation:** Rows are rotated along `K` in 256-element blocks via `H_256 · D(seed)` (`seed = 0x52454652`), eliminating activation/weight channel outliers prior to symmetric quantization.
2. **Symmetric Per-Channel INT8:** Each rotated output row is quantized to signed `int8` (`[-127, 127]`) with a single FP32 per-channel scale (`amax / 127.0`), eliminating per-group dequantization overhead in Metal 4 inner loops.
3. **Native Metal 4 W8A8 NAX Execution:** Prefill (`M >= 64`) and speculative verification (`M = 2..16`) execute native `int8 × int8 → int32` NAX GEMMs with fused RMSNorm/SwiGLU FWHT-256 activation quantization; single-token decode executes fused FWHT-256 INT8 GEMV.
4. **High-Fidelity Companion Tensors:** `embed_tokens` is stored in `F16`; `lm_head` and MTP linears use per-row symmetric `int8` (`F32` scales); norms, GDN recurrent parameters, and biases remain in `F32`; embedded Vision and `DFlash-2` weights are stored in `F16` (with `DFlash-2` loaded to per-row `int8` NAX on Metal).

---

## 4. Verified Benchmarks (`Refract 0.5.9-experimental`, `llmprobe v0.6.21`, Apple M5 Max 128 GiB)

Head-to-head pure 8-bit comparison run on the same **Apple M5 Max (128 GiB UMA)** using official [**Qwen/Qwen3.8-27B**](https://huggingface.co/Qwen/Qwen3.8-27B) weights on both engines and the `llmprobe v0.6.21` `bench-only` suite (192-token forced decode via `ignore_eos + min_tokens`, `kv_quant = i8`, `--max-concurrency 8`, default `--recall-mode exact` lossless dense NAX attention):

- **Refract `0.5.9-experimental` `cascade`:** This exact checkpoint (`qwen38-27b-hint8.rfrt`, `HINT8-PC` + embedded `z-lab/Qwen3.8-27B-DFlash2` block-16 + SuffixDecoding, `29.27 GiB` GPU weights / `30.55 GiB` total GPU at `32K` ctx)
- **Refract `0.5.9-experimental` `mtp`:** Same checkpoint with `--draft-mode mtp` (continuous-batched Q4-G64 native MTP-N + KV-only MTP prefill + hardware indirect early-exit, `27.60 GiB` GPU weights / `28.57 GiB` total GPU at `32K` ctx)
- **Baseline (`mlx-serve 26.12.3`):** [**ddalcu/Qwen3.8-27B-MLX-Serve-8bit**](https://huggingface.co/ddalcu/Qwen3.8-27B-MLX-Serve-8bit) (8-bit Affine-G64 + MTP exact + DFlash-2 + PLD, `kv8`)

### Summary Showdown

| Benchmark Metric | Refract `cascade` (Greedy `t=0`) | Refract `mtp` (Greedy `t=0`) | Refract `mtp` (Creative `t=1.0, top_p=0.95`) | `mlx-serve 26.12.3` (Greedy) | Best Greedy Delta |
|---|---:|---:|---:|---:|---:|
| **Short-Prompt Decode (median)** | **`200.1 tok/s`** (`247.5` max) | `53.0 tok/s` (`55.7` sust) | `53.5 tok/s` (`58.4` max) | `88.8 tok/s` | **`2.25×` faster** (`cascade`) |
| **Short-Prompt TTFT (median)** | `158 ms` | **`156 ms`** (`133–156 ms`) | **`104 ms`** | `198 ms` | **`1.27×` faster** (`mtp`) |
| **Prefill (`10.4K` tok, median)** | **`1,474.4 tok/s`** | `1,471.4 tok/s` | `1,470.7 tok/s` | `1,205.5 tok/s` | **`+22.3%`** (`cascade`) |
| **Unseen Prefill (`~6.9K` tok, median)** | `1,581.7 tok/s` | **`1,588.0 tok/s`** | `1,579.9 tok/s` | `1,219.0 tok/s` | **`+30.3%`** (`mtp`) |
| **Speculative Decode — Predictable** | **`242.2 tok/s`** (`4.26×`) | `81.2 tok/s` (`2.36×`) | `76.3 tok/s` (`2.09×`) | `186.7 tok/s` (`3.21×`) | **`+29.7%`** (`cascade`) |
| **Speculative Decode — Novel** | `56.8 tok/s` | `34.4 tok/s` | `36.5 tok/s` | **`58.2 tok/s`** | `-2.4%` (`cascade`) |
| **Prefix Cache (`10.6K` tok) — Exact Warm TTFT** | **`3 ms`** (`2,398×`) | **`3 ms`** (`2,405×`) | **`3 ms`** (`2,406×`) | `101 ms` (`87.9×`) | **`33.7×` faster** |
| **Prefix Cache — Sibling / Next Turn TTFT** | **`126 ms`** / **`197 ms`** | **`124 ms`** / **`197 ms`** | **`125 ms`** / **`195 ms`** | `169 ms` / `361 ms` | **`1.36×`** / **`1.83×` faster** |
| **Context `16.3K` Decode** | `57.3 tok/s` | `44.5 tok/s` | `41.2 tok/s` | **`66.9 tok/s`** | `-14.3%` |

### Concurrent Batching Sweep

| Streams | Refract `cascade` Greedy Agg (Dec Sum) | Refract `mtp` Greedy Agg (Dec Sum) | Refract `mtp` Creative Agg (Dec Sum) | `mlx-serve 26.12.3` Greedy Agg (Dec Sum) | Best Greedy Gain |
|---:|---:|---:|---:|---:|---:|
| `2` | **`144.7 tok/s`** (`200.6`) | `87.5 tok/s` (`102.7`) | `92.8 tok/s` (`109.3`) | `54.1 tok/s` (`73.2`) | **`2.67×`** (`cascade`) / **`1.62×`** (`mtp`) |
| `4` | **`200.0 tok/s`** (`284.9`) | `150.5 tok/s` (`191.9`) | `148.3 tok/s` (`198.1`) | `95.6 tok/s` (`125.0`) | **`2.09×`** (`cascade`) / **`1.57×`** (`mtp`) |
| `6` | **`235.5 tok/s`** (`337.9`) | `187.4 tok/s` (`245.2`) | `174.7 tok/s` (`240.1`) | `75.4 tok/s` (`91.7`) | **`3.12×`** (`cascade`) / **`2.49×`** (`mtp`) |
| `8` | **`273.6 tok/s`** (`412.9`) | `194.0 tok/s` (`250.1`) | `181.3 tok/s` (`246.8`) | `87.4 tok/s` (`110.4`) | **`3.13×`** (`cascade`) / **`2.22×`** (`mtp`) |

### Context Scaling Prefill (`512` → `16,384` Input Tokens)

| Input Context | Refract `cascade` Prefill (TTFT) | Refract `mtp` Prefill (TTFT) | `mlx-serve 26.12.3` Prefill (TTFT) | Prefill Gain |
|---:|---:|---:|---:|---:|
| `~512` tok | **`1,611 tok/s`** (`319 ms`) | `1,594 tok/s` (`323 ms`) | `1,060 tok/s` (`484 ms`) | **`1.52×`** |
| `~4.2K` tok | **`1,653 tok/s`** (`2.6 s`) | `1,649 tok/s` (`2.6 s`) | `1,255 tok/s` (`3.4 s`) | **`1.32×`** |
| `~8.2K` tok | **`1,529 tok/s`** (`5.4 s`) | `1,528 tok/s` (`5.4 s`) | `1,181 tok/s` (`7.0 s`) | **`1.29×`** |
| `~16.3K` tok | **`1,299 tok/s`** (`12.5 s`) | `1,295 tok/s` (`12.6 s`) | `1,138 tok/s` (`14.3 s`) | **`1.14×`** |

---

## 5. Quickstart Usage

### 1. Install or Build Refract (`macOS 26.0+ arm64`, Metal 4)

```sh
# Install pre-built Apple Silicon binary via Homebrew
brew install CerebralCoding/tap/refract

# Or build from source (requires Zig 0.17.1 + Xcode Metal Toolchain)
git clone https://github.com/CerebralCoding/refract.git
cd refract
zig build -Doptimize=ReleaseFast
```

### 2. Download This Checkpoint

```sh
hf download CerebralCoding/Qwen3.8-27B-Refract-HINT8 --local-dir ./qwen38-27b-hint8
```

### 3. OpenAI-Compatible Local Server (`refract serve`)

```sh
# Default: embedded DFlash-2 + SuffixDecoding cascade
refract serve \
  --model ./qwen38-27b-hint8/qwen38-27b-hint8.rfrt \
  --tokenizer ./qwen38-27b-hint8/tokenizer.json \
  --chat-template ./qwen38-27b-hint8/chat_template.jinja \
  --max-concurrency 8 --kv-quant i8 --draft-mode cascade \
  --host 127.0.0.1 --port 8080

# Opt-in: continuous-batched Q4-G64 native MTP-N (lower VRAM: 28.57 GiB total GPU)
refract serve \
  --model ./qwen38-27b-hint8/qwen38-27b-hint8.rfrt \
  --tokenizer ./qwen38-27b-hint8/tokenizer.json \
  --chat-template ./qwen38-27b-hint8/chat_template.jinja \
  --max-concurrency 8 --kv-quant i8 --draft-mode mtp \
  --host 127.0.0.1 --port 8080
```

Query with any OpenAI-compatible client (`POST http://127.0.0.1:8080/v1/chat/completions`, including streaming SSE, `<think>` reasoning separation, `reasoning_effort`, tool calling, JSON Schema structured outputs, and base64 `image_url` multimodal inputs).

### 4. Standalone CLI Generation (`refract generate-qwen38`)

```sh
# Text generation with embedded DFlash-2 + SuffixDecoding cascade
./zig-out/bin/refract generate-qwen38 \
  --model ./qwen38-27b-hint8/qwen38-27b-hint8.rfrt \
  --tokenizer ./qwen38-27b-hint8/tokenizer.json \
  --prompt "Write a lock-free ring buffer in Zig:" \
  --draft-mode cascade --max-tokens 256 --stats

# Multimodal image input
./zig-out/bin/refract generate-qwen38 \
  --model ./qwen38-27b-hint8/qwen38-27b-hint8.rfrt \
  --tokenizer ./qwen38-27b-hint8/tokenizer.json \
  --image ./example.png \
  --prompt "Describe this image concisely." \
  --draft-mode cascade --max-tokens 256 --stats
```

---

## 6. Limitations

- **Experimental Pre-Release Format:** `RFRT v1` (`qwen38-hybrid-photon`) is pre-`1.0` and may evolve in future Refract releases.
- **Platform Scope:** Requires Apple Silicon running `macOS 26.0+` with Metal 4; peak `W8A8` NAX throughput requires Apple M5 (`MTLGPUFamilyApple10`) or newer, while earlier Apple Silicon Macs use the Metal 4 non-NAX path.
- **Memory Footprint:** Requires `>= 48 GiB` unified memory (`~31.0 GiB` total GPU residency at `32K` context with `kv_quant=i8`).
- **Speculative Regime:** `DFlash-2` + SuffixDecoding cascade yields peak speedups (`240–250 tok/s`, `4.4×`) on structured, code, and predictable continuations; on high-entropy novel prose, draft acceptance is lower (`56.1 tok/s` measured). Pass `--draft-mode none` to disable speculative drafting.

---

## 7. License, Attribution & Support

All components bundled in this checkpoint are licensed under the **Apache License, Version 2.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)):

- **Base Model & Tokenizer Files:** [**Qwen/Qwen3.8-27B**](https://huggingface.co/Qwen/Qwen3.8-27B) by Qwen / Alibaba Cloud (Apache License 2.0).
- **Embedded DFlash-2 Speculative Drafter:** [**z-lab/Qwen3.8-27B-DFlash2**](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) (Apache License 2.0).
- **HINT8 Format Inspiration:** Original **HINT8** (Hadamard-rotated INT8 W8A8 NAX) quantization format pioneered by **David Tai (`@davidtai`)** in [**davidtai/turbonax**](https://github.com/davidtai/turbonax) (MIT / Apache License 2.0).
- **Refract Engine & `RFRT v1` `HINT8-PC` Conversion:** [**CerebralCoding/refract**](https://github.com/CerebralCoding/refract) (`Copyright 2026 Sebastian Christiansen`, Apache License 2.0).

If you find Refract and these open pure 8-bit Apple Silicon checkpoints useful, consider supporting independent development via [GitHub Sponsors](https://github.com/sponsors/CerebralCoding).
