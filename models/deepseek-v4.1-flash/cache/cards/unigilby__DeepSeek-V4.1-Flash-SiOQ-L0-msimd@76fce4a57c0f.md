---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash
base_model_revision: 2cba9e42aa026125f3ed06c6d98c1db82f7ca027
base_model_relation: quantized
library_name: tensorfold
pipeline_tag: image-text-to-text
tags:
  - sioq
  - tensorfold
  - apple-silicon
  - metal
  - m3-ultra
  - msimd
  - deepseek
  - moe
  - vision
---

# DeepSeek-V4.1-Flash-SiOQ-L0-msimd

Lossless **`SIOQ0001`** v0.9.0 (`L0`, `19` shards, **`0` `.safetensors` files**, `layout_abi=msimd`) container repack of [`deepseek-ai/DeepSeek-V4.1-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) for **Apple M3 Ultra (512 GB, Metal 3.2 SIMD, zero NAX)**, served by [`gilby/TensorFold`](https://github.com/gilby/TensorFold/tree/sioq) (`tensorfold-dsv41`).

Paired with the `R9–R13B` M3 Ultra kernel stack (`TF_DSV41_M3_OPT=1`), batched 2-tier FlatEngram NVMe tables ([`unigilby/DeepSeek-V4.1-Flash-1017-engram`](https://huggingface.co/unigilby/DeepSeek-V4.1-Flash-1017-engram)), **Arbitrary Longest-Common-Prefix (LCP) KV Slicing** (`memcmp == 0`), and optional concurrent BF16 runtime LoRA ([`unigilby/DeepSeek-V4.1-Flash-UNCENSORED-lora`](https://huggingface.co/unigilby/DeepSeek-V4.1-Flash-UNCENSORED-lora)), this lossless container loads in **`6.12 s`** and hits **`74.90 / 56.39 tok/s`** greedy (`69.52 / 45.43 tok/s` at `T=1.0`, **`84.89 tok/s`** at `c=4`, **`880.1 tok/s`** `pp16K` prefill) with **`0`-byte exact parity** vs unoptimized upstream serving.

**SiOQ** *(Silicon-Optimized Quantization)* is a zero-copy mmap weight format and mixed-precision packaging/kernel stack designed to maximize memory-bandwidth efficiency and numerical fidelity per silicon ISA generation.

## Overview & Quantization Recipe

| Property | Value |
|---|---|
| **Base Model** | [`deepseek-ai/DeepSeek-V4.1-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) (rev `2cba9e42aa026125f3ed06c6d98c1db82f7ca027`; official `FP8` UE8M0 + `MXFP4` experts, `0` bits lost) |
| **Hardware Target** | Apple M3 Ultra (512 GB unified memory, Metal 3.2 SIMD, zero NAX) |
| **Container Format** | **19 page-aligned (`16 KiB`) `SIOQ0001` v0.9.0 shards** (`model-00000..00018.sioq`, **`286.41 GiB` / `307.53 GB`** `.sioq` weights, **`0` `.safetensors` files**, `layout_abi=2 (msimd)`) |
| **Pack Identity** | `weights_sha256=6fdb95543d1d4bee5acfc98f4811bc030c3837fcc7baceedd81214439db8a309` |
| **M3 Ultra Runtime (`R9–R13B`)** | Zero-copy `16 KiB`-aligned mmap (`293,695 MiB` mapped, `6.12 s` cold load), `TF_DSV41_M3_OPT=1` Metal 3.2 SIMD kernels, **Arbitrary LCP KV Prefix Slicing** (`ALL_LCP_MEMCMP_ZERO=True`), batched 2-tier FlatEngram cache (`hot 16K + LRU 4M + F_NOCACHE 32-thread NVMe`), concurrent per-request BF16 LoRA |
| **Companion NVMe Engram Tables** | [`unigilby/DeepSeek-V4.1-Flash-1017-engram`](https://huggingface.co/unigilby/DeepSeek-V4.1-Flash-1017-engram) (`188.834 GiB`, lossless row-interleaved NVMe tables; or regenerate locally via `zig build dsv41-engram-pack`) |
| **Optional Concurrent LoRA** | [`unigilby/DeepSeek-V4.1-Flash-UNCENSORED-lora`](https://huggingface.co/unigilby/DeepSeek-V4.1-Flash-UNCENSORED-lora) (`17.1 MiB` rank-8 BF16 adapter served concurrently on a second model alias with zero extra base-weight memory) |
| **Companion Speculative Drafter** | Built-in **DSpark** inside this checkpoint (`TF_DSV41_DRAFT_TEMP_SCALE=0.8`); no separate drafter download required |

---

## Verified Performance & Quality

Measured on **Apple M3 Ultra (512 GB, Metal 3.2 SIMD, zero NAX)** with `tensorfold-dsv41` (`TF_DSV41_M3_OPT=1`, built-in DSpark, companion NVMe Engram, and concurrent `DeepSeek-V4.1-Flash-UNCENSORED-lora` loaded):

| Metric | Verified Result | Notes / Protocol |
|---|---:|---|
| **`T=1.0` Decode `c=1` (Code / Chat)** | **`69.52 / 45.43 tok/s`** | Built-in `DSpark` (`β=0.8`, `TF_DSV41_M3_OPT=1`) |
| **Greedy `T=0` Decode `c=1` (DSpark, Code / Chat)** | **`74.90 / 56.39 tok/s`** | **`0`-byte exact parity** vs stock (`TF_DSV41_M3_OPT=0`: `73.32 / 55.93 tok/s`) |
| **Concurrent `c=4` Aggregate (`T=0` / `T=1.0`)** | **`84.89 / 78.72 tok/s`** | 4 concurrent streams (`Mixed Base+LoRA c=4`: **`76.95 tok/s`**) |
| **Concurrent LoRA `T=0` Decode (Code / Chat)** | **`80.73 / 48.49 tok/s`** | Simultaneous `deepseek-v4.1-flash-uncensored` alias (`8.55 MiB` GPU overhead) |
| **Cold Prefill (`pp4K / pp16K`)** | **`702.2 / 880.1 tok/s`** | `4,404` tok (`6.27 s`) / `17,688` tok (`20.10 s`) |
| **Cold Model Load** | **`6.12 s`** | `287.1 GiB` wired (`293,695 MiB` zero-copy `SIOQ0001` mmap) |
| **Arbitrary LCP KV Prefix Slicing** | **`98.8%–99.8%` hit (`2.4×–3.4×` TTFT)** | **`memcmp == 0`** bit-identical across subagent shared system prompt (`1648/1668`), mid-conversation edit (`2296/2316`), and tail edit (`2314/2319`) |
| **`228`-Item `quality_suite.py` (`digest=cb6d38c977a7`)** | **`213 / 228 (93.4%)`** | `L0` lossless repack (`gsm8k 96/100`, `mmlu 89/100`, `instructions 20/20`, `long_context 8/8`, Vision PASS) |
| **KL Divergence & Top-1 Agreement vs Upstream** | **`0.0000` / `100.0%`** | Exact lossless `L0` container repack (`0` bits modified) |

---

## Quick Start (Exact Reproducible Serve Command)

### 1. Build `tensorfold-dsv41` from `gilby/TensorFold` (`sioq` branch)

```bash
# Requires Zig 0.17.0 (see .zig-version)
git clone -b sioq https://github.com/gilby/TensorFold.git
cd TensorFold
zig build dsv41-metal-serve -Doptimize=ReleaseFast
# (Add -Doffline-metallib=false if Xcode's optional MetalToolchain component is not installed.)
```

### 2. Download Checkpoint, Engram Tables, and Optional LoRA

```bash
hf download unigilby/DeepSeek-V4.1-Flash-SiOQ-L0-msimd \
  --local-dir ./models/DeepSeek-V4.1-Flash-SiOQ-L0-msimd
hf download unigilby/DeepSeek-V4.1-Flash-1017-engram \
  --local-dir ./models/DeepSeek-V4.1-Flash-1017-engram
# Optional concurrent uncensored LoRA (17 MiB):
hf download unigilby/DeepSeek-V4.1-Flash-UNCENSORED-lora \
  --local-dir ./models/DeepSeek-V4.1-Flash-UNCENSORED-lora
```

### 3. Serve with Verified Production Flags

```bash
TENSORFOLD_NO_LIVE=1 \
TENSORFOLD_PREFILL_ORDER=srpt \
TF_EXPERIMENTAL=deepseek \
TF_DSV41_M3_OPT=1 \
TF_DSV41_ASSETS=./models/DeepSeek-V4.1-Flash-1017-engram \
TF_DSV41_ENGRAM_DIR=./models/DeepSeek-V4.1-Flash-1017-engram \
TF_DSV41_ENGRAM_CACHE=4194304 \
TF_DSV41_CALIB=measure \
TF_DSV41_DRAFT_TEMP_SCALE=0.8 \
TF_DSV41_LOOKUP_PLAN=1 \
TF_DSV41_PREFILL_PIECES=1 \
TF_DSV41_SAMPLED_CAL=1 \
TF_DSV41_LORA_DIR=./models/DeepSeek-V4.1-Flash-UNCENSORED-lora \
TF_DSV41_LORA_SCALE=1.0 \
TF_DSV41_LORA_ALIAS=deepseek-v4.1-flash-uncensored \
./zig-out/bin/tensorfold-dsv41 serve ./models/DeepSeek-V4.1-Flash-SiOQ-L0-msimd \
  --name deepseek-v4.1-flash \
  --host 0.0.0.0 --port 8080 \
  --parallel 4 --context 1048576 \
  --prompt-cache-gib 8 \
  --vision-max-images 16 --vision \
  --no-update-check
```

---

## Integrity Verification

All weight shards, index, configs, tokenizer, encoding scripts, and `LICENSE` are covered by deterministic `SHA256SUMS` (`README.md` and `SHA256SUMS` excluded by design):

```bash
cd ./models/DeepSeek-V4.1-Flash-SiOQ-L0-msimd
shasum -a 256 -c SHA256SUMS    # macOS
# sha256sum -c SHA256SUMS      # Linux
```

Key verified SiOQ header & SHA-256 receipts (`36` hashed files):
- **Pack `weights_sha256` (all 19 shards):** `6fdb95543d1d4bee5acfc98f4811bc030c3837fcc7baceedd81214439db8a309`
- **`model-00000.sioq`:** `9f391f78ac9752263928c8ba2c839fda96e4d75ea0d9547708fc1adf10e2e513`
- **`model-00018.sioq`:** `988370c078206dbf51ccd60ba7a803d7efa8cdb70af1c0278f2e9c33ae199c48`
- **`model.sioq.index.json`:** `565a03b7fed8def0c5e2584b5f3da372ea0a88deb2103a62b843361bceea40a3`
- **`config.json`:** `8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879`
- **`LICENSE`:** `f2c6c602815669d292889e5be8c802f2ed950653b77999b1584e8e6aed25d040`

---

## License & Attribution

- **Model Weights:** MIT License (inherited from [`deepseek-ai/DeepSeek-V4.1-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash); canonical `LICENSE` included in this repository).
- **SiOQ Format & Kernels:** [SiOQ](https://github.com/gilby/sioq) (MIT License) & [`gilby/TensorFold`](https://github.com/gilby/TensorFold/tree/sioq).
