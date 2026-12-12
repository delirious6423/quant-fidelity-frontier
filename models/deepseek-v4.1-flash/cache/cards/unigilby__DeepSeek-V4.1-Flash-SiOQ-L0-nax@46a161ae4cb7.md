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
  - metal4
  - nax
  - m5-ultra
  - deepseek
  - moe
  - vision
---

# DeepSeek-V4.1-Flash-SiOQ-L0-nax

Lossless **`SIOQ0001`** v0.9.0 (`L0`, `19` shards, **`0` `.safetensors` files**, `layout_abi=1 (nax)`) container repack of [`deepseek-ai/DeepSeek-V4.1-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) for **Apple M5 Ultra (512 GB, Metal 4.1 NAX tensor units)**, served by [`gilby/TensorFold`](https://github.com/gilby/TensorFold/tree/sioq) (`tensorfold-dsv41`).

Paired with native **Metal 4.1 NAX** (`mpp::tensor_ops`) kernels, batched 2-tier FlatEngram NVMe tables ([`unigilby/DeepSeek-V4.1-Flash-1017-engram`](https://huggingface.co/unigilby/DeepSeek-V4.1-Flash-1017-engram)), **Arbitrary Longest-Common-Prefix (LCP) KV Slicing** (`memcmp == 0`), and optional concurrent BF16 runtime LoRA ([`unigilby/DeepSeek-V4.1-Flash-UNCENSORED-lora`](https://huggingface.co/unigilby/DeepSeek-V4.1-Flash-UNCENSORED-lora)), this lossless container loads in **`6.09 s`** and hits **`107.77 / 80.36 tok/s`** greedy (`97.75 / 65.04 tok/s` at `T=1.0`, **`117.10 tok/s`** at `c=4`, **`1,529.0 tok/s`** `pp16K` prefill) with **`0`-byte exact parity** vs base-only serving.

**SiOQ** *(Silicon-Optimized Quantization)* is a zero-copy mmap weight format and mixed-precision packaging/kernel stack designed to maximize memory-bandwidth efficiency and numerical fidelity per silicon ISA generation.

## Overview & Quantization Recipe

| Property | Value |
|---|---|
| **Base Model** | [`deepseek-ai/DeepSeek-V4.1-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) (rev `2cba9e42aa026125f3ed06c6d98c1db82f7ca027`; official `FP8` UE8M0 + `MXFP4` experts, `0` bits lost) |
| **Hardware Target** | Apple M5 Ultra (512 GB unified memory, Metal 4.1 NAX) |
| **Container Format** | **19 page-aligned (`16 KiB`) `SIOQ0001` v0.9.0 shards** (`model-00000..00018.sioq`, **`286.41 GiB` / `307.53 GB`** `.sioq` weights, **`0` `.safetensors` files**, `layout_abi=1 (nax)`) |
| **Pack Identity** | `weights_sha256=6fdb95543d1d4bee5acfc98f4811bc030c3837fcc7baceedd81214439db8a309` |
| **M5 Ultra NAX Runtime** | Zero-copy `16 KiB`-aligned mmap (`293,695 MiB` mapped, `6.09 s` cold load), Metal 4.1 NAX (`mpp::tensor_ops`) kernels, **Arbitrary LCP KV Prefix Slicing** (`memcmp == 0`), batched 2-tier FlatEngram NVMe cache, concurrent per-request BF16 LoRA |
| **Companion NVMe Engram Tables** | [`unigilby/DeepSeek-V4.1-Flash-1017-engram`](https://huggingface.co/unigilby/DeepSeek-V4.1-Flash-1017-engram) (`188.834 GiB`, lossless row-interleaved NVMe tables; or regenerate locally via `zig build dsv41-engram-pack`) |
| **Optional Concurrent LoRA** | [`unigilby/DeepSeek-V4.1-Flash-UNCENSORED-lora`](https://huggingface.co/unigilby/DeepSeek-V4.1-Flash-UNCENSORED-lora) (`17.1 MiB` rank-8 BF16 adapter served concurrently on a second model alias with `8,748 KiB` GPU overhead) |
| **Companion Speculative Drafter** | Built-in **DSpark** inside this checkpoint (`TF_DSV41_DRAFT_TEMP_SCALE=0.8`); no separate drafter download required |

---

## Verified Performance & Quality

Measured on **Apple M5 Ultra (512 GB, Metal 4.1 NAX)** with `tensorfold-dsv41` (built-in DSpark, companion NVMe Engram, and concurrent `DeepSeek-V4.1-Flash-UNCENSORED-lora` loaded):

| Metric | Verified Result | Notes / Protocol |
|---|---:|---|
| **`T=1.0` Decode `c=1` (Code / Chat)** | **`97.75 / 65.04 tok/s`** | Built-in `DSpark` (`β=0.8`, 3-seed average) |
| **Greedy `T=0` Decode `c=1` (DSpark, Code / Chat)** | **`107.77 / 80.36 tok/s`** | **`0`-byte exact parity** vs base-only (`108.04 / 80.63 tok/s`) |
| **Concurrent `c=4` Aggregate (`T=0` / `T=1.0`)** | **`117.10 / 114.20 tok/s`** | 4 concurrent streams (`Mixed Base+LoRA c=4`: **`112.10 tok/s`**) |
| **Concurrent LoRA `T=0` Decode (Code / Chat)** | **`110.98 / 68.59 tok/s`** | Simultaneous `deepseek-v4.1-flash-uncensored` alias (`8,748 KiB` GPU overhead) |
| **Cold Prefill (`pp4K / pp16K`)** | **`1,252.0 / 1,529.0 tok/s`** | `4,404` tok (`3.52 s`) / `17,688` tok (`11.57 s`) |
| **Cold Model Load** | **`6.09 s`** | `287.1 GiB` wired (`293,695 MiB` zero-copy `SIOQ0001` mmap) |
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

### 2. Serve with Verified Production Flags (M5 Ultra Metal 4.1 NAX)

```bash
TENSORFOLD_NO_LIVE=1 \
TENSORFOLD_PREFILL_ORDER=srpt \
TF_EXPERIMENTAL=deepseek \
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
./zig-out/bin/tensorfold-dsv41 serve ./models/DeepSeek-V4.1-Flash-SiOQ-L0-nax \
  --name deepseek-v4.1-flash \
  --host 0.0.0.0 --port 8080 \
  --parallel 4 --context 1048576 \
  --prompt-cache-gib 8 \
  --vision-max-images 16 --vision \
  --no-update-check
```

---

## Integrity Verification

```bash
cd ./models/DeepSeek-V4.1-Flash-SiOQ-L0-nax
shasum -a 256 -c SHA256SUMS    # macOS
```

---

## License & Attribution

- **Model Weights:** MIT License (repackaged losslessly from [`deepseek-ai/DeepSeek-V4.1-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash); canonical `LICENSE` included in this repository).
- **SiOQ Container Specification & Tooling:** [`gilby/sioq`](https://github.com/gilby/sioq) (v0.9).
- **Inference Engine:** [`gilby/TensorFold`](https://github.com/gilby/TensorFold/tree/sioq) (`sioq` branch).
