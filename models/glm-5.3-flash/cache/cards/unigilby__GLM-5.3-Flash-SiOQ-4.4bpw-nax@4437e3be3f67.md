---
license: mit
base_model: zai-org/GLM-5.3-Flash
base_model_revision: 46a050bec13002ad29ee795c16e61cf4fa3c4a9c
base_model_relation: quantized
library_name: tensorfold
pipeline_tag: image-text-to-text
tags:
  - sioq
  - tensorfold
  - apple-silicon
  - metal
  - nax
  - m5-ultra
  - glm5
  - moe
  - mixed-precision
  - vision
---

# GLM-5.3-Flash-SiOQ-4.4bpw-nax

Pure **`SIOQ0001`** v0.9.0 (`12` shards, **`0` `.safetensors` files**, `layout_abi=nax`) unified zero-drain Hadamard INT (`HI4_ROW_U4` 288-MoE + `HI8_ROW+ROT_HWIDE` 529 dense/`lm_head` + intact unrotated `INT8` `embed`/`kv_b_proj`) release of [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) stream-quantized directly from true BF16 for **Apple M5 Ultra (256 GB)** (Metal 4.1 NAX), served by [`gilby/TensorFold`](https://github.com/gilby/TensorFold/tree/sioq) with `.sioq-kv` async NVMe prefix caching.

*(Supersedes `unigilby/GLM-5.3-Flash-SiOQ-4.5bpw-nax`, which permanently redirects here: **`-4.45 GiB`** smaller on disk (`164.07 GiB` vs `168.52 GiB`), **`+4.2%`** faster greedy code decode at `101.8 tok/s`, and **`+5.4%`** faster cold prefill at `2,298 tok/s`.)*

**SiOQ** *(Silicon-Optimized Quantization)* is a zero-copy mmap weight format and mixed-precision packaging/kernel stack designed to maximize memory-bandwidth efficiency and numerical fidelity per silicon ISA generation.

## Overview & Quantization Recipe

| Property | Value |
|---|---|
| **Base Model** | [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) (rev `46a050bec13002ad29ee795c16e61cf4fa3c4a9c`; stream-quantized directly from true unquantized BF16) |
| **Hardware Target** | Apple M5 Ultra (256 GB unified memory, Metal 4.1 NAX) |
| **Container Format** | **12 page-aligned (`16 KiB`) `SIOQ0001` v0.9.0 shards** (`model-00000..00011.sioq`, **`164.07 GiB`** `.sioq` weights, `1,747` tensors, **`0` `.safetensors` files**) |
| **Effective Precision** | **`4.386 bpw`** across `321.323B` total model parameters (`4.3856 bpw` payload / `4.3860 bpw` on disk → canonical slug `4.4bpw`) |
| **Weight Precision Recipe** | SiOQ v0.9 zero-drain **`HI4_ROW_U4`** on 288 routed MoE expert tensors + **`HI8_ROW+ROT_HWIDE`** on 529 dense/KDA/shared-expert/`lm_head` tensors (`rot_seed_right=0x510c000800000001`) + intact unrotated **`INT8`** `embed_tokens` & MLA `kv_b_proj` + lossless `BF16` vision weights |
| **SiOQ v0.9 Runtime Features** | `.sioq-kv` async NVMe prefix cache (`TF_SIOQ_KV_DIR`, 8-stripe GCD `pread`), `Q4` draft head (`TF_GLM_DFLASH_HEAD_Q4=1`), script-range draft vocabulary (`TF_GLM_DRAFT_SCRIPT_VOCAB=1`), copy-share (`TF_GLM_COPY_SHARE=1`), correlated keyed Gumbel speculative sampling (`TF_GLM_DRAFT_NOISE=1.0`, `TF_GLM_DRAFT_BETA=1.0`) |
| **Companion Speculative Drafter** | Unmodified upstream **[`incoai/GLM-5.3-Flash-DFlash2`](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2)** (rev `6cc6c481eee930a5139619ed919f78726371adbc`, Apache-2.0, `2.182 GiB` BF16), runtime-quantized via `--drafter-bits 4`. Download directly from upstream! |

---

## Verified Performance & Quality

Measured on **Apple M5 Ultra (256 GB, Metal 4.1 NAX)** with `--parallel 3 --context 1048576` and unmodified upstream `incoai/GLM-5.3-Flash-DFlash2` (`--drafter-bits 4`):

| Metric | Verified Result | Notes / Protocol |
|---|---:|---|
| **`T=1.0` Decode `c=1` (Code / Chat)** | **`88.23 / 78.30 tok/s`** | Cold `T=1.0`, `top_p=0.95`, correlated keyed Gumbel `β=1.0` (peak `91.57 / 83.14 tok/s`) |
| **Greedy `T=0` Decode `c=1` (Spec-On DFlash2, Code / Chat)** | **`101.80 / 78.27 tok/s`** | **`+4.2%`** code over v0.8 (`97.65 tok/s`); `ARITH`: **`124.16 tok/s`** |
| **Greedy `T=0` Concurrent `c=3`** | **`103.60 tok/s`** | 3 concurrent streams (`7.41 s` wall) |
| **Cold Prefill (`pp4.5K`)** | **`2,298.0 tok/s`** | **`+5.4%`** over v0.8 (`2,180.0 tok/s`) via SiOQ v0.9 zero-drain `HI4/HI8` NAX prefill |
| **Disk Footprint** | **`164.07 GiB`** | **`-4.45 GiB`** smaller than v0.8 `4.5bpw` (`168.52 GiB`) |
| **`228`-Item `quality_suite.py` (`digest=cb6d38c977a7`)** | **`204 / 228 (89.5%)`** | `T=0`, `thinking=off` (`168.5 s` wall, `0` unscored) |
| — `gsm8k` / `mmlu` / `instructions` / `long_context` | **`96/100` / `81/100` / `19/20` / `8/8`** | `100%` on long-context (`8/8`) |

---

## Quick Start (Exact Reproducible Serve Command)

### 1. Build `gilby/TensorFold` (`sioq` branch) for Apple Silicon Metal

```bash
# Requires Zig 0.17.0 (see .zig-version)
git clone -b sioq https://github.com/gilby/TensorFold.git
cd TensorFold
zig build native -Doptimize=ReleaseFast -Doffline-metallib=false
# (Omit -Doffline-metallib=false if Xcode's optional MetalToolchain component is installed.)
```

### 2. Download Checkpoint & Unmodified Upstream Drafter

```bash
hf download unigilby/GLM-5.3-Flash-SiOQ-4.4bpw-nax \
  --local-dir ./models/GLM-5.3-Flash-SiOQ-4.4bpw-nax
hf download incoai/GLM-5.3-Flash-DFlash2 \
  --local-dir ./models/GLM-5.3-Flash-DFlash2
```

### 3. Serve with Verified Production Flags

```bash
GLM_LOAD_LIMIT_GB=240 \
TF_GLM_COPY_SHARE=1 \
TF_GLM_DFLASH_HEAD_Q4=1 \
TF_GLM_DRAFT_BETA=1.0 \
TF_GLM_DRAFT_NOISE=1.0 \
TF_GLM_DRAFT_SCRIPT_VOCAB=1 \
TF_SIOQ_KV_DIR=~/.cache/sioq-kv-glm \
TF_SIOQ_KV_MAX_GIB=8 \
./zig-out/native/bin/tensorfold-native serve ./models/GLM-5.3-Flash-SiOQ-4.4bpw-nax \
  --host 0.0.0.0 --port 8080 \
  --name GLM-5.3-Flash-SiOQ-4.4bpw-nax \
  --parallel 3 --context 1048576 \
  --drafter ./models/GLM-5.3-Flash-DFlash2 --drafter-bits 4 \
  --no-update-check
```

---

## Integrity Verification

All weight shards, index, configs, tokenizer, and `LICENSE` are covered by deterministic `SHA256SUMS` (`README.md` and `SHA256SUMS` excluded by design), and every `.sioq` shard carries embedded `CRC32C` header checksums and `weights_sha256` identity:

```bash
cd ./models/GLM-5.3-Flash-SiOQ-4.4bpw-nax
shasum -a 256 -c SHA256SUMS    # macOS
# sha256sum -c SHA256SUMS      # Linux
```

Key verified SiOQ header & SHA-256 receipts (`20` hashed files):
- **Pack `weights_sha256` (all 12 shards):** `bd4f13174c7cf7c19ae0053e096dcf7b6345c2015991a5013b8b57646fe3fb07`
- **`model-00000.sioq`:** `53974361c1f883c4bcd99142aeae8b3839dedb382400e502dd31674cf487b6a1`
- **`model-00011.sioq`:** `9ba1daaadf3180ea105d83895c8d6ee07d5042a6357281b7d15a4bd88ccd7dfd`
- **`model.sioq.index.json`:** `abaef2a1888d5a65a1652afbe948ba26136084e67c955791aeb8ffdefc602fb2`
- **`config.json`:** `33e63ec7fe607658be712bd6dd3c16c6549960d8e7f0483d34b939881b55f943`
- **`LICENSE`:** `30b85b6b9659f2e78aa259f8faf5d920a68dee7c9ced3fa6dba1f19f2bc4fca1`

---

## License & Attribution

- **Model Weights:** MIT License (inherited from [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash), Copyright (c) 2026 Z.AI Co., Ltd; canonical `LICENSE` included in this repository).
- **SiOQ Format & Kernels:** [SiOQ](https://github.com/gilby/sioq) (MIT License) & [`gilby/TensorFold`](https://github.com/gilby/TensorFold/tree/sioq).
