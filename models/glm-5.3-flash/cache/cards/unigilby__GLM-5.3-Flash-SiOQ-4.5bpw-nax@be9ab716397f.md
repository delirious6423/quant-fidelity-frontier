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

# GLM-5.3-Flash-SiOQ-4.5bpw-nax

Pure **`SIOQ0001`** v0.8.0 (`12` shards, **`0` `.safetensors` files**, `layout_abi=APPLE_NAX`) Hadamard direct-to-INT8 (`HINT4` 288-MoE + `HINT8` 529 dense/`lm_head` + intact unrotated `INT8` `embed`/`kv_b_proj`) release of [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) stream-quantized directly from true BF16 for **Apple M5 Ultra (256 GB)** (Metal 4.1 NAX), served by [`gilby/TensorFold`](https://github.com/gilby/TensorFold) with `.sioq-kv` async NVMe prefix caching.

**SiOQ** *(Silicon-Optimized Quantization)* is a zero-copy mmap weight format and mixed-precision packaging/kernel stack designed to maximize memory-bandwidth efficiency and numerical fidelity per silicon ISA generation.

## Overview & Quantization Recipe

| Property | Value |
|---|---|
| **Base Model** | [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) (rev `46a050bec13002ad29ee795c16e61cf4fa3c4a9c`; stream-quantized directly from true unquantized BF16) |
| **Hardware Target** | Apple M5 Ultra (256 GB unified memory, Metal 4.1 NAX) |
| **Container Format** | **12 page-aligned (`16 KiB`) `SIOQ0001` v0.8.0 shards** (`model-00000..00011.sioq`, **`168.52 GiB`** `.sioq` weights, `1,747` tensors, `20` hashed files, **`0` `.safetensors` files**) |
| **Effective Precision** | **`4.505 bpw`** across `321.323B` total model parameters (`4.5049 bpw` payload / `4.5051 bpw` on disk → canonical slug `4.5bpw`) |
| **Weight Precision Recipe** | Hadamard direct-to-INT8 **`HINT4`** on 288 routed MoE expert tensors + **`HINT8`** on 529 dense/KDA/shared-expert/`lm_head` tensors (`rot_seed_right=0x510c000800000001`) + intact unrotated **`INT8`** `embed_tokens` & MLA `kv_b_proj` + lossless `BF16` vision weights |
| **Cold Load & Wired Footprint** | **`31.5 s`** cold load (**`28.0 s`** zero-copy mmap); **`191.8 GiB`** wired GPU RAM (**`-3.6 GiB`** smaller than prior affine pack; `1M` context `--context 1048576 --parallel 3`) |
| **SiOQ v0.8 Runtime Features** | `.sioq-kv` async NVMe prefix cache (`TF_SIOQ_KV_DIR`, 8-stripe GCD `pread`), `Q4` draft head (`TF_GLM_DFLASH_HEAD_Q4=1`), script-range draft vocabulary (`TF_GLM_DRAFT_SCRIPT_VOCAB=1`), copy-share (`TF_GLM_COPY_SHARE=1`), correlated keyed Gumbel speculative sampling (`TF_GLM_DRAFT_NOISE=1.0`, `TF_GLM_DRAFT_BETA=1.0`) |
| **Companion Speculative Drafter** | Unmodified upstream **[`incoai/GLM-5.3-Flash-DFlash2`](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2)** (rev `6cc6c481eee930a5139619ed919f78726371adbc`, Apache-2.0, `2.182 GiB` BF16), runtime-quantized via `--drafter-bits 4`. Download directly from upstream! |

---

## Verified Performance & Quality

Measured on **Apple M5 Ultra (256 GB, Metal 4.1 NAX)** with `--parallel 3 --context 1048576` and unmodified upstream `incoai/GLM-5.3-Flash-DFlash2` (`--drafter-bits 4`, **`0`-byte exact parity across `--no-drafts == MTP == DFlash2 == c=3`**):

| Metric | Verified Result | Notes / Protocol |
|---|---:|---|
| **`T=1.0` Decode `c=1` (Code / Chat)** | **`90.48 / 79.25 tok/s`** | Cold `T=1.0`, `top_p=0.95`, correlated keyed Gumbel `β=1.0` (`87.15 tok/s` 3-seed code mean; `+1.1%` cold code over prior pack) |
| **Greedy `T=0` Decode `c=1` (Spec-On DFlash2, Code / Chat)** | **`97.65 / 80.39 tok/s`** | `ARITH`: **`126.5 tok/s`** (**`+11.5%`**); `MTP`: `88.81 / 78.49 tok/s`; `--no-drafts`: `58.78 / 58.75 tok/s` |
| **Greedy `T=0` Concurrent `c=3`** | **`108.71 tok/s`** | 3 concurrent streams; **`0`-byte exact parity** (`plain == MTP == DFlash2 == c=3`) |
| **Cold Prefill (`pp4.5K`)** | **`2,180.0 tok/s`** | **`+7.0%`** over prior affine pack (`2,037.4 tok/s`) via Metal 4.1 NAX `HINT` prefill |
| **Cold Load / Wired GPU RAM** | **`31.5 s`** (`28.0 s` mmap) / **`191.8 GiB`** | **`-3.6 GiB`** wired RAM and **`-4.81 GiB`** disk vs prior affine pack |
| **`.sioq-kv` Cold NVMe Prefix Reload (`4K`)** | **`49.29 ms`** (`13.7×` cold TTFT speedup) | `217.52 MiB` (36 KDA + 9 MLA), `4.52 GB/s` cold NVMe (`2,177 → 159 ms` E2E TTFT) |
| **`228`-Item `quality_suite.py` (`digest=cb6d38c977a7`)** | **`206 / 228 (90.4%)`** | `T=0`, `thinking=off` (`166.4 s` wall) — **exact tie** with prior high-quality baseline! |
| — `gsm8k` / `mmlu` / `instructions` / `long_context` | **`96/100` / `82/100` / `20/20` / `8/8`** | `100%` on both instruction-following and long-context |
| **Parity & BF16 Fidelity** | **`0`-B parity (`plain == MTP == DFlash2 == c=3`)** | Stream-quantized directly from true unquantized `zai-org/GLM-5.3-Flash` BF16 (avoiding double-quantization from FP8) |

---

## Quick Start (Exact Reproducible Serve Command)

### 1. Build `gilby/TensorFold` (`sioq` / `main`) for Apple Silicon Metal

```bash
# Requires Zig 0.17.0 (see .zig-version)
git clone -b sioq https://github.com/gilby/TensorFold.git
cd TensorFold
zig build native -Doptimize=ReleaseFast -Doffline-metallib=false
# (Omit -Doffline-metallib=false if Xcode's optional MetalToolchain component is installed.)
```

### 2. Download Checkpoint & Unmodified Upstream Drafter

```bash
hf download unigilby/GLM-5.3-Flash-SiOQ-4.5bpw-nax \
  --local-dir ./models/GLM-5.3-Flash-SiOQ-4.5bpw-nax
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
./zig-out/native/bin/tensorfold-native serve ./models/GLM-5.3-Flash-SiOQ-4.5bpw-nax \
  --host 0.0.0.0 --port 8080 \
  --name GLM-5.3-Flash-SiOQ-4.5bpw-nax \
  --parallel 3 --context 1048576 \
  --drafter ./models/GLM-5.3-Flash-DFlash2 --drafter-bits 4 \
  --no-update-check
```

---

## Integrity Verification

All 20 files (`12` `.sioq` shards, `model.sioq.index.json`, configs, tokenizer, and `LICENSE`) are covered by deterministic `SHA256SUMS` (`README.md` and `SHA256SUMS` excluded by design), and every `.sioq` shard carries embedded `CRC32C` header checksums and `weights_sha256` identity:

```bash
cd ./models/GLM-5.3-Flash-SiOQ-4.5bpw-nax
shasum -a 256 -c SHA256SUMS    # macOS
# sha256sum -c SHA256SUMS      # Linux
```

Key verified SiOQ header & SHA-256 receipts:
- **Pack `weights_sha256` (all 12 shards):** `1a2729dba8a2630c32bb0a863801dbcf416bdac2c250e31550cfa4121251243f`
- **`model-00000.sioq` (`header_crc32c=0xc2915f97`):** `dffd93574ecefa6f42434edecd97ab5669053a2f5520171f44b8b58c32b1821b`
- **`model-00001.sioq`:** `0a181ed3a3be8f7886191e8dafc4ba4d394820efe8c10054128f8f4f83fec400`
- **`model.sioq.index.json`:** `235c9a2ec3d03c0eeb206709389e82a98c42fe3a9530162ce68bec926eade3c6`
- **`config.json`:** `33e63ec7fe607658be712bd6dd3c16c6549960d8e7f0483d34b939881b55f943`
- **`LICENSE`:** `30b85b6b9659f2e78aa259f8faf5d920a68dee7c9ced3fa6dba1f19f2bc4fca1`

---

## License & Attribution

- **Model Weights:** MIT License (inherited from [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash), Copyright (c) 2026 Z.AI Co., Ltd; canonical `LICENSE` included in this repository).
- **SiOQ Format & Kernels:** [SiOQ](https://github.com/gilby/sioq) (MIT License) & [`gilby/TensorFold`](https://github.com/gilby/TensorFold).
