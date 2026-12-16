---
license: mit
base_model: zai-org/GLM-5.3-Flash
tags:
  - warpbit
  - warpbit-v0.7
  - quantization
  - moe
  - low-bit
  - hbm
  - cuda
  - rocm
  - vllm
---

# GLM-5.3-Flash-WarpBit-v0.7-T2.0

**Data-Free Native WarpBit v0.7 Ultra-Lean 2.0-Bit Checkpoint (328B MoE -> 77.917 GiB, Single 96 GB GPU Fit!)**

- **Base Model**: `zai-org/GLM-5.3-Flash` (~328B total / 288-Expert MoE / `305.8 GiB` FP8 / `~611 GiB` BF16)
- **Quantization Format**: `WarpBit v0.7` (`warpbit_v7_moe_native`, data-free checkpoint without calibration set or KL distillation; quantizer closed-source)
  - **Single-Pass `Rand-Sign H_128` Rotation (`R = diag(s_v7) @ H_128`)**: 128/128 full-support orthogonal dispersion in 1x FWHT (2x faster than v0.6 F2-Chirp).
  - **Zero-`s0` + Per-Row FP16 Scale (`sc_row`) 1024-State TCQ**: Eliminates `0.246 b/w` of per-group side-information -> true **`2.0039 b/w`** (`K=4096`) / **`2.0104 b/w`** (`K=1536`) effective bitrate (vs `2.25 b/w` in v0.6), shrinking 2.0-bit 328B down to **`77.917 GiB`**!
  - **Routed 288E MoE Experts (Layers 3-45)**: SQNR **`11.089 dB`** (zero `s0`, per-row `sc_row`).
  - **Dense Layers (0-2), Attention, Shared Experts & Embeddings**: `WarpBit-H4` (`4.125 b/w` effective, `Rand-Sign H_128`), SQNR **`19.875 dB`**.
  - **Routers, Norms, Conv1D, Gates & MTP**: Lossless BF16/FP32.

## Compression Summary

| Metric | Measured Value |
| :--- | :--- |
| **Original FP8 / BF16 Size** | `305.8 GiB` (FP8) / `~611 GiB` (BF16) |
| **WarpBit v0.7 GPU Weights (`T2.0`)** | **`77.917 GiB`** (**`3.92x`** vs FP8 / **`~7.8x`** vs BF16) |
| **Effective Expert Bitrate** | **`2.0039 b/w`** (`K=4096`) / **`2.0104 b/w`** (`K=1536`) |
| **Expert SQNR / Dense H4 SQNR** | **`11.089 dB`** / **`19.875 dB`** |
| **Target Hardware** | **Single NVIDIA RTX PRO 6000 96 GB / H200 141 GB**, **2x Hygon DCU 64 GB** (`~40 GiB/card`), **2x H100/A100 80 GB**, or **AMD MI300X 192 GB** |

> *Engineering note*: The open-source `VaultKey` binding in `warpbit/v6/f2_fastreg.py` provides deterministic keyed codebook obfuscation, not standalone cryptographic DRM. Upstream base model license (`MIT`) applies to all derivative weights.

## Quick Start

```bash
git clone https://github.com/Lishu-Technologies/WarpBit.git
cd WarpBit
pip install --no-build-isolation -e .
warpbit build   # Auto-detects NVIDIA CUDA or AMD ROCm/HIP (includes v0.7 RandSign-H128 + zero-s0 MoE kernels)
```

## Links & Contact

- **Open-Source Runtime**: https://github.com/Lishu-Technologies/WarpBit
- **Portal & Enterprise Licensing**: https://github.lishudijun.com
- **Contact**: founder@lishudijun.com
