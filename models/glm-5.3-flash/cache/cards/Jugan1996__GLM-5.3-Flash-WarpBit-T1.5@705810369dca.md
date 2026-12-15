---
license: mit
base_model: zai-org/GLM-5.3-Flash
tags:
  - warpbit
  - quantization
  - moe
  - low-bit
  - hbm
  - cuda
  - rocm
  - vllm
---

# GLM-5.3-Flash-WarpBit-T1.5

**100% Data-Free, Zero-Distillation Native WarpBit v0.6 HBM Checkpoint (328B MoE -> 68.657 GiB)**

- **Base Model**: `zai-org/GLM-5.3-Flash` (~328B total / 288-Expert MoE / `305.8 GiB` FP8 / `~611 GiB` BF16)
- **Quantization Format**: `WarpBit v0.6` (`warpbit_v6_moe_native`)
  - **Routed 288E MoE Experts (Layers 3–45)**: Mod-01 `F2-Chirp` + Mod-02/12 `384-Byte Native64 Gauge Key Vault` CUDA Viterbi `F2-FastReg-v3` (**`1.50 b/w`** payload, SQNR **`8.872 dB`**)
  - **Dense Layers (0–2), Attention, Shared Experts & Embeddings**: `WarpBit-H4` (`4.125 b/w` `F2-Chirp`, SQNR **`19.872 dB`**)
  - **Routers, Norms, Conv1D, Gates & MTP**: Lossless BF16/FP32
  - **Forward Sensitivity Proof (A100-40GB)**: SwiGLU Forward Cosine **`0.817`** (cuts Relative MSE by **43%** vs 1.00-bit cliff)

## Compression Summary

| Metric | Measured Value |
| :--- | :--- |
| **Original FP8 / BF16 Size** | `305.8 GiB` (FP8) / `~611 GiB` (BF16) |
| **WarpBit GPU Weights (`T1.5`)** | **`68.657 GiB`** (**`4.45x`** vs FP8 / **`~8.9x`** vs BF16!) |
| **Expert SQNR / Dense H4-Chirp SQNR** | **`8.872 dB`** / **`19.872 dB`** |
| **Target Data-Center Hardware** | **Single NVIDIA A100/H100/H800 80 GB**, **RTX PRO 6000 96 GB**, **AMD MI300X 192 GB**, or **2x Hygon DCU 64 GB** |

## Quick Start

```bash
git clone https://github.com/Lishu-Technologies/WarpBit.git
cd WarpBit
pip install --no-build-isolation -e .
warpbit build   # Auto-detects NVIDIA CUDA or AMD ROCm/HIP
```

## Links & Contact

- **Open-Source Runtime**: https://github.com/Lishu-Technologies/WarpBit
- **Portal & Enterprise Licensing**: https://github.lishudijun.com
- **Contact**: founder@lishudijun.com
