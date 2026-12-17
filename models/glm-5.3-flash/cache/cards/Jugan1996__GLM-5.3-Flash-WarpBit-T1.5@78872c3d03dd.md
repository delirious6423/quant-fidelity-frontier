---
license: mit
base_model: zai-org/GLM-5.3-Flash
base_model_relation: quantized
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
<div align="center">

<img src="assets/banner_warpbit_v07.png" width="100%" alt="GLM-5.3-Flash 328B">

**GLM-5.3-Flash 328B** — WarpBit v0.6 T1.5 · 1.75 b/w eff. · Single 96 GB GPU

[![Weights](https://img.shields.io/badge/weights-MIT-16a34a.svg)](https://huggingface.co/zai-org/GLM-5.3-Flash) [![Runtime](https://img.shields.io/badge/runtime-AGPL--3.0_%2F_Commercial-2563eb.svg)](https://github.com/Lishu-Technologies/WarpBit/blob/main/COMMERCIAL_LICENSE.md) [![Base](https://img.shields.io/badge/base-GLM--5.3--Flash-0284c7.svg)](https://huggingface.co/zai-org/GLM-5.3-Flash) [![Raw JSON](https://img.shields.io/badge/telemetry-Raw_JSON-0ea5e9.svg)](https://github.com/Lishu-Technologies/WarpBit/blob/main/results/v0.6/verify_blackwell_g4_96g_3models.json) [![ModelScope](https://img.shields.io/badge/ModelScope-Mirror-6366f1.svg)](https://modelscope.cn/models/jugan96/GLM-5.3-Flash-WarpBit-T1.5)

</div>

---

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

## Live NVIDIA RTX PRO 6000 Blackwell 96 GB (`sm_120`, Single-Card) Verification

Verified on a single NVIDIA RTX PRO 6000 Blackwell Server Edition (94.97 GiB, `sm_120`, CUDA 13.0, PyTorch 2.14.1+cu130, `transformers 5.27.1`) with zero-meta parameter audit passed (`0` unloaded parameters across all 45 layers) — [raw JSON telemetry](https://github.com/Lishu-Technologies/WarpBit/blob/main/results/v0.6/verify_blackwell_g4_96g_3models.json):

| Metric | Verified Measurement |
| :--- | :--- |
| **Bitrate** | `1.50 b/w` payload + `0.25 b/w` side-info = **`1.75 b/w` effective** (42 layers × 288E MoE, Top-8); `4.125 b/w` effective (`H4` dense layers L0–L2 + shared experts + LM head) |
| **Resident / Peak GPU VRAM** | **`67.33 GiB`** resident / **`68.93 GiB`** peak (single-card 96 GB fit with `>26 GiB` free!) |
| **45L CUDA Graph Decode (`n=5`)** | **`49.51 tok/s` median** (`IQR = 0.35`; raw runs `[48.89, 49.31, 49.51, 49.68, 49.66]`) |
| **Eager / Lean Decode** | `30.67 tok/s` Eager / `35.25 tok/s` Lean (Triton mHC Sinkhorn-20 + Triton KDA B=1 + Triton 288E TopK) |
| **WikiText-2 PPL** *(16,352 tok, `ctx=512`, non-standard subset)* | **`9.1973`** (`0` NaN batches) |
| **Kernel Micro-Telemetry** | H4 LM-Head: **`0.226 ms` (`1,444.7 GB/s`)** · 42L 288E MoE: **`8.78 ms/tok`** |
