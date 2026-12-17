---
license: mit
base_model: zai-org/GLM-5.3-Flash
base_model_relation: quantized
pipeline_tag: text-generation
tags:
  - warpbit
  - warpbit-v0.7
  - quantization
  - moe
  - glm
  - low-bit
  - 2-bit
  - multi-gpu
  - cuda
  - rocm
  - hygon-dcu
---

<div align="center">

<img src="assets/banner_warpbit_v07.png" width="100%" alt="GLM-5.3-Flash 328B WarpBit v0.7 T2.0">

**GLM-5.3-Flash (328B) · WarpBit v0.7 T2.0** — Data-free 2.006 b/w MoE in 76.37 GiB loaded VRAM (single 96 GiB GPU fit)

[![Weights](https://img.shields.io/badge/weights-MIT-16a34a.svg)](https://huggingface.co/zai-org/GLM-5.3-Flash) [![Runtime](https://img.shields.io/badge/runtime-AGPL--3.0_%2F_Commercial-2563eb.svg)](https://github.com/Lishu-Technologies/WarpBit/blob/main/COMMERCIAL_LICENSE.md) [![Base](https://img.shields.io/badge/base-GLM--5.3--Flash-0284c7.svg)](https://huggingface.co/zai-org/GLM-5.3-Flash) [![Raw JSON](https://img.shields.io/badge/telemetry-Raw_JSON-0ea5e9.svg)](https://github.com/Lishu-Technologies/WarpBit/blob/main/results/v0.7/verify_blackwell_g4_glm53_v7_t20.json) [![ModelScope](https://img.shields.io/badge/ModelScope-Mirror-6366f1.svg)](https://modelscope.cn/models/jugan96/GLM-5.3-Flash-WarpBit-v0.7-T2.0)

</div>

---

> **Release Note**: Data-free checkpoint (no calibration set, no post-hoc distillation; quantizer closed-source). Eliminates `0.246 b/w` of per-group trellis side-info via single-pass `Rand-Sign H_128` + `zero-s0` + per-row FP16 `sc_row`, reducing WikiText-2 PPL by **-40.9%** vs v0.6 T1.5 (`9.1973 -> 5.4342`) while still fitting on a single 96 GiB GPU.

## 1. How to Run

| Target Hardware | Edition | Verification Status | Entry Point |
| :--- | :--- | :--- | :--- |
| **1x NVIDIA RTX PRO 6000 96 GB / H200 141 GB** | Open-Source (`AGPL-3.0`) | Verified on RTX PRO 6000 96 GB (`46.76 tok/s`, [raw JSON](https://github.com/Lishu-Technologies/WarpBit/blob/main/results/v0.7/verify_blackwell_g4_glm53_v7_t20.json)) | `warpbit build` (CUDA `RandSign-H128` + zero-`s0` kernels) |
| **8x Hygon DCU BW (64 GiB each)** | Commercial Cluster Edition | Verified (`DP4xEP2` 4x328B = `1.312T` at `247.21 tok/s`; `1.091T` Co-Serve) | Pre-compiled commercial package ([Licensing](https://github.com/Lishu-Technologies/WarpBit/blob/main/COMMERCIAL_LICENSE.md)) |
| **2x NVIDIA H100/A100 80 GiB or 2x AMD 48 GiB+** | Open-Source (`AGPL-3.0`) | `warpbit.v7_ep` EP scheduler unit-tested; full 45L multi-GPU runner via `libwarpbit_ep.so` | [`warpbit/v7_ep.py`](https://github.com/Lishu-Technologies/WarpBit/blob/main/warpbit/v7_ep.py) · [`docs/MULTI_GPU_EP.md`](https://github.com/Lishu-Technologies/WarpBit/blob/main/docs/MULTI_GPU_EP.md) |
| **Other 5 Domestic Accelerators** *(Huawei Ascend 910B2, MetaX C550, Iluvatar BI-V150, Moore Threads MTT S4000, Enflame S60)* | Commercial Native Backends | Native kernels (`cos=1.000000`), 288-expert MoE EP scaling & E2E 1.7B–8B verified on 2x/4x nodes; 8-card full-model delivery on request | [Hardware Matrix](https://github.com/Lishu-Technologies/WarpBit/blob/main/docs/HARDWARE.md) · [Licensing](https://github.com/Lishu-Technologies/WarpBit/blob/main/COMMERCIAL_LICENSE.md) |

```bash
# Install open-source WarpBit v0.7 runtime & compile CUDA/HIP kernels (incl. libwarpbit_ep.so)
git clone https://github.com/Lishu-Technologies/WarpBit.git && cd WarpBit
pip install --no-build-isolation -e .
warpbit build && warpbit doctor
pytest -v tests/unit/test_v7_ep_scheduler.py
```

---

## 2. Verified Silicon Telemetry & Deployment Topologies

<img src="assets/topology_glm53_v07.png" width="100%" alt="GLM-5.3-Flash 328B Verified Single-Card and 8x DCU Deployment Topologies">

| Metric | Upstream FP8 / BF16 | WarpBit v0.6 T1.5 (`1.75 b/w`) | **WarpBit v0.7 T2.0 (`2.006 b/w`)** |
| :--- | :---: | :---: | :---: |
| **On-Disk / Loaded VRAM** | 305.8 GiB FP8 / ~611 GiB BF16 | 67.33 GiB loaded | **77.92 GiB** disk / **76.37 GiB** loaded (**80.57 GiB** peak) |
| **WikiText-2 Test PPL** *(non-standard: 16,352 tok, ctx=512)* | *Not measured locally (>310 GiB required)* | 9.1973 | **5.4342** (**-40.9%** vs v0.6 T1.5, 0 NaN) |
| **Single RTX PRO 6000 96 GB (`B=1`, n=5 median)** | OOM | 49.51 tok/s (IQR 0.35) | **46.76 tok/s** (IQR 0.22; H4 LM-Head 1,446 GB/s) |
| **8x Hygon DCU `DP4xEP2` (4x328B = 1.312T)** | — | — | B=1/rep: **17.87 tok/s** (IQR 0.04) · 128u: **228.00** · 256u: **247.21 tok/s** |
| **8x Hygon DCU Co-Serve (1.091T)** | — | — | 23.13 GiB/DCU (`EP=4`), 16.62 tok/s B=1 alongside DeepSeek 763B |

<details>
<summary><strong>Verified Live Sample Generations (95 tok, Greedy, 0 NaN)</strong></summary>

- **English**: *"Orthogonal pre-rotation mixes feature dimensions so that outliers and heavy-tailed activations are spread across channels, making the weight/activation distribution closer to Gaussian..."*
- **Chinese**: *"1. MoE 架构中，对于每个 token，只有少数专家被激活（稀疏激活），大部分专家参数在单次推理中不参与计算..."*

</details>

---

### Cross-Chip Compatibility: Other 5 Domestic AI Accelerators (No CUDA Translation)

WarpBit v0.7 checkpoints are **hardware-agnostic** — the exact same quantized weights run natively across heterogeneous domestic silicon without re-quantization (verified cross-chip `Qwen3-8B` WT2 PPL `12.9635 – 12.9665`, max delta `< 0.003` across MetaX MACA, Moore Threads MUSA, Enflame Triton-GCU, and NVIDIA CUDA):

| Domestic Platform | Native Stack | Verified Native Kernel & Multi-Card Scope (2x / 4x Nodes) |
| :--- | :--- | :--- |
| **Huawei Ascend 910B2** *(4x64 GB)* | Native Ascend C + ACL Graph | `cos=1.0000` native decode · 4-card HCCL 8 KB `0.299 -> 0.0376 ms` (**7.9x**) · 1M scan `0.0725 ms` · E2E Qwen3.5-4B |
| **MetaX C550** *(2x64 GB)* | Native MACA + MCCL | Matches native FP16 (`37.08` vs `37.43 tok/s`) · `EP=2 B=32` `1.995x` · MCCL `20.1 us` · E2E Qwen3-8B (`PPL 12.9649`) |
| **Iluvatar BI-V150** *(2x32 GB)* | Native CoreX + IXCL | **2.44x** faster than FP16 · `EP=2` `1.995x` · IXCL `13.4 us` · E2E Qwen3-1.7B (`45.22 tok/s`) |
| **Moore Threads MTT S4000** *(2x48 GB)* | Native MUSA | **1.23x** faster than FP16 · `EP=2 B=32` `2.011x` · E2E Qwen3-8B (`PPL 12.9650`) |
| **Enflame S60** *(2x48 GB)* | Pure Triton-GCU | Zero-C++ pure Triton pipeline · `EP=2 B=1` `1.996x` · E2E Qwen3-8B (`PPL 12.9665`) |

> **Honest Verification Scope**: Full-parameter 763B / 328B multi-replica cluster telemetry above was measured on the **8x64 GB Hygon DCU BW** node (`512 GiB` HBM). On the other 5 domestic platforms (tested on 2x / 4x nodes), verification covers native WarpBit kernels (`cos = 1.000000`), 288-expert MoE EP scaling, collective micro-latency, 1M scan, and E2E Qwen3-8B/4B/1.7B inference — **zero linear extrapolation is claimed**. Full 8-card / multi-node deployment packages for Ascend, MetaX, Iluvatar, Moore Threads, and Enflame are available via commercial licensing ([`HARDWARE.md`](https://github.com/Lishu-Technologies/WarpBit/blob/main/docs/HARDWARE.md)).

---

## 3. Quantization Recipe (Data-Free, No Calibration Set, No Distillation)

| Component | Format & Effective Bitrate | Measured SQNR |
| :--- | :--- | :---: |
| **288E Routed MoE Experts** (Layers 3–45) | v0.7 `Rand-Sign H_128` + zero-`s0` + per-row FP16 `sc_row` (**2.0039 b/w** @ K=4096, **2.0104 b/w** @ K=1536) | 11.09 dB |
| **Dense Layers (0–2), Attention, Shared Experts, Embeddings** | `WarpBit-H4` (**4.125 b/w** effective) | 19.88 dB |
| **Routers, Norms, Conv1D, Gates, MTP** | Lossless BF16 / FP32 | — |

*Engineering note*: The open-source `VaultKey` binding in `warpbit/v6/f2_fastreg.py` provides deterministic keyed codebook obfuscation, not standalone cryptographic DRM.

---

## 4. License, Sibling Checkpoints & Citation

- **Derivative Weights License**: `MIT` (inherited from [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash)).
- **WarpBit Runtime License**: Dual-licensed under [`AGPL-3.0-or-later`](https://github.com/Lishu-Technologies/WarpBit/blob/main/LICENSE) and [`Commercial License`](https://github.com/Lishu-Technologies/WarpBit/blob/main/COMMERCIAL_LICENSE.md).
- **Sibling Checkpoints**: [`GLM-5.3-Flash-WarpBit-T1.5`](https://huggingface.co/Jugan1996/GLM-5.3-Flash-WarpBit-T1.5) (67.33 GiB) · [`DeepSeek-V4.1-Flash-1214-WarpBit-v0.7-T2.0`](https://huggingface.co/Jugan1996/DeepSeek-V4.1-Flash-1214-WarpBit-v0.7-T2.0) (763B -> 134.80 GiB GPU).
- **Commercial Contact**: founder@lishudijun.com · WeChat: `MG31t96` · Portal: https://github.lishudijun.com

```bibtex
@misc{warpbit-v07-2026,
  title   = {WarpBit v0.7: Data-Free Ultra-Low-Bit CUDA & ROCm/HIP Inference System},
  author  = {Li, Shu and Lishu Technologies},
  year    = {2026},
  url     = {https://github.com/Lishu-Technologies/WarpBit},
  doi     = {10.5281/zenodo.25173684}
}
```
