---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
language:
  - en
  - zh
pipeline_tag: text-generation
tags:
  - warpbit
  - warpbit-v6
  - zero-calibration
  - zero-distillation
  - quantized
  - qwen3.8
  - 2.5-bit
  - 256s-dualpipe
  - vllm
  - 384b-vault
  - edge-deployment
---

<div align="center">

# Qwen3.8-27B · WarpBit v0.6 (256S Dual-Pipeline)

*2.50-bit Data-Free 384B-Keyed 256S Dual-Pipeline — WikiText-2 PPL 8.1289 · 98% ARC-C · 100% Python pass@1 · 22.42 tok/s in 8.14 GiB on RTX 3060 12 GB.*

[![License](https://img.shields.io/badge/License-AGPL_3.0_%2F_Commercial-blue.svg)](https://github.com/Lishu-Technologies/WarpBit/blob/main/COMMERCIAL_LICENSE.md) [![GitHub](https://img.shields.io/badge/GitHub-WarpBit_v0.6-black.svg)](https://github.com/Lishu-Technologies/WarpBit) [![ModelScope](https://img.shields.io/badge/ModelScope-Mirror-624AFF.svg)](https://modelscope.cn/models/jugan96/Qwen3.8-27B-WarpBit-v6) [![HuggingFace](https://img.shields.io/badge/HuggingFace-Mirror-FFD21E.svg)](https://huggingface.co/Jugan1996/Qwen3.8-27B-WarpBit-v6) [![Base](https://img.shields.io/badge/Base-Qwen3.8--27B-007EC6.svg)](https://huggingface.co/Qwen/Qwen3.8-27B) [![Data Free](https://img.shields.io/badge/Data_Free-Zero_Calibration-brightgreen.svg)](https://github.com/Lishu-Technologies/WarpBit/blob/main/docs/ARCHITECTURE_V6.md) [![RTX 3060](https://img.shields.io/badge/RTX_3060-12GB_Verified-76B900.svg)](https://github.com/Lishu-Technologies/WarpBit) [![WT2 PPL](https://img.shields.io/badge/WT2_PPL-8.1289-brightgreen.svg)](https://github.com/Lishu-Technologies/WarpBit) [![B=1 Speed](https://img.shields.io/badge/B=1_Speed-22.42_tok%2Fs-orange.svg)](https://github.com/Lishu-Technologies/WarpBit) [![Code pass@1](https://img.shields.io/badge/Code_pass@1-100.0%25-00A8E8.svg)](https://github.com/Lishu-Technologies/WarpBit) [![GPU VRAM](https://img.shields.io/badge/GPU_VRAM-8.14_GiB-purple.svg)](https://github.com/Lishu-Technologies/WarpBit) [![Kernel](https://img.shields.io/badge/Kernel-256S_Dual--Pipe-red.svg)](https://github.com/Lishu-Technologies/WarpBit/blob/main/docs/ARCHITECTURE_V6.md) [![Infinite Ctx](https://img.shields.io/badge/Infinite_Ctx-240K_GPU_+_NVMe-009688.svg)](https://github.com/Lishu-Technologies/WarpBit#warpinf-f2--hardware-adaptive-384b-vault-infinite-context-all-3-aces)

[**GitHub Runtime**](https://github.com/Lishu-Technologies/WarpBit) | [**Architecture**](https://github.com/Lishu-Technologies/WarpBit/blob/main/docs/ARCHITECTURE_V6.md) | [**HuggingFace**](https://huggingface.co/Jugan1996/Qwen3.8-27B-WarpBit-v6) | [**ModelScope**](https://modelscope.cn/models/jugan96/Qwen3.8-27B-WarpBit-v6) | [**Commercial License**](https://github.com/Lishu-Technologies/WarpBit/blob/main/COMMERCIAL_LICENSE.md)

</div>

---

**TL;DR** — `Qwen3.8-27B-WarpBit-v6` packs the full **27B dense** `Qwen/Qwen3.8-27B` model (`~54.0 GiB` BF16) into **`8.14 GiB` GPU weights (`6.63×` shrink)** using WarpBit v0.6's **384B-Keyed 256-State Dual-Pipeline (`2.50 b/w`, `32 KB SMEM`, `13.945 dB` SQNR, zero SVD overhead, zero calibration data, zero distillation)**. On a single consumer **NVIDIA RTX 3060 12 GB** in **vLLM 0.34+** with CUDA Graphs, it delivers **`8.1289` official WikiText-2 Test PPL** (`16,352` tokens), **`98.0%` ARC-Challenge**, **`100.0%` (`10/10`) live Python execution `pass@1`**, **`20.85–22.42 tok/s`** real-time decode, and supports **`WarpInf-F2` Infinite Context** (**`240K` GPU-resident** + **`1M–10M+` Tier-2 NVMe `os.pread`** at constant $O(1)$ VRAM)!

---

## 1. What This Is

`Qwen3.8-27B-WarpBit-v6` is a **100% data-free, weight-only** compression of [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) running on WarpBit v0.6's **256-State De Bruijn Dual-Pipeline (`csrc/f2_256s_dualpipe.cu`)**. Rather than relying on slow calibration-dependent GPTQ/LDLQ or high-overhead low-rank residuals, it pairs zero-training **`F2-Chirp`** orthogonal pre-rotation with a **32 KB SMEM-resident Dual-Pipeline** (`62.5%` SMEM LSU || `37.5%` INT32 ALU in parallel, 4 threads per 128-weight group via `__shfl_up_sync`) that achieves **`13.945 dB` weighted SQNR (`92.7%` Shannon limit)** and **`225.8 GB/s`** sustained kernel bandwidth across all 64 layers on RTX 3060.

| | Base Model | This Build (`WarpBit v0.6 256S Dual-Pipeline`) |
| :--- | :--- | :--- |
| **Model** | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) | [`Jugan1996/Qwen3.8-27B-WarpBit-v6`](https://huggingface.co/Jugan1996/Qwen3.8-27B-WarpBit-v6) |
| **Precision** | BF16 (`~54.0 GiB`) | **`2.50 b/w`** 256S Dual-Pipeline (`2.64 b/w` effective) + `H4-Chirp` `lm_head` + Zero-Copy Pinned-RAM `embed_tokens` |
| **Calibration / Distillation** | — | **None (100% Data-Free)** |
| **GPU Weight Footprint** | `~54.0 GiB` (Multi-GPU) | **`8.14 GiB`** (`6.63×` shrink — `5,802` KV tokens free on 12 GB!) |
| **Cryptographic Key Lock** | — | **384-Byte Native64 Vault** (wrong-key cosine `≈ 0.013`) |

---

## 2. Verified Accuracy & Perplexity (Official Splits)

Evaluated zero-shot in **vLLM 0.34+** with the official Qwen chat template and official Parquet test splits (**zero calibration data, zero post-hoc distillation**):

| Benchmark | Measured Result | Protocol |
| :--- | :---: | :--- |
| **WikiText-2 Test PPL** | **`8.1289`** | Official `wikitext-2-raw-v1` test Parquet (`32 × 512 = 16,352` tokens) |
| **ARC-Challenge** | **`98.0%`** (`49/50`) | Official test split (`n = 50`) |
| **ARC-Easy** | **`98.0%`** (`49/50`) | Official test split (`n = 50`) |
| **BoolQ** | **`92.0%`** (`46/50`) | Official validation split (`n = 50`) |
| **GSM8K Math** | **`80.0%`** (`20/25`) | Official main test split (`n = 25`) |
| **Python Code `pass@1`** | **`100.0%`** (`10/10`) | Real `exec()` algorithmic unit-test suite (10/10 passed!) |

---

## 3. End-to-End Speed & VRAM (Single RTX 3060 12 GB, vLLM)

Measured live on **one NVIDIA GeForce RTX 3060 12 GB** (`360 GB/s` theoretical / `~290 GB/s` practical DRAM bandwidth) with full vLLM CUDA Graphs (`0.19 GiB` graph overhead, **`5,802` GPU KV-cache tokens**):

| Workload / Metric | Measured Result | Notes |
| :--- | :---: | :--- |
| **GPU Weight Footprint** | **`8.14 GiB`** | Zero-Copy Pinned-RAM `embed_tokens` (`0.00 GiB` VRAM) + `H4-Chirp` `lm_head` (`0.65 GiB`) |
| **Live vLLM `B=1` Decode (Python Code, 256 tok)** | **`22.42 tok/s`** | `256S Dual-Pipeline` (`33.40 ms` 64L kernel, `225.8 GB/s`) + Full CUDA Graphs |
| **Live vLLM `B=1` Decode (Chinese Science, 128 tok)** | **`20.85 tok/s`** | Official Qwen chat template |
| **vLLM Engine Warmup + Graph Capture** | **`11.39 s`** | Includes loading all 64 layers + CUDA Graph capture |

### 3.1 `WarpInf-F2` Hardware-Adaptive Infinite Context (`240K` GPU-Resident + `1M–10M+` NVMe)

Even with **`8.14 GiB`** occupied by the 27B weights on a 12 GB card (`~2.8 GiB` free VRAM), pairing with WarpBit's **384B-Vault `WarpInf-F2`** (`csrc/warpinf_f2_kv.cu`, `7.11×` `F2-Chirp` Max-Lloyd 2-bit KV compression) auto-budgets **`240,640` GPU-resident tokens** + **Tier-2 NVMe `os.pread` infinite spillover (`1M → 10M+` tokens at strict $O(1)$ VRAM, `0.506 ms` 1M GPU scan, `5/5` 1M NIAH recall, `wrong_key_cos = 0.0020`)**.

```python
from warpbit.v6 import WarpInfF2Engine
inf_ctx = WarpInfF2Engine.for_warpbit_model(
    ace_track="256s", n_attn_layers=16, h_q=24, h_kv=4, head_dim=256, bits_mode=2, tier2_mode="nvme_pread"
)
```

---

## 4. Quick Start

**Requirements**: Linux / WSL2 · NVIDIA GPU `>= 12 GB` VRAM (`sm_80 / sm_86 / sm_89 / sm_90`) · CUDA Toolkit (`nvcc`) · vLLM `>= 0.34`.

```bash
# 1. Install WarpBit v0.6 runtime & compile CUDA kernels (includes libwarpbit_256s.so)
git clone https://github.com/Lishu-Technologies/WarpBit.git
cd WarpBit
pip install --no-build-isolation -e . && warpbit build

# 2. Download checkpoint from HuggingFace (or ModelScope)
huggingface-cli download Jugan1996/Qwen3.8-27B-WarpBit-v6 \
  --local-dir ./Qwen3.8-27B-WarpBit-v6
# ModelScope mirror:
# modelscope download --model jugan96/Qwen3.8-27B-WarpBit-v6 \
#   --local_dir ./Qwen3.8-27B-WarpBit-v6

# 3. Serve OpenAI-compatible API via vLLM (20.8–22.4 tok/s on RTX 3060 12 GB!)
warpbit serve ./Qwen3.8-27B-WarpBit-v6 \
  --host 0.0.0.0 --port 8000 --max-model-len 2048 \
  --gpu-memory-utilization 0.95 --language-model-only

# 4. Reproduce full official evaluation (WT2 PPL 8.1289 + ARC/BoolQ/GSM8K/Code)
python tests/official_eval_v6_llms.py \
  --model-dir ./Qwen3.8-27B-WarpBit-v6 --out-json eval_27b.json
```

---

## 5. Quantization Policy (100% Data-Free)

| Module | Precision Tier | Details |
| :--- | :--- | :--- |
| **64L Dense Body (`MLP`, `GDN`, `Attention`)** | **`2.50 b/w` 256S Dual-Pipeline** | `F2-Chirp` pre-rotation + 384B-keyed 256-state De Bruijn trellis (`13.945 dB` weighted SQNR, `0` SVD overhead) |
| **`lm_head` (`248,320 × 5,120`)** | **`4.125 b/w` H4-Chirp** | Tensor Core INT4 (`0.65 GiB` GPU) |
| **`embed_tokens` (`248,320 × 5,120`)** | **`4.125 b/w` Zero-Copy Pinned RAM** | `0.00 GiB` GPU VRAM (`cudaHostAllocMapped`, CUDA-Graph safe) |
| **RMSNorms, Conv1D, GDN Decay (`in_proj_a/b`)** | **Lossless BF16 / FP32** | Unquantized to preserve GDN recurrence stability |

---

## 6. Intended Use & Limitations

- **Intended Use**: High-accuracy local coding, reasoning, and bilingual (EN/ZH) deployment of a flagship 27B dense model on a single 12 GB consumer GPU (`8.14 GiB` weights, `> 20 tok/s`).
- **Limitations**: Requires the WarpBit v0.6 vLLM plugin & compiled `libwarpbit_256s.so` CUDA kernel; `B=1` speed on a 27B dense model is physically bounded by GPU memory bandwidth (`~290 GB/s` practical on RTX 3060); `--language-model-only` mode disables upstream vision encoders.

---

## 7. License & Commercial Terms

- **Model Weights**: Derived from `Qwen/Qwen3.8-27B` under the upstream **Apache-2.0** license for inference.
- **WarpBit Runtime & CUDA Kernels**: Dual-licensed under [**GNU AGPL-3.0**](https://github.com/Lishu-Technologies/WarpBit/blob/main/LICENSE) and [**Commercial License**](https://github.com/Lishu-Technologies/WarpBit/blob/main/COMMERCIAL_LICENSE.md).
- **Quantization Pipeline**: Proprietary; not released in this repository. Commercial inquiries: `founder@lishudijun.com` | WeChat: `MG31t96`.

---

## 8. Citation

```bibtex
@misc{qwen38-27b-warpbit-v6-2026,
  title        = {Qwen3.8-27B-WarpBit-v6: Data-Free 2.50-Bit 256-State Dual-Pipeline 27B Inference on a Single 12 GB GPU},
  author       = {Jugan1996 and Lishu Technologies},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/Jugan1996/Qwen3.8-27B-WarpBit-v6}}
}
```

---

<sub>Built with WarpBit v0.6. Independent third-party quantization; not affiliated with or endorsed by Alibaba / Qwen.</sub>
