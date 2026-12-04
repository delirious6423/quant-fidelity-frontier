---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: text-generation
language:
  - en
  - zh
tags:
  - text-generation
  - quantization
  - sub-2-bit
  - qtip
  - trellis-quantization
  - cuda
  - quinarylut
  - qwen3
  - qwen3.8
library_name: quinarylut
---

# Qwen3.8-27B - QuinaryLUT v13 (2.16 BPW QTIP-HYB Bitshift Trellis)

Quantized 64-layer checkpoint of **[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)** (`50.96 GiB` BF16 -> **`6.12 GiB`**, **8.3x compression**) built with **[QuinaryLUT v13](https://github.com/AlbertCodex/quinarylut)**, an open-source zero-Huffman CUDA Bitshift Trellis quantization and inference engine engineered to run flagship 27B coding models inside **8 GB consumer GPUs (RTX 4060)**.

![QuinaryLUT v13 Benchmark](quinarylut_v13_benchmark.png)

> **Attribution:** Inspired by [Sceeps/entrolut](https://github.com/Sceeps/entrolut). Written from scratch with independent CUDA kernels (`int8x2 __dp4a` QTIP-HYB GEMV, Fused Gated DeltaNet, Zero-Copy GQA FlashDecode, and Native MTP CUDA Graphs).

## Verified Multi-Domain Quality (`Qwen/Qwen3.8-27B`, Real CUDA)

All WikiText-2 perplexities are measured on the exact same `32 x 512` test split (`no <think>`, 512-token generation cap for HumanEval & GSM8K):

| Model / Quantization | Weight Size | Active VRAM (4060 mode) | Fits 8 GB? | WikiText-2 PPL | Code-PPL (HumanEval) | Math-PPL (GSM8K) | Live HumanEval (exec) | Live GSM8K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Native BF16 | 50.96 GiB | 50.96 GiB | No | `7.024` | - | - | - | - |
| Standard INT4 (g128) | 15.1 GiB | ~15.1 GiB | No | `7.245` | - | - | - | - |
| Standard INT3 (g64) | 11.1 GiB | ~11.1 GiB | No | `8.098` | - | - | - | - |
| **QuinaryLUT v13 + KL (`BF16` head)** | **6.12 GiB** | 8.6 GiB | - | **`8.692`** | - | - | - | - |
| **QuinaryLUT v13 + KL (`Q4` head)** | **6.12 GiB** | **7.55 GiB** | **Yes** | **`8.763`** | **`2.309`** | **`2.620`** | **`30/30 (100.0%)`** | **`29/30 (96.7%)`** |
| QuinaryLUT v13 (`0-train` PTQ) | 6.12 GiB | 7.55 GiB | Yes | `9.495` | - | - | - | - |
| QuinaryLUT v11 (`0-train` SymINT2) | 6.32 GiB | 7.22 GiB | Yes | `10.888` | - | - | 19/20 (95.0%) | - |
| Standard INT2 (g64) | 7.3 GiB | ~7.3 GiB | Yes | `664.487` | - | - | collapsed | collapsed |

## Live End-to-End 64-Layer Throughput (CUDA Graphs + Native MTP)

Measured wall-clock generation across all 64 layers (48 Fused Gated DeltaNet + 16 Zero-Copy GQA Full-Attention + Q4 `lm_head` + Q4 Native MTP):

| Hardware | HF Eager `B=1` | `v13` CUDA Graph `B=1` | `v13` MTP `B=5` | `v13` MTP `B=8` | Verification |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **NVIDIA L40S (48 GB)** | `10.6 tok/s` | **`64.9 tok/s`** (`15.08 ms`) | **`170.4 tok/s`** | **`176.1 tok/s`** (`16.6x HF`) | `100%` greedy-exact |
| **NVIDIA L4 (RTX 4060 proxy)** | - | **`26.6 tok/s`** (`37.16 ms`) | **`63.2 tok/s`** | **`56.9 tok/s`** | `100%` exact (`B=8`) |

*(Peak `v12 SymINT2` MTP on L40S reaches `189.3 tok/s` `100%` exact; `v13` QTIP-HYB `int8x2 __dp4a` reaches `472 GB/s` = `97.8%` of L40S roofline on `GateUp`.)*

## Format & Architecture
- **90.1% of weights (`21.91B` params):** `QTIP-HYB` Bitshift Trellis (`L=12, V=2, k=2, Q=9` -> 512-entry `int8x2` SMEM codebook, `gk=256` fp16 scales, **`2.0625 BPW`**) + Block-256 Hadamard (`FWHT_256`) + `bw=16` Lookahead-LDLQ.
- **9.9% critical projections (`2.42B` params - 16 Full-Attention layers + L00/L63 MLPs + 4 edge DeltaNet QKV):** `PackedINT3 gk=256` (`3.0625 BPW`).
- **Post-PTQ Calibration:** 1.0 epoch (128 unique steps, zero repeats) leak-free BF16 Teacher Top-64 KL alignment on `1,024 x 512` WikiText-2 train + MBPP + CodeAlpaca + GSM8K train sequences, tuning continuous factorized scales and RMSNorms only (discrete trellis codes remain frozen).
- **Zero-pickle SafeTensors:** Stored in 2 clean `.safetensors` shards (`6.44 GiB` total) + `quinarylut_manifest.json` + original tokenizer configs.

## Usage
Clone and run with the QuinaryLUT CUDA engine:
```bash
git clone https://github.com/AlbertCodex/quinarylut.git
cd quinarylut
pip install -e .
```
See **[github.com/AlbertCodex/quinarylut](https://github.com/AlbertCodex/quinarylut)** for full CUDA kernel documentation, Modal serving scripts, and reproducible benchmark harnesses.
