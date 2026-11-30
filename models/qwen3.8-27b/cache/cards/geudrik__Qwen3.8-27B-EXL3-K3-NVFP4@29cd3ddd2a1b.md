---
license: apache-2.0
base_model:
  - Qwen/Qwen3.8-27B
  - nvidia/Qwen3.8-27B-NVFP4
library_name: hyperflare
pipeline_tag: image-text-to-text
tags:
  - qwen3.5
  - qwen3.8
  - exl3
  - nvfp4
  - fp8
  - blackwell
  - sm120
  - hyperflare
---

# Qwen3.8-27B-EXL3-K3-NVFP4

Hybrid **SM120 Blackwell** mixed-precision checkpoint combining:
- **`Qwen/Qwen3.8-27B` (BF16)** interior SwiGLU MLPs (`L4..L55`, **52 layers**) quantized to **`b12x` native dense `EXL3-K3` (`lut_e4m3`, 3-bit Trellis)** with **streaming real-activation Block-16 LDLQ Hessian error feedback**, **closed-form Hessian-weighted scale refit**, and **shared input Hadamard rotations (`gate_proj.suh == up_proj.suh`)** for fused `gate_up [34816, 5120]` execution.
- **`nvidia/Qwen3.8-27B-NVFP4`** calibrated **boundary `NVFP4` MLPs** (`L0..L3` + `L56..L63`, **12 layers**), **calibrated tensor-FP8** full & linear-attention projections, **`NVFP4` `lm_head`**, and **BF16** norms, embeddings, GDN recurrence parameters, and `model.visual.*` tower.

## Architecture & Serving Summary

| Property | Value |
| :--- | :--- |
| Architecture | `Qwen3_5ForConditionalGeneration` (64 layers: 48 GatedDeltaNet + 16 Full Attention, `H=5120`, `I=17408`) |
| Schedule | `qwen38_27b_k3_52_nvfp4_12` (52× `EXL3-K3` `lut_e4m3` + 12× `NVFP4` boundary MLPs) |
| Calibration | `64 × 1024 = 65,536` tok streaming BF16 activation Hessians (`H_fc1` + `H_fc2_diag`), `beam_width=8`, `ldlq=True` |
| Mean Activation-Weighted Rel Error (`L4..55`) | `gate=0.0972`, `up=0.1320`, `down=0.1846` |
| Total Checkpoint Payload | `17.99 GiB` (`19,321,433,480` bytes across `5` shards vs `20.42 GiB` NVFP4 donor) |
| Native SM120 Execution (`hyperflare-recipes`) | Decode & Speculative Verify (`M < 256`): Split-K `b12x.gemm.trellis_linear` + CuTeDSL `H128`; Prefill (`M >= 256`): Direct `lut_e4m3 -> FP8 E4M3` + `mxfp8_mm_bases` |
| Speculative Decoding | `incoai/Qwen3.8-27B-DFlash2` (`dflash2`, width-8 verification / `--mtp-draft-tokens 7`) |

## Accuracy Evaluation vs `nvidia/Qwen3.8-27B-NVFP4` & `Qwen/Qwen3.8-27B` (BF16)

Evaluated live on `flare run` (`SM120` GPU 0, `DFlash2` width-8 speculation) using the exact `nvidia/Qwen3.8-27B-NVFP4` evaluation settings (`temperature=1.0`, `top_p=0.95`, `max_tokens=65536`, `reasoning_effort="xhigh"`, `262,144` context limit):

| Benchmark | `Qwen3.8-27B` BF16 | `nvidia/Qwen3.8-27B-NVFP4` | `Qwen3.8-27B-EXL3-K3-NVFP4` (Ours) | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **IFBench** (`300` items) | `80.07` | `78.93` | **`79.00`** *(loose prompt)* / **`78.78`** *(strict inst)* / `77.00` *(strict prompt)* | Official AllenAI verifier (`95% CI [71.91, 81.40]`) |
| **GPQA Diamond** (`198` items) | `88.92` | `88.01` | **`86.87`** (`172/198`, Physics **`95.35`**) | `95% Wilson CI [81.46, 90.88]` (`0` errors / `0` unparseable) |
| **MMMU-Pro** (`1,730` vision items) | `75.14` *(composite)* | `74.86` *(composite)* | **`72.31`** *(Vision-only, `1,251/1,730`)* | Screenshot-only `vision` split (`95% CI [70.16, 74.37]`) |
| **SciCode** (`65` problems / `288` substeps) | `47.93` *(w/ bg)* | `48.41` *(w/ bg)* | **`31.60`** subproblem / **`4.62`** main *(without bg)* | Strict `without_background` mode (`test_data.h5`) |

## Measured SM120 Hyperflare Serving Performance (1× RTX PRO 6000 Blackwell, 96 GB)

Exported as a 150-graph native Hyperflare core (`24.38 GiB` loaded GPU footprint including `DFlash2` draft + vision + CUDA graphs; **`7.9s` cold boot**; **`70.07 GiB` cache budget -> `2,107,392` KV tokens + `371` shared GDN snapshot slots**):

| Concurrency | Warm TTFT p50 | Effective ITL p50 | `DFlash2` Tok/Step | Per-Stream (`tok/s`) | Aggregate (`tok/s`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **1 (Dense Prose)** | **4.55 ms** | **7.48 ms** | 2.99 | **133.65** | **133.71** |
| **1 (Math / Code / JSON)** | — | **3.86 – 4.99 ms** | **4.52 – 5.69** | **200.29 – 259.09** | **200.29 – 259.09** |
| **2** | 5.68 ms | **7.43 ms** | 3.05 | **130.52** | **252.96** |
| **4** | 54.07 ms | 8.15 ms | 3.17 | **121.74** | **432.39** |
| **8** | 12.07 ms | 10.90 ms | 2.85 | **97.43** | **681.17** |
| **16** | 18.34 ms | 15.39 ms | 2.23 | 65.74 | **933.84** |
| **24** | 26.77 ms | 21.42 ms | 2.56 | 47.68 | **1,061.88** |
| **32** | 21.39 ms | 23.73 ms | 2.51 | 42.63 | **1,267.35** |
