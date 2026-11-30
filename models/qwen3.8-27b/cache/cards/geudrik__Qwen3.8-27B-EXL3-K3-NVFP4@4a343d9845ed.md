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

> **Status & Methodology Notes (2026-11-30):**
> - **BF16-sourced interior MLPs:** Unlike our earlier MoE checkpoints, interior SwiGLU MLPs (`L4..L55`, 52 layers) were quantized directly from **`Qwen/Qwen3.8-27B` (BF16)** with BF16 forward-pass activations.
> - **Known methodological limitations:**
>   1. **Unmeasured full-vocabulary KLD:** Zero teacher-forced `KL(P_BF16 || P_quant)` measurements exist yet against `Qwen/Qwen3.8-27B` (BF16) or `nvidia/Qwen3.8-27B-NVFP4`.
>   2. **Diagonal `down_proj` weighting (not full-rank LDLQ):** `gate_proj` and `up_proj` used full-rank FC1 Block-16 LDLQ (`H_fc1`), while `down_proj` used **diagonal importance-weighted rounding** (`H_fc2_diag`, which has zero off-diagonal LDLQ feedback).
>   3. **Custom encoder & flat `K3` interior:** Packed with a custom GPU `beam_width=8` trellis encoder not yet benchmarked against reference `exllamav3` Viterbi encoding, using a flat `K3` interior schedule without per-projection (`gate+up` vs. `down_proj`) bitrate allocation.
>   4. **Benchmark sampling caveat:** All `T=1.0` downstream evaluations below are **single-sample (`avg@1`)** and cannot substitute for full-vocabulary BF16 KLD. `DFlash2` `200–259 tok/s` speeds reflect structured math/code/JSON prompts (dense prose runs `133.7 tok/s`), and `240k` long-context checks apply specifically to this hybrid GDN/QSA architecture.

Hybrid **SM120 Blackwell** mixed-precision checkpoint combining:
- **`Qwen/Qwen3.8-27B` (BF16)** interior SwiGLU MLPs (`L4..L55`, **52 layers**) quantized to **`b12x` native dense `EXL3-K3` (`lut_e4m3`, 3-bit Trellis)** with streaming BF16-activation FC1 Block-16 LDLQ, `down_proj` diagonal importance-weighted rounding (`H_fc2_diag`), closed-form Hessian-weighted scale refit, and **shared input Hadamard rotations (`gate_proj.suh == up_proj.suh`)** for fused `gate_up [34816, 5120]` execution.
- **`nvidia/Qwen3.8-27B-NVFP4`** calibrated **boundary `NVFP4` MLPs** (`L0..L3` + `L56..L63`, **12 layers**), **calibrated tensor-FP8** full & linear-attention projections, **`NVFP4` `lm_head`**, and **BF16** norms, embeddings, GDN recurrence parameters, and `model.visual.*` tower.

## Architecture & Serving Summary

| Property | Value |
| :--- | :--- |
| Architecture | `Qwen3_5ForConditionalGeneration` (64 layers: 48 GatedDeltaNet + 16 Full Attention, `H=5120`, `I=17408`) |
| Schedule | `qwen38_27b_k3_52_nvfp4_12` (52× `EXL3-K3` `lut_e4m3` + 12× `NVFP4` boundary MLPs) |
| Calibration | `64 × 1024 = 65,536` tok streaming BF16 activations (`H_fc1` full-rank LDLQ + `H_fc2_diag` diagonal importance weighting), custom GPU `beam_width=8` (`1,010.5s` on single RTX PRO 6000) |
| Mean Activation-Weighted Rel Error (`L4..55`) | `gate=0.0972`, `up=0.1320`, `down=0.1846` *(unweighted Frobenius `0.2335 / 0.2332 / 0.2075`; note: `down_proj` sees post-SwiGLU activations, so error values are not directly comparable across projections)* |
| Total Checkpoint Payload | **`17.99 GiB`** (`19.32 GB` decimal / `19,321,433,480` bytes across `5` shards — `-11.9%` vs. `20.42 GiB` NVFP4 donor) |
| Native SM120 Execution (`hyperflare-recipes`) | Decode & Speculative Verify (`M < 256`): Split-K `b12x.gemm.trellis_linear` + CuTeDSL `H128`; Prefill (`M >= 256`): Lossless one-shot `lut_e4m3 -> FP8 E4M3` + `mxfp8_mm_bases` |
| Speculative Decoding | `incoai/Qwen3.8-27B-DFlash2` (`dflash2`, width-8 verification / `--mtp-draft-tokens 7`) |
| Conversion Receipt | [`conversion_receipt.json`](conversion_receipt.json) |

## Accuracy Evaluation vs `nvidia/Qwen3.8-27B-NVFP4` & `Qwen/Qwen3.8-27B` (BF16)

Evaluated live on `flare run` (`SM120` GPU 0, `DFlash2` width-8 speculation) using the `nvidia/Qwen3.8-27B-NVFP4` evaluation settings (`temperature=1.0`, `top_p=0.95`, `max_tokens=65536`, `reasoning_effort="xhigh"`, `262,144` context limit, single-sample `avg@1`):

| Benchmark | `Qwen3.8-27B` BF16 | `nvidia/Qwen3.8-27B-NVFP4` | `Qwen3.8-27B-EXL3-K3-NVFP4` (Ours) | Notes |
| :--- | ---: | ---: | :--- | :--- |
| **IFBench** (`300` items) | `80.07` | `78.93` | **`77.00`** *(strict prompt)* / **`79.00`** *(loose prompt)* / `78.78` *(strict inst)* | Official AllenAI verifier (`95% CI [71.91, 81.40]`) |
| **GPQA Diamond** (`198` items) | `88.92` | `88.01` | **`86.87`** (`172/198`, Physics `95.35`) | `95% Wilson CI [81.46, 90.88]` (`0` errors / `0` unparseable) |
| **MMMU-Pro** (`1,730` vision items) | `75.14` *(composite)* | `74.86` *(composite)* | **`72.31`** *(Vision-only, `1,251/1,730`)* | Screenshot-only `vision` split (`95% CI [70.16, 74.37]`) |
| **SciCode** (`65` problems / `288` substeps) | `47.93` *(w/ bg)* | `48.41` *(w/ bg)* | **`31.60`** subproblem / **`4.62`** main *(without bg)* | Strict `without_background` mode (`test_data.h5`; not directly comparable to `with_background` ref) |
| **Long-Context (`16k–240k`)** | — | — | Needles **`48/48`**, Multi-hop/ledger **`10/10`**, Coherence **`3/3`**, **`AA-LCR` v1.1 `20/30` (`66.7%`)** | `5,238 tok/s` prefill & `201.5 tok/s` decode @ `240k` (`150–152 tok/s` prose synthesis) |

## Measured SM120 Hyperflare Serving Performance (1× RTX PRO 6000 Blackwell, 96 GiB)

Exported as a 150-graph native Hyperflare core (`gb202-tp1-202611262132`: `12,269` CUDA functions, `403.90 MiB` cubin, **`24.38 GiB`** loaded GPU footprint including `DFlash2` draft + vision + CUDA graphs; **`7.9s` cold boot**; **`70.07 GiB` cache budget → `2,107,392` KV tokens + `371` shared GDN snapshot slots**):

### SSE Streaming Concurrency Sweep (`C = 1..32`, `max_tokens = 512`, `DFlash2` width-8)

| Conc (`C`) | Warm TTFT p50 | Cold TTFT p50 | Warm Eff ITL p50 | Cold Eff ITL p50 | Warm `DFlash2` Tok/Step | Warm Per-Stream (`tok/s`) | Warm Aggregate (`tok/s`) | Cold Aggregate (`tok/s`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1 (Dense Prose)** | **4.55 ms** | 81.73 ms | **7.48 ms** | 7.67 ms | 2.99 | **133.65** | **133.71** | 127.86 |
| **1 (Math / Code / JSON)** | — | — | **3.86 – 4.99 ms** | — | **4.52 – 5.69** | **200.29 – 259.09** | **200.29 – 259.09** | — |
| **2** | 5.68 ms | 84.57 ms | **7.43 ms** | 7.68 ms | 3.05 | **130.52** | **252.96** | 246.14 |
| **4** | 54.07 ms | 360.43 ms | 8.15 ms | 9.04 ms | 3.17 | **121.74** | **432.39** | 359.56 |
| **8** | 12.07 ms | 740.99 ms | 10.90 ms | 11.52 ms | 2.85 | **97.43** | **681.17** | 582.35 |
| **16** | 18.34 ms | 1,702.28 ms | 15.39 ms | 15.64 ms | 2.23 | 65.74 | **933.84** | 756.94 |
| **24** | 26.77 ms | 2,600.44 ms | 21.42 ms | 19.64 ms | 2.56 | 47.68 | **1,061.88** | 878.67 |
| **32** | 21.39 ms | 2,559.21 ms | 23.73 ms | 24.13 ms | 2.51 | 42.63 | **1,267.35** | 988.45 |

## Reproducibility

- **Hardware:** `1× NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`97,887 MiB`, SM120, CUDA `13.4`, Driver `615.71.09`)
- **Hyperflare stack:**
  - *Original core export (`gb202-tp1-202611262132`):* `flashinfer@360215ab`, `hyperflare-inference@5e48e0f6`, `hyperflare-recipes@7b2f3fe`
  - *Current consolidated fix branches (pushed 2026-11-30):* `geudrik/flashinfer` `feat/b12x-trellis-w4a8-exlr8` @ `ca366465`, `geudrik/hyperflare-inference` `feat/trellis-exl3-exlr8-a8` @ `5e48e0f6`, `geudrik/hyperflare-recipes` `feat/glm53-dsa-trellis-a8` @ `02287b3`

```bash
# 1. Export native Hyperflare TP1 core (bundles DFlash2 draft + vision)
hyperflare-recipes export /path/to/Qwen3.8-27B-EXL3-K3-NVFP4 \
  --gpus 0 --repo-id geudrik/Qwen3.8-27B-EXL3-K3-NVFP4

# 2. Serve with DFlash2 speculative decoding (width-8)
flare run /core --gpus 0 --host 0.0.0.0 --port 8000 \
  --max-concurrency 32 --mtp-draft-tokens 7 --scheduler-policy throughput \
  --kv-cache-limit memory

# 3. Run IFBench / GPQA Diamond via official verifiers
python run_nvidia_roster.py --base-url http://127.0.0.1:8000 --model Qwen3.8-27B \
  --tasks ifbench gpqa_diamond --concurrency 32 \
  --temperature 1.0 --top-p 0.95 --reasoning-effort xhigh --max-tokens 65536 --timeout 3600
```
