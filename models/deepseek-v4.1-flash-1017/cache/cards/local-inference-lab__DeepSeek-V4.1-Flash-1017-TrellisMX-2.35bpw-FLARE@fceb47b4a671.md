---
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
license: mit
pipeline_tag: image-text-to-text
tags:
- flare
- hyperflare
- vision
- multimodal
- trellismx
- procedural-npk
- e2m1
- e4m3
- mxfp8
- nvfp4
- fp8
- csf
- gb202
- tp2
- tensor-parallel
---

# DeepSeek-V4.1-Flash-1017 Hybrid TrellisMX 2.35 bpw (`TP=2` Multimodal FLARE Core)

This repository publishes a production-signed **Hyperflare (Flare)** multimodal runtime package for **DeepSeek-V4.1-Flash-1017**, compressed to **2.350 bpw Hybrid TrellisMX** (`2.389 bpw` with lossless inline CSF scales) with full-rank Quantization-Aware Distillation (QAD-v5), built to serve the full **384-expert/layer** model (zero expert pruning) with **full multimodal Vision enabled** on **two 96 GB NVIDIA SM120 GPUs** (`2× RTX PRO 6000 Blackwell`).

> **Runtime package only:** This repository publishes the signed Flare runtime core on the [`gb202`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-2.35bpw-FLARE/tree/gb202) revision. Raw quantized checkpoints and quantization scripts are not published here. Flare is NVIDIA's native Rust inference runtime (no Python, no runtime compilation); Transformers, vLLM, SGLang, and llama.cpp cannot load this format.

### Highlights (`gb202` — 2× RTX PRO 6000 Blackwell 96 GB, TP=2, Multimodal Vision Enabled)

- **Sealed FP64 B200 KLD (`128 × 8,192`):** **`0.106979`** (`Top-1 = 90.34%`) — **-15.4% lower KLD** than prior 2.25 bpw TP=2 baselines (`0.1264`), and lower than pre-QAD 4-card K4 (`0.1097`) on only 2 GPUs.
- **Sealed FP64 B200 KLD (`512 × 2,048`):** **`0.067734`** (`Top-1 = 91.10%`) — **-14.3% lower KLD** than 2.25 bpw TP=2 (`0.0790`).
- **Full Multimodal Vision Enabled:** Native DeepSeek-V4.1 Vision encoder + spatial aligner (`--image-concurrency 1`, patch graphs `576 / 1,152 / 2,304 / 4,608 / 9,216`) live-verified end-to-end on OpenAI `/v1/chat/completions` image inputs (`shapes/colors/OCR` + `bar-chart reasoning` in `0.18 s`).
- **Peak Serving Throughput (`5,120`-token prefill chunks):** up to **`29,241 tok/s`** cold prefill (RAM Engram) / **`27,762 tok/s`** (Disk Engram), **`341.8 tok/s`** per-user `C=1` decode (RAM) / **`325.1 tok/s`** (Disk), and **`971.6 tok/s`** aggregate `C=16` decode (Disk) / **`957.9 tok/s`** (RAM).
- **Large On-GPU KV Pool:** **`11.2 GiB` (`6,670,080` KV tokens · `52,110` KV pages · `1,577` shared snapshot slots)** across 2× 96 GB (`88.18–88.20 GiB/rank` fixed, `88.85–88.87 GiB/GPU` loaded) with a `1,048,576`-token context limit.
- **Standard Flare Compatibility:** Built on unmodified upstream `NVIDIA/hyperflare-inference@main` (`v0.6.0`) and verified directly with the public `ghcr.io/local-inference-lab/flare:release` container image — no custom Flare binary required.

---

## Quick Start (`gb202`, 2× 96 GB SM120 GPUs)

### Run with Docker (Disk Engram — ~70–150 GiB host RAM)

```sh
docker run --pull=always --rm -it \
  --gpus '"device=0,1"' --ulimit memlock=-1:-1 \
  --security-opt seccomp=unconfined \
  -p 127.0.0.1:8000:8000 \
  -v flare-home:/home/flare \
  ghcr.io/local-inference-lab/flare:release \
  run local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-2.35bpw-FLARE \
  --revision gb202 --filename model.safetensors \
  --gpus 0,1 --max-concurrency 16 --mtp-draft-tokens 7 \
  --mtp-adaptive-verification --mtp-max-verification-token-budget 64 \
  --mtp-adaptive-verification-alpha 1.0 --scheduler-policy balanced \
  --embedding-table-storage disk --embedding-table-cache-size 112G \
  --prefix-cache-memory 32G --kv-cache-limit memory \
  --host 0.0.0.0 --port 8000
```

### Run with RAM Engram (hosts with `>= 320 GiB` host RAM)

Replace `--embedding-table-storage disk --embedding-table-cache-size 112G` with `--embedding-table-storage ram` (and omit `--security-opt seccomp=unconfined`) for maximum short-prompt TTFT and **`29.2k tok/s`** prefill.

See the [`gb202` branch README](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-2.35bpw-FLARE/blob/gb202/README.md) for native `flare run`, download-only commands, multimodal API examples, full hardware requirements, and detailed serving telemetry.

---

## Official FP64 B200 KLD Evaluation

Evaluated directly from the merged on-disk checkpoint and lossless-CSF TP=2 sidecars in exact **FP64 full-vocabulary arithmetic** (`129,280` vocab) against the sealed B200 teacher logits published by Brandon M. Music (`brandonmusic/DeepSeek-V4.1-Flash-1017-Teacher-Logits`, rev `68379d81e1d7c4fd7569b8499adc3ff7c7179362`):

| Model / Configuration | `windows-8192` KLD (`128×8K`) | `windows-8192` Top-1 | `windows-8192` `p99 / p99.9` | `cuts-2048` KLD (`512×2K`) | `cuts-2048` Top-1 | On-GPU KV (`2×96 GB`) |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: |
| **This Release (`2.350 bpw` Hybrid TrellisMX + Full-Rank QAD-v5, TP=2 + Vision)** | **`0.106979`** (`[0.0826, 0.1333]`) | **`90.34%`** | **`1.845 / 4.622`** | **`0.067734`** (`[0.0621, 0.0736]`) | **`91.10%`** | **`11.2 GiB` · `6.67M` tok** |
| Brandon Music `tr3-qec-flare` (`2.25 bpw` pure E2M1, rank-32 LoRA, TP=2) | `0.1264` (`[0.1001, 0.1582]`) | `89.51%` | `2.10 / 5.44` | `0.0790` | `90.68%` | `12.0 GiB` · `6.77M` tok |
| **Delta vs 2.25 bpw TP=2** | **`-0.0194` (`-15.4%`)** | **`+0.83 pp`** | **`-12.2% / -15.0%`** | **`-0.0113` (`-14.3%`)** | **`+0.42 pp`** | `6.67M` KV w/ `5K` chunks + Vision |
| *Reference: 3-card K3 (pre-QAD, 3×96 GB)* | *`0.1300`* | *—* | *—* | *`0.0664`* | *—* | *3× 96 GB* |
| *Reference: 4-card K4 (pre-QAD, 4×96 GB)* | *`0.1097`* | *—* | *—* | *`0.0498`* | *—* | *4× 96 GB* |

### 11-Domain KLD Breakdown (Sealed B200 FP64 Full Eval)

| Domain | `windows-8192` KLD | `cuts-2048` KLD |
| :--- | ---: | ---: |
| `longctx` | `0.008323` | `0.015386` |
| `chat_if` | `0.025032` | `0.040798` |
| `code` | `0.026076` | `0.035530` |
| `math` | `0.027297` | `0.028452` |
| `multilingual` | `0.028596` | `0.043045` |
| `science` | `0.032462` | `0.039548` |
| `safety` | `0.049371` | `0.056972` |
| `legal` | `0.059965` | `0.068387` |
| `pretrain` | `0.092732` | `0.097041` |
| `swe` | `0.197522` | `0.084802` |
| `agentic` | `0.423465` | `0.185955` |
| **Overall Mean (Median)** | **`0.106979` (`0.00557`)** | **`0.067734` (`0.00830`)** |

---

## Measured Serving Performance (`2× RTX PRO 6000 Blackwell 96 GB`, TP=2, Vision Enabled)

Measured live over the signed Flare `v0.6.0` server (`NVreg_EnablePCIERelaxedOrderingMode=1`, `--max-concurrency 16 --mtp-draft-tokens 7 --mtp-adaptive-verification --mtp-max-verification-token-budget 64 --scheduler-policy balanced`, **`5,120`-token prefill chunks**, `--image-concurrency 1`):

| Workload | Disk Engram (`112G` row cache + lookahead) | RAM Engram (`>= 320 GiB` host RAM) | Notes |
| :--- | ---: | ---: | :--- |
| **Cold Prefill `2.9K` tok** | `11,046 tok/s` (`0.26 s` TTFT) | **`19,659 tok/s`** (`0.15 s` TTFT) | `0%` prefix-cache reuse |
| **Cold Prefill `5.7K` tok** | `13,059 tok/s` (`0.44 s` TTFT) | **`23,108 tok/s`** (`0.25 s` TTFT) | `0%` prefix-cache reuse |
| **Cold Prefill `11.4K` tok** | `20,924 tok/s` (`0.55 s` TTFT) | **`26,258 tok/s`** (`0.44 s` TTFT) | `0%` prefix-cache reuse |
| **Cold Prefill `22.8K` tok** | `25,425 tok/s` (`0.90 s` TTFT) | **`28,532 tok/s`** (`0.80 s` TTFT) | 5 chunks |
| **Cold Prefill `45.5K` tok** | `26,760 tok/s` (`1.70 s` TTFT) | **`29,241 tok/s`** (`1.56 s` TTFT) | Disk reaches 92% of RAM |
| **Cold Prefill `91.1K` tok** | `27,762 tok/s` (`3.28 s` TTFT) | **`28,817 tok/s`** (`3.16 s` TTFT) | Disk reaches 96% of RAM |
| **Cold Prefill `166.8K` tok** | `27,538 tok/s` (`6.06 s` TTFT) | **`27,953 tok/s`** (`5.97 s` TTFT) | Disk reaches 99% of RAM |
| **Decode `C=1` (per-user / agg)** | `325.1` / `307.2 tok/s` (`47.5 ms` TTFT) | **`341.8`** / `320.8 tok/s` (`50.7 ms` TTFT) | DSpark MTP-7 adaptive |
| **Decode `C=4` (agg / per-user)** | **`563.6`** / `180.1 tok/s` | `528.7` / `175.4 tok/s` | — |
| **Decode `C=8` (agg / per-user)** | **`720.5`** / `118.5 tok/s` | `703.1` / `117.0 tok/s` | — |
| **Decode `C=16` (agg / per-user)** | **`971.6`** / `82.8 tok/s` | `957.9` / `83.7 tok/s` | — |
| **Server Startup / KV Pool** | `87 s` · **`11.2 GiB` (`6.67M` KV tok)** | `106 s` · **`11.2 GiB` (`6.67M` KV tok)** | `1,577` shared snapshot slots |

> **Why `5,120`-token prefill chunks?** We benchmarked both `5,120` and `4,096` chunks with Vision enabled on `2× 96 GB`. Dropping from `5,120` to `4,096` only added `+0.4 GiB` (`+262K` KV tokens, `+3.9%`: `11.2 -> 11.6 GiB`), while losing **`-2,004 tok/s` (`-6.9%` to `-7.4%`)** on peak prefill (`29,241 -> 27,237 tok/s` RAM, `27,762 -> 25,706 tok/s` Disk) and `-20` to `-36 tok/s` on decode. `5,120` is the clean Pareto optimum.

### Live End-to-End Verification (Signed Core, Zero Accuracy Regression)
- **Multimodal Vision E2E (`image_url` PNGs):** `12 / 12` (**100.0%**) — geometric shape/color ordering + OCR transcription (`0.88 s`) and bar-chart value extraction + arithmetic reasoning (`0.18 s`).
- **Long-Context Needle Recall (`8K / 24K / 48K`):** `24 / 24` (**100.0%**)
- **Long-Context `64K / 96K` + Code Trace + K2 + Ultra Math (`quant_torture`):** `40 / 40` (**100.0%**)
- **Niche Precision (`36` tasks):** `36 / 36` (**100.0%**)
- **Agentic SWE (`16` multi-file repos):** `15–16 / 16` (`16/16` public tests, `0` edit mismatches)
- **Hard Reasoning (`15` math + `15` algo):** `28 / 30` (**93.3%**)
- **Live Top-5 Token Agreement vs Native MXFP4 TP=4 (`146` probes):** **`97.3%`** (vs `92.5%` on 2.25 bpw TP=2)

---

## How This Model & Runtime Were Built

### 1. Quantization & Full-Rank QAD-v5 Pipeline
Built on top of [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (MIT) and Brandon M. Music's **TrellisMX** procedural NPK format:
- **Hybrid 4-Rate TrellisMX Alphabet (`2.350 bpw` raw / `2.389 bpw` lossless inline CSF):** Exact Multiple-Choice Knapsack (MCKP) allocation across all `40 × 384 = 15,360` routed experts (`k2 = 9,328`, `p25 = 3,012`, `k3 = 2,170` using `E2M1` with pregain `1.40`, plus `k4 = 850` using higher-precision `E4M3`), quantized via H128 + Viterbi/LDLQ (`alpha_max=0.75, denom=256, percdamp=0.30`) with zero expert pruning.
- **Zero-VRAM-Overhead `[1, 32]` MXFP8 Dense Carriers:** Upgrades trainable attention (`wq_b, wkv, wo_a, wo_b`) and `shared_experts` from `[32, 32]` to `[1, 32]` per-row UE8M0 blocks (`32×` finer scale granularity; `0 B` extra resident VRAM because Hyperflare expands `[32, 32]` into `[1, 32]` during packing).
- **Full-Rank MXFP8-STE + 5-Scale QAD-v5 (`100.66M` tokens):** Replaces rank-32 LoRA with direct full-rank Straight-Through Estimation over `~7.0B` non-routed parameters plus all 5 coupled Hadamard-boundary scales (`gate_svh, up_svh, down_suh, gate_up_suh, down_svh`) under a two-wave curriculum (`50.33M` Wave 1 at `33%` `8K` + `50.33M` Wave 2 at `67%` `8K` with gentle router, DSA indexer, and source `attn_norm` refinement) using exact `(K+1)`-bucket tail-exact sparse KL distillation, while preserving full Vision encoder & aligner weights (`0.904 GiB/rank`), DSpark MTP, and DSA components. All 3 MTP draft layers (`mtp.0..2`) stay in native MXFP4 + lossless CSF, the draft LM head uses an NVFP4 copy (target keeps full BF16 + FP32 logits), and the Markov head runs in FP8 with TP=2 vocabulary-parallel sampling.

### 2. Build Compute, Duration & Estimated Energy
Built end-to-end on a **32-GPU cluster (`2× 16 NVIDIA RTX PRO 6000 Blackwell`, `96 GiB` VRAM / `600 W` TDP each, InfiniBand)** in **`~18.4 hours` wall-clock** (**`~553 GPU-hours`**, estimated **`~260–320 kWh`** total cluster energy including hosts & interconnect):

| Stage | Wall-Clock | GPU-Hours | Summary |
| :--- | ---: | ---: | :--- |
| **Calibration & Quantization** | `~2.5 h` | `~72 GPU-h` | Hessians, MCKP allocation & encoding all `15,360` experts |
| **Teacher Logits (`100.7M` tok)** | `~2.1 h` | `~67 GPU-h` | Two disjoint waves (`50.3M` + `50.3M` tokens) |
| **Full-Rank QAD-v5 (`100.7M` tok)** | `~12.7 h` | `~405 GPU-h` | Wave 1 (`6.5 h`, `4K/8K`) + Wave 2 (`6.2 h`, long-context `8K`) |
| **FP64 Eval & FLARE Export** | `~1.0 h` | `~9 GPU-h` | Full B200 FP64 eval (`25 m`) + SM120 Vision export & signing (`37 m`) |
| **Total** | **`~18.4 h`** | **`~553 GPU-h`** | **Estimated energy: `~260–320 kWh`** |

### 3. SM120 P8 Kernel Roofline, GDDR7 Traffic & Vision Autotuning Optimizations
Starting from Brandon M. Music's SM120 P8 MoE runtime (`local-inference-lab/flashinfer#69`), we merged cleanly onto upstream `main` and pushed the P8 kernels to the SM120 hardware rooftop (`-4.4%` to `-16.2%` across `M = 1..8192`, verified `FP64 cos >= 0.9999997`, `max_abs <= 1 BF16 ULP`, zero precision loss):
- **Bit-exact SM120 E2M1 decode & native `e2m1` QMMA:** `HMUL2(0x3d9a) + HFMA2(0x8f78) + cvt.rn.satfinite.e2m1x2.f16x2` (`0/65,536` diffs) and packed E2M1 producers.
- **Register-direct inline 1-bit CSF decode (`flashinfer#191`) + `K8` H128 factoring (`6× -> 1×`) + `K0` 940-CTA cap.**
- **Producer-overlapped prefill decode** in `K4`/`K6` at SM120's physical `168` reg/thread ceiling (`64,512 / 65,536` registers/SM).
- **Decode `K1 split_k = 10` (`M=1`) / `5` (`M=2`):** Compile-time specialized `grid = 540` CTAs (`M=1`: `63.5 -> 53.2–55.3 us`, `M=2`: `86.0 -> 73.7 us`).
- **`L2::evict_first` on streaming Trellis weight loads (`cp.async.cg.shared.global.L2::cache_hint`):** Cuts `-108.8 MB/layer` (`-4.35 GB / 40L`) of L2-thrashing GDDR7 traffic at `M=4096` with `0` extra registers.
- **Single-tile-only (`nt == 1`) cold-M16 offload:** Eliminates `-964.6 MB/layer` (`-38.58 GB / 40L`) of duplicate `w13 + w2` GDDR7 weight reloads at `M=8192` and on skewed hot experts at `M=4096/6144`.
- **Vision `varlen` attention register-spill pruning (`b12x`):** Caps default autotune candidates at `tile_m * (tile_n + v_width) <= 256 * 128`, eliminating `3.9×`-slower spilled tiles (`tile_m=128, tile_n >= 208` on `head_dim=64`) that previously leaked `+352 MB` of permanent CUDA context local-memory stack during Vision export.
- **Live E2E `nsys` memory-copy audit:** Confirmed `0` `cudaMemcpyDtoD`, `0` `cudaMemset`, and `<0.55%` (prefill) / `<0.10%` (decode) total HtoD+DtoH copy overhead.

### 4. Open-Source Stack Revisions
- **Flare / Helios (`NVIDIA/hyperflare-inference`):** Unmodified upstream `main` (`v0.6.0`, commit `f705086b`) — no Helios patches required.
- **FlashInfer (`local-inference-lab/flashinfer`):** `main` + [PR #222](https://github.com/local-inference-lab/flashinfer/pull/222) (includes [PR #69](https://github.com/local-inference-lab/flashinfer/pull/69) base TrellisMX P8 runtime + hybrid alphabet + SM120 OPT `#1–#6` + `varlen` register-spill fix).
- **Recipes (`local-inference-lab/hyperflare-recipes`):** `main` + [PR #162](https://github.com/local-inference-lab/hyperflare-recipes/pull/162) (TP=2 TrellisMX sidecar loader, `(1,32)` `wo_mxfp8`, and `vocabulary_sampling` fix).

---

## Credits & Attribution

This release builds directly on foundational open-source work from the community — see [`CREDITS.md`](CREDITS.md) for complete attribution:
- **Base model:** **DeepSeek** — [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (MIT License).
- **TrellisMX format, procedural NPK codec, base SM120 P8 runtime & sealed B200 KLD evaluation benchmark:** **Brandon M. Music (`brandonmusic`)** — TrellisMX procedural NPK design, base SM120 P8 MoE runtime ([`local-inference-lab/flashinfer#69`](https://github.com/local-inference-lab/flashinfer/pull/69)), and sealed FP64 B200 teacher logits ([`brandonmusic/DeepSeek-V4.1-Flash-1017-Teacher-Logits`](https://huggingface.co/datasets/brandonmusic/DeepSeek-V4.1-Flash-1017-Teacher-Logits), compute donated by Lambda).
- **Serving runtime & `b12x` / CSF foundations:** **NVIDIA Hyperflare** (`NVIDIA/hyperflare-inference`), **Local Inference Lab** (`b12x` SM120 kernels, lossless inline CSF expert scale compression, and `hyperflare-recipes` contributors including Luke Alonso and Martin Vit).
- **Foundational trellis/codebook & quantization work:** **ExLlamaV3** (`turboderp-org/exllamav3`, MIT License), **QTIP** (Tseng et al., NeurIPS 2024), **QuIP#** (Tseng et al., ICML 2024), **QSRT/KQuant** (Luke Alonso), **GPTQ**, **QuaRot**, **SpinQuant**, and the **OCP Microscaling (MX)** specification.
