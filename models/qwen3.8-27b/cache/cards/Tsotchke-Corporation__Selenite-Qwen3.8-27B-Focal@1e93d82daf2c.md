---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
tags:
  - georefine
  - selenite
  - focal
  - research-preview
  - quantization
  - multimodal
  - vision-language
  - vllm
  - mtp
  - qwen3.8
library_name: vllm
pipeline_tag: image-text-to-text
---

# Selenite-Qwen3.8-27B-Focal (Research Preview) — Qwen3.8-27B in 7.85 GiB on disk

<p align="left">
  <img src="https://img.shields.io/badge/Release-Research%20Preview-f59e0b?style=flat-square" alt="Research Preview" />
  <img src="https://img.shields.io/badge/2--Shard%20Disk-7.8548%20GiB%20(8.43%20GB)-0ea5e9?style=flat-square" alt="2-Shard Size 7.8548 GiB" />
  <img src="https://img.shields.io/badge/Tier--1%20Top--1-84.92%25%20(%2B8.97%20pp)-10b981?style=flat-square" alt="Tier-1 Top-1 84.92%" />
  <img src="https://img.shields.io/badge/Vision-GLC--UNI1%20BF16--Source-10b981?style=flat-square" alt="GLC-UNI1 BF16-Source Vision" />
  <img src="https://img.shields.io/badge/Runtime-vLLM%200.35.0%20%2B%20georefine--runtime%203.9.1-6366f1?style=flat-square" alt="vLLM 0.35.0 + georefine-runtime 3.9.1" />
  <img src="https://img.shields.io/badge/License-Apache%202.0-64748b?style=flat-square" alt="Apache 2.0" />
</p>

Selenite-Qwen3.8-27B-Focal is a sub-8 GiB on-disk compressed multimodal checkpoint of [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0), built with **GeoRefine Focal-E8** by [Tsotchke Corporation](https://tsotchke.org). The released weights are the Round-2 OPD checkpoint, exported before the separate Round-2 GRPO phase (distillation only, no RL). It is part of the [Selenite-Qwen3.8-27B-Focal Collection](https://huggingface.co/collections/Tsotchke-Corporation/selenite-qwen38-27b-focal-6b3813e4127ebc96c61b6a05) and documented in our [Bonsai fidelity study (not affiliated with Prism ML)](https://github.com/Tsotchke-Corporation/bonsai-fidelity-study/blob/main/BONSAI25_FOCAL.md).

> **Caveats.** Selenite-Focal is lossy and trained by distillation only (no RL). Against `Ternary-Bonsai-2.5-27B` (6.39 GiB `PTQ1_0-mtp` at ≤32k; 7.15 GiB text-only `Q2_0` at 63.5k), single seed (`n=1`):
> - **Parent fidelity (32,704 tokens):** Top-1 parent token agreement is **84.92% vs. 75.95%** (+8.97 pp). Forward KL is 0.22919 renormalized cached top-64 (0.19914 raw top-64) alongside Bonsai-2.5's 0.52967 live full-vocabulary KL; these are different estimators, so we do not quote a ratio.
> - **Downstream scoreboard (2 ahead, 7 behind):** Ahead on ChartQA-200 (+5 items, +2.50 pp) and IFEval non-thinking (+18 prompts, +3.33 pp), both within single-seed variance. Behind on IFEval thinking (−3 prompts), MMLU-570 (−10), GPQA Diamond (−10), and competition math (3–8 problems per set). Focal generates nearly twice as many tokens on hard math and hits completion caps more often; several truncated traces end in repetition loops (`presence_penalty` was not set in the harness).
> - **SAE rare-feature gate (matched ~131k FP32, `TF32=False`):** Neither model passes our 0.975 gate (**0/63 deciding layers each**; L64 telemetry only). Medians tie (0.78686 Focal vs. 0.78673 Bonsai-2.5); Bonsai-2.5 leads on mean (0.79822 vs. 0.78134), min (0.69666 vs. 0.60717), L64 (0.55186 vs. 0.44424), and 40 of 63 layers.
> - **Disk vs. VRAM:** 7.8548 GiB (8.43 GB) is two-shard disk size; the smallest measured VRAM footprint under a simulated memory cap on Blackwell is 14.54 GiB at 8k context. Even with `GLC-UNI1` lossless-packed BF16-source vision weights (333 tensors), end-to-end multimodal outputs still pass through the lossy language backbone.

**Key specs:**
- **On-disk footprint:** **7.8548 GiB** (8.43 GB; 8,434,042,416 B across 2 unified safetensors shards: 4,500,130,777 + 3,933,911,639 B) — 84.82% smaller than the 51.75 GiB (55,563,118,992 B) BF16 parent shards (2.43 bits/element across 27.78B total elements including vision and MTP-1, or 2.47 normalized to 27.36B).
- **Contents:** Focal-E8 language backbone + 172 rank-32 residual LoRAs + `GLC-UNI1` lossless-packed BF16-source vision weights (333 tensors) + preserved MTP-1 speculative head (`manifest SHA ee2b2baf1902`).
- **Measured serving (RTX PRO 6000 Blackwell, stock `vLLM 0.35.0`, MTP-1 on):** 84.46 tok/s `B=1` decode at 2k context (`1/TPOT` median of 2 runs, default embed, 10.65 GiB reported weights) and 79.54 tok/s with `GEOREFINE_COMPRESSED_EMBED=1` (8.87 GiB reported weights); full 6-cell grid with TTFT and `B=8` scaling below.

**Sibling releases ([Collection](https://huggingface.co/collections/Tsotchke-Corporation/selenite-qwen38-27b-focal-6b3813e4127ebc96c61b6a05)):** [Selenite-Qwen3.8-27B-Abliterated-Focal](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Focal) (7.8910 GiB, 5-stage MPOA rank-16 SVD) · [Selenite-Qwen3.8-27B-Focal-GGUF](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Focal-GGUF) (7.634 GiB base / 8.677 GiB std VLM for [georefine-llamacpp](https://github.com/Tsotchke-Corporation/georefine-llamacpp))

**[Can I run it?](#can-i-run-it) · [Quickstart](#quickstart) · [Serving performance](#measured-serving-performance) · [Benchmarks](#benchmarks) · [Verification receipts](#verification-receipts)**

---

## Can I run it?

| Requirement | Verified Configuration | Notes |
| :--- | :--- | :--- |
| **Tested platform** | Linux x86-64, Python 3.12.3, NVIDIA RTX PRO 6000 Blackwell (96 GB, driver 580.196.07, CUDA 13) | Consumer 12–24 GB desktop cards (RTX 3090/4090/5090) are **not yet benchmarked** end-to-end |
| **Prebuilt wheel targets** | `georefine-runtime==3.9.1` (`x86-64` Linux ELF, binary-only wheel; kernel source in [Tsotchke-Corporation/GeoRefine](https://github.com/Tsotchke-Corporation/GeoRefine)) | Ships precompiled Focal-E8 CUDA kernels for `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_120`; **only `sm_120` was tested here**. macOS/Apple Silicon users should use [Selenite-Qwen3.8-27B-Focal-GGUF](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Focal-GGUF) + [georefine-llamacpp](https://github.com/Tsotchke-Corporation/georefine-llamacpp) |
| **Reported weight footprint (vLLM)** | 8.87 GiB (`GEOREFINE_COMPRESSED_EMBED=1`, MTP-1 on) · 10.65 GiB (default embed, MTP-1 on, logged in `receipts/vllm_profile_r2_mtp1_bf16kv.server.log`) | Startup VRAM also includes activations, CUDA graphs, and hybrid KV cache (64 KiB/tok BF16 GQA KV across 16 layers + 144 MiB/seq FP32 GDN recurrent state across 48 layers) |
| **Simulated memory caps (Blackwell)** | Stock `vLLM 0.35.0` with `--gpu-memory-utilization` on a 96 GB card (`GEOREFINE_COMPRESSED_EMBED=1`, `--max-num-seqs 16`, MTP-1 on; `receipts/vllm_cap_*.receipt.json`) | **16 GB cap (`util=0.17`, 8,192 ctx):** 14.54 GiB (14,894 MiB) sampled once via `nvidia-smi` after one smoke request, 9,681 BF16 KV tokens (~1.18 full 8k contexts), 402 PASS (1.19 s). **24 GB cap (`util=0.25`, 32,768 ctx):** 22.11 GiB (22,638 MiB), 104,605 BF16 KV tokens, 402 PASS (1.19 s). Single-sample post-smoke readings, not peak load RSS. |
| **Supported runtime** | Stock `vLLM 0.35.0` + `georefine-runtime==3.9.1` (Python `>=3.11,<3.15`) | Requires `--trust-remote-code` (executes [`modeling_georefine_selenite.py`](./modeling_georefine_selenite.py)) and `--load-format georefine_packed`. *Provenance note:* cap receipts record `georefine_runtime` 3.8.3 from the patched test venv and abliterated verification records 3.9.0; clean external installs target `georefine-runtime==3.9.1`, which packages the mixed E8+INT8 QKV `q_proj` LoRA loader fix. |
| **Other local runtimes** | Native GGUF via [georefine-llamacpp](https://github.com/Tsotchke-Corporation/georefine-llamacpp) | **Unsupported:** Ollama, LM Studio, upstream `llama.cpp`, MLX |

---

## Quickstart

### 1. Install pinned runtime (`vLLM 0.35.0` + `georefine-runtime==3.9.1`)

```bash
python -m pip install --only-binary=georefine-runtime "vllm==0.35.0" "georefine-runtime==3.9.1"
```

### 2. Serve on stock `vLLM 0.35.0`

**24 GB+ / Blackwell (32k context; raise to `65536` or `131072` on 48–96 GB GPUs for long-CoT reasoning):**
```bash
GEOREFINE_COMPRESSED_EMBED=1 vllm serve Tsotchke-Corporation/Selenite-Qwen3.8-27B-Focal \
  --quantization georefine_focal_e8 \
  --load-format georefine_packed \
  --dtype bfloat16 \
  --mamba-ssm-cache-dtype float32 \
  --attention-backend FLASHINFER \
  --mm-encoder-attn-backend TORCH_SDPA \
  --max-model-len 32768 \
  --trust-remote-code \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1}'
```

*(For 16 GB VRAM trials, a conservative starting point is `--max-model-len 8192 --max-num-seqs 4`; the simulated cap receipts above used `--max-num-seqs 16`. Omit `--kv-cache-dtype fp8` on `vLLM 0.35.0` + `FLASHINFER` hybrid GDN; `--dtype bfloat16` uses BF16 KV cache. `--attention-backend FLASHINFER` is verified on Blackwell; Ampere/Ada users can omit it for automatic backend selection.)*

### 3. Smoke test (`curl` in a second terminal — expected final answer: 402)

```bash
curl -sf http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Tsotchke-Corporation/Selenite-Qwen3.8-27B-Focal",
    "messages": [{"role": "user", "content": "Compute 17 * 23 + 11. Give the final number clearly."}],
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "max_tokens": 512
  }'
```

*(Matches [`generation_config.json`](./generation_config.json) and upstream `Qwen/Qwen3.8-27B` thinking defaults. Use `temperature=0.6` only to reproduce the internal thinking evaluations below.)*

---

## Measured serving performance

Measured directly on this shipped checkpoint (`pack_r2_opd`, 172 rank-32 LoRAs) on **NVIDIA RTX PRO 6000 Blackwell (96 GB)** with stock `vLLM 0.35.0` (`FLASHINFER`, BF16 KV, `--mamba-ssm-cache-dtype float32`, MTP-1 on, 256 output tokens, `temperature=0`, `ignore_eos=true`, unique non-cached prompts, `runs=2`, 54/54 requests succeeded, 0 errors / 0 OOM). In both profiles, `vLLM` preallocated its default KV pool up to `--gpu-memory-utilization` (~86.3 GiB baseline resident VRAM in the JSON summaries); weight footprints below come from the server startup logs.

| Configuration & Cell (`prompt / batch`) | TTFT p50 | TPOT p50 | Per-User Decode (`1/TPOT` p50) | Agg. Output | Prompt Prefill | MTP-1 Accept |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Default embed (10.65 GiB weights)** — `2k / B=1` | 0.55 s | 11.84 ms | **84.46 tok/s** | 71.76 tok/s | 3,618.3 tok/s | 55.0% |
| Default embed — `2k / B=8` | 4.12 s | 30.93 ms | 32.34 tok/s | **162.58 tok/s** | 3,842.5 tok/s | 54.5% |
| Default embed — `8k / B=1` | 2.12 s | 13.38 ms | 74.73 tok/s | 46.28 tok/s | 3,777.5 tok/s | 39.0% |
| Default embed — `8k / B=8` | 13.45 s | 46.70 ms | 21.41 tok/s | 79.25 tok/s | 3,772.0 tok/s | 50.9% |
| Default embed — `16k / B=1` | 4.40 s | 12.82 ms | 78.00 tok/s | 33.40 tok/s | 3,638.4 tok/s | 48.5% |
| Default embed — `16k / B=8` | 24.52 s | 74.78 ms | 13.37 tok/s | 46.15 tok/s | 3,656.4 tok/s | 48.9% |
| **`GEOREFINE_COMPRESSED_EMBED=1` (8.87 GiB weights)** — `2k / B=1` | 0.56 s | 12.57 ms | **79.54 tok/s** | 68.01 tok/s | 3,553.6 tok/s | 55.0% |
| Compressed embed — `2k / B=8` | 4.14 s | 31.07 ms | 32.18 tok/s | **162.50 tok/s** | 3,843.1 tok/s | 55.2% |
| Compressed embed — `8k / B=1` | 2.12 s | 13.79 ms | 72.50 tok/s | 45.39 tok/s | 3,772.4 tok/s | 39.0% |
| Compressed embed — `8k / B=8` | 13.74 s | 45.81 ms | 21.83 tok/s | 77.98 tok/s | 3,768.6 tok/s | 47.7% |
| Compressed embed — `16k / B=1` | 4.40 s | 13.21 ms | 75.71 tok/s | 32.95 tok/s | 3,633.4 tok/s | 48.5% |
| Compressed embed — `16k / B=8` | 24.77 s | 78.39 ms | 12.76 tok/s | 45.59 tok/s | 3,654.1 tok/s | 41.3% |

*(Six-cell mean MTP acceptance: 49.5% default embed, 47.8% compressed embed; raw receipts in [`vllm_profile_r2_mtp1_bf16kv.json`](./receipts/vllm_profile_r2_mtp1_bf16kv.json) and [`vllm_profile_r2_mtp1_compressed_embed_bf16kv.json`](./receipts/vllm_profile_r2_mtp1_compressed_embed_bf16kv.json). Separate end-to-end harness throughput in [`receipts/throughput.json`](./receipts/throughput.json) measured 68.47 / 162.40 / 203.65 tok/s at `c=1/4/8` for 256-token prompts and 55.04 / 133.07 / 155.80 tok/s at `c=1/4/8` for 2,048-token prompts, 6/6 cells PASS.)*

---

## Benchmarks

### 1. Post-export Tier-1 fidelity vs. `Qwen/Qwen3.8-27B` BF16 parent (32,704 tokens)

> **Provenance & estimator note:** Selenite-Focal was evaluated directly from the shipped 2-shard safetensors pack ([`receipts/stage4a_r2_packed.json`](./receipts/stage4a_r2_packed.json), `manifest SHA ee2b2baf1902`, 172/172 LoRAs attached, `TF32=False`) against the cached top-64 teacher logit bank (`teacher_tier1_bank.pt`, SHA `26e9e2fa...`). `Ternary-Bonsai-2.5-27B` ([`receipts/bonsai25_h2h_v2/bonsai25_tier1_receipt.json`](./receipts/bonsai25_h2h_v2/bonsai25_tier1_receipt.json), 64 non-finite `NaN` `efc_ratio` fields normalized to RFC-8259 `null`) was evaluated from an unpacked BF16 copy (per run ledger) using live full-vocabulary forward KL against BF16. Because cached top-64 KL drops tail probability mass outside top-64, it will generally understate full-vocabulary KL; we report both values explicitly and do not quote a ratio. Top-1 parent token agreement (**84.92% vs. 75.95%**, +8.97 pp) is directly comparable. These scores measure the base Focal safetensors checkpoint, not the GGUF or abliterated variants.

| Metric / Domain *(32,704-Token Tier-1 Bank)* | Selenite-Qwen3.8-27B-Focal (7.85 GiB) | Ternary-Bonsai-2.5-27B (Unpacked BF16) | Comparison |
| :--- | ---: | ---: | :--- |
| **Tier-1 Forward KL** *(token-weighted, 32,704 tok)* | 0.22919 nats *(renorm top-64; unwt 0.22223; raw top-64 0.19914)* | 0.52967 nats *(live full-vocab; unwt 0.52337)* | Distinct KL estimators (no ratio quoted) |
| **Top-1 Parent Token Match** *(token-weighted)* | **84.92%** *(unweighted 85.35%)* | 75.95% *(unweighted 76.40%)* | **+8.97 pp** (+8.95 pp unweighted) |
| `wikitext2_test` (12,264 tok) — KL / Top-1 | 0.33356 *(raw 0.27653)* / **78.42%** | 0.62425 / 69.20% | Distinct KL estimators · **+9.22 pp** Top-1 |
| `metamath_heldout` (10,220 tok) — KL / Top-1 | 0.17860 *(raw 0.16745)* / **89.28%** | 0.47483 / 79.95% | Distinct KL estimators · **+9.32 pp** Top-1 |
| `magicoder_heldout` (10,220 tok) — KL / Top-1 | 0.15454 *(raw 0.13795)* / **88.35%** | 0.47103 / 80.05% | Distinct KL estimators · **+8.30 pp** Top-1 |
| **Full WikiText-2 Test PPL** (297,192 tok, `stride=1024`) | 7.5606 *(exact single coverage)* | *(not run on full 297k split)* | Standalone Focal reading; no matched parent or Bonsai full-split baseline here |
| **Non-Thinking MMLU-570** *(Stage-4A protocol)* | 75.79% (432/570) | *(thinking MMLU below)* | Distinct from thinking MMLU (86.67%) |
| **64-Layer FP32 SAE Survival** *(matched ~131k, `TF32=False`)* | 0/63 >= 0.975 (min 0.60717, med 0.78686, mean 0.78134, L64 0.44424, 130,560 tok; 16k probe min 0.59664, mean 0.70998, L64 0.52312) | 0/63 >= 0.975 (min 0.69666, med 0.78673, mean 0.79822, L64 0.55186, 131,070 tok) | **Both fail 0.975 (0/63)**; medians tie; Bonsai-2.5 leads on mean, min, L64, and 40 of 63 layers |

### 2. Downstream benchmarks vs. `Ternary-Bonsai-2.5-27B`

Completion budgets and harness seed (`seed=20261209`, single seed `n=1`) are matched across both sets. Thinking runs requested `temperature=0.6`, `top_p=0.95`, `top_k=20`, with no `presence_penalty` set (upstream `Qwen/Qwen3.8-27B` recommends `temperature=1.0` with `presence_penalty` for repetition control). Note that no uncompressed BF16 parent row was evaluated under this exact arena harness, and Focal vs. Bonsai-2.5 receipts reflect different revisions of the harness (slightly different per-item schemas; `git_sha` is `"unknown"` in both). Identical effective sampling and thinking flags are not independently verifiable from the JSON headers alone — Focal math JSONs record top-level `enable_thinking=false` due to task-specific overrides, and the comparator build/revision mapping below comes from our internal run ledger rather than being embedded in the comparator JSONs. Nine downstream comparator receipts plus one Tier-1 receipt live in [`receipts/bonsai25_h2h_v2/`](./receipts/bonsai25_h2h_v2/). Deltas are exact count-based percentage points (`Focal − Bonsai-2.5`).

- **Non-64k & 32k comparator track (per run ledger):** [`prism-ml/Ternary-Bonsai-2.5-27B-GGUF @ 28a7093cc`](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/tree/28a7093cc25bc151cc2b284c5570f12ce343fdcf) (`PTQ1_0-mtp`, 6.391 GiB with `mmproj-Q8_0`).
- **63.5k math comparator track (per run ledger):** `Ternary-Bonsai-2.5-27B-Q2_0.gguf @ 28a7093cc` (7.146 GiB text-only, no MTP file, no projector, 63,488-token completion cap / 65,536 context) — chosen because Prism ML's `Q2_0` is the closest-size higher-precision GGUF in the same repo evaluated at 63.5k.

| Benchmark & Budget | Bonsai-2.5 Build *(run ledger)* | Ternary-Bonsai-2.5-27B | Selenite-Qwen3.8-27B-Focal (7.85 GiB) | Delta (Focal − Bonsai-2.5) |
| :--- | :--- | ---: | ---: | :--- |
| **ChartQA-200** *(VLM Thinking)* | `PTQ1_0-mtp` 6.391 GiB + `mmproj-Q8_0` | 80.00% (160/200) | **82.50% (165/200)** *(`GLC-UNI1` BF16-source)* | **+2.50 pp** (+5) |
| **google/IFEval** *(541, Non-Think, 1,024 cap)* | `PTQ1_0-mtp` 6.391 GiB | 71.53% (387/541) / 80.10% (668/834) | **74.86% (405/541) / 82.25% (686/834)** *(76 capped)* | **+3.33 pp** prompt / **+2.16 pp** instr |
| **google/IFEval** *(541, Thinking, 16k cap)* | `PTQ1_0-mtp` 6.391 GiB | 85.21% (461/541) / 90.17% (752/834) | 84.66% (458/541) / 88.85% (741/834) *(51 capped)* | −0.55 pp (−3) / −1.32 pp instr |
| **MMLU-570** *(Thinking, 57 subjects, 16k)* | `PTQ1_0-mtp` 6.391 GiB | 88.42% (504/570) | 86.67% (494/570) | −1.75 pp (−10) |
| **GPQA Diamond** *(198, Thinking, 16k)* | `PTQ1_0-mtp` 6.391 GiB | 54.04% (107/198) | 48.99% (97/198) | −5.05 pp (−10) |
| **HMMT Feb 2026** *(32,768 cap)* | `PTQ1_0-mtp` 6.391 GiB | 51.52% (17/33) | 42.42% (14/33; 20 capped) | −9.09 pp (−3) |
| **AIME 2026** *(32,768 cap)* | `PTQ1_0-mtp` 6.391 GiB | 70.00% (21/30) | 53.33% (16/30; 12 capped) | −16.67 pp (−5) |
| **AIME 2026** *(63,488 cap)* | `Q2_0` 7.146 GiB *(text-only)* | **86.67% (26/30)** · 4 capped · 16,383.5 med tok (17,948 upper-med) | 66.67% (20/30; 7 capped; 30,024.5 med tok, 33,599 upper-med) | −20.00 pp (−6) |
| **HMMT Feb 2026** *(63,488 cap)* | `Q2_0` 7.146 GiB *(text-only)* | **75.76% (25/33)** · 7 capped · 25,327 med tok | 51.52% (17/33; 15 capped; 44,008 med tok) | −24.24 pp (−8) |
| **AIME 2026 (126,976 cap, 128k ctx)** | *(no Bonsai-2.5 128k run)* | *(unmeasured at 128k)* | **76.67% (23/30; 2 capped; 32,199.5 med tok, 33,599 upper-med)** | *(+10.00 pp / +3 vs. 63.5k; extended-budget Focal only)* |

**Truncation & paired completion breakdown (63.5k & 128k math):** Defining conditional completed accuracy as `correct / non-truncated` (excluding `finish_reason=length`, unlike the receipt field `completed_correct_pct` which divides by total `n`), Focal scores 20/23 (86.96%) on AIME 63.5k and 16/18 (88.89%) on HMMT 63.5k, while Bonsai-2.5 `Q2_0` scores 26/26 (100%) and 25/26 (96.15%) on its own completed subsets. On items both models finished cleanly, Focal went 18/21 vs. Bonsai-2.5's 21/21 on AIME 63.5k and 15/17 vs. 17/17 on HMMT 63.5k. Raising Focal's AIME cap to 126,976 tokens (`aime26_128k.json`) lifts the score from 20/30 (66.67%) to **23/30 (76.67%)** with 28/30 completed (23/28 = 82.14% conditional accuracy); the only 2 remaining truncations (`idx 6` and `idx 29`) are pure token repetition loops (`presence_penalty` unset), confirming that headroom recovers +3 problems while repetition loops and 5 completed errors remain.

---

## The Selenite compression ladder (`Qwen3.8-27B`)

| Release | Tier | On-Disk Size | Vision Weights | Fidelity / Notes |
| :--- | :--- | ---: | :--- | :--- |
| **[Selenite-Qwen3.8-27B-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Clear)** | Bit-Exact Lossless (`BCTX v2`) | 33.82 GiB (36.31 GB) | Bit-exact BF16 | Bit-exact SHA-256 parent reconstruction (0 ULP) |
| **[Selenite-Qwen3.8-27B-Facet](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Facet)** | SAE-Certified | 19.50 GiB (20.94 GB) | Bit-exact BF16 | Certified SAE rare-feature fidelity (63/63 layers >= 0.975, min 0.9787) |
| **Selenite-Qwen3.8-27B-Focal** *(this repo)* | Sub-8 GiB Lossy VLM | **7.8548 GiB (8.43 GB)** *(2 shards)* | `GLC-UNI1` BF16-source (333 tensors) | Lossy base (0/63 SAE >= 0.975; 84.92% Tier-1 Top-1; 0.22919 renorm top-64 KL) |
| **[Selenite-Qwen3.8-27B-Abliterated-Focal](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Focal)** | Sub-8 GiB MPOA Lossy VLM | 7.8910 GiB (8.47 GB) *(2 shards)* | `GLC-UNI1` BF16-source (333 tensors) | Rank-16 SVD MPOA adapter merge over frozen Focal weights (11.38% mean / 24.42% max Frob err; `roundtrip_max_err = 0.0` on disk reload) |
| **[Selenite-Qwen3.8-27B-Focal-GGUF](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Focal-GGUF)** | Native GGUF | 7.634 GiB base / 8.677 GiB std VLM (8.20 / 9.32 GB) | BF16-source `mmproj` (334 tensors: 111 BF16 + 223 F32) | Requires [georefine-llamacpp](https://github.com/Tsotchke-Corporation/georefine-llamacpp) fork (CUDA & Metal, GDN-permuted LoRAs) |

---

## Verification receipts

- **[`SHA256SUMS`](./SHA256SUMS)** *(at repository root)* — SHA-256 checksums for all 15 shipped model, config, tokenizer, and loader payload files.
- **[`receipts/`](./receipts/)** — Complete post-export JSON & log receipts for this shipped checkpoint: `stage4a_r2_packed.json` (Tier-1 KL/Top-1, full WT2 PPL, Non-Think MMLU-570, 16k & matched 131k FP32 SAE-64), all downstream eval JSONs (`chartqa200_think.json`, `ifeval541_nothink.json`, `ifeval541_think.json`, `mmlu570_think.json`, `gpqa198_16k.json`, `aime26_32k.json`, `aime26_64k.json`, `aime26_128k.json`, `hmmt26_32k.json`, `hmmt26_64k.json`), serving & VRAM cap receipts (`vllm_profile_r2_mtp1_compressed_embed_bf16kv.json`, `vllm_profile_r2_mtp1_bf16kv.json`, `vllm_profile_r2_mtp1_bf16kv.server.log`, `throughput.json`, `vllm_cap_16gb.receipt.json`, `vllm_cap_24gb.receipt.json`), plus 9 downstream comparator receipts and 1 Tier-1 receipt in [`receipts/bonsai25_h2h_v2/`](./receipts/bonsai25_h2h_v2/). *(Note: `receipts/` files are excluded from root `SHA256SUMS`.)*

---

## Feedback & community

If Selenite-Focal runs on your GPU (especially 16 GB or 24 GB consumer cards), or if you run QAT / LoRA / RLVR fine-tuning on top of this checkpoint, share your results in **Discussions**.

- **Collection & study:** [Selenite-Qwen3.8-27B-Focal Collection](https://huggingface.co/collections/Tsotchke-Corporation/selenite-qwen38-27b-focal-6b3813e4127ebc96c61b6a05) · [Bonsai Fidelity Study (Bonsai-2.5 & Focal Addendum)](https://github.com/Tsotchke-Corporation/bonsai-fidelity-study/blob/main/BONSAI25_FOCAL.md)
- **Runtime & code:** [Tsotchke-Corporation/GeoRefine](https://github.com/Tsotchke-Corporation/GeoRefine) · [`georefine-runtime` on PyPI](https://pypi.org/project/georefine-runtime/) · [georefine-llamacpp](https://github.com/Tsotchke-Corporation/georefine-llamacpp)
- **Organization:** [Tsotchke Corporation](https://tsotchke.org)
- **License:** Apache 2.0 (inherited from `Qwen/Qwen3.8-27B`)
