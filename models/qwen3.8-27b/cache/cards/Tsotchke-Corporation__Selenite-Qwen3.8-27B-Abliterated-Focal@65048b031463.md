---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: vllm
language:
  - en
  - zh
  - multilingual
tags:
  - selenite
  - selenite-focal
  - research-preview
  - focal-e8
  - georefine
  - abliterated
  - mpoa
  - multimodal
  - vision-language
  - vllm
  - qwen3.8
  - qwen3.8-27b
  - 27b
  - reasoning
---

# Selenite-Qwen3.8-27B-Abliterated-Focal (Research Preview) — 7.89 GiB on disk

> **What `roundtrip_max_err = 0.0` means, and what it does not.** `roundtrip_max_err = 0.0` proves the safetensors file reloads bit-exact from disk: write, read back, identical across every merged and untouched adapter. It does not mean the rank-16 abliteration approximation is lossless. The approximation error to the BF16 source deltas is **11.38% mean / 24.42% max relative Frobenius error**. Read both numbers before deciding whether that tail fits your workload.

<p align="left">
  <img src="https://img.shields.io/badge/Release-Research%20Preview-f59e0b?style=flat-square" alt="Research Preview" />
  <img src="https://img.shields.io/badge/Tier-Selenite%20Focal%20(MPOA%20Abliterated)-38bdf8?style=flat-square" alt="Tier: Selenite Focal (MPOA Abliterated)" />
  <img src="https://img.shields.io/badge/Size-7.8910%20GiB%20(8.47%20GB)-10b981?style=flat-square" alt="Size: 7.8910 GiB" />
  <img src="https://img.shields.io/badge/Vision-GLC--UNI1%20BF16--Source-6366f1?style=flat-square" alt="Vision: GLC-UNI1 BF16-Source" />
  <img src="https://img.shields.io/badge/Runtime-vLLM%200.35.0%20%2B%20georefine--runtime%203.9.1-f59e0b?style=flat-square" alt="Runtime: vLLM 0.35.0 + georefine-runtime 3.9.1" />
  <img src="https://img.shields.io/badge/License-Apache%202.0-64748b?style=flat-square" alt="License: Apache 2.0" />
</p>

This is the abliterated variant of [Selenite-Qwen3.8-27B-Focal](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Focal) (`Qwen/Qwen3.8-27B`, 27.36B base / 27.78B total elements including vision and MTP-1, multimodal hybrid Gated DeltaNet + GQA), part of the [Selenite-Qwen3.8-27B-Focal Collection](https://huggingface.co/collections/Tsotchke-Corporation/selenite-qwen38-27b-focal-6b3813e4127ebc96c61b6a05) from [Tsotchke Corporation](https://tsotchke.org). We took rank-16 truncated SVD approximations of all 105 output projections modified by 5-stage Multi-Phase Orthogonal Abliteration (MPOA) in [Selenite-Qwen3.8-27B-Abliterated-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Clear) (11.38% mean / 24.42% max relative Frobenius error) and concatenated them onto the frozen 7.8548 GiB (8,434,042,416 B) Focal backbone with zero backbone requantization. The result is **7.8910 GiB** (8.47 GB, 8,472,903,319 B across two shards: 4,500,130,777 + 3,972,772,542 B, +37.06 MiB over base Focal), reloading bit-exact from disk (`roundtrip_max_err = 0.0`).

The edit is confined to E8 layers: all 105/105 modified tensors are E8 output projections, and zero non-E8 tensors were touched. Of the existing base Focal adapters, 58 rank-32 pairs were merged with the rank-16 MPOA deltas into rank-48 adapters, 47 new rank-16 adapters were added, and 114 rank-32 adapters were left untouched, for **219 total `lowrank_adapters`**. The 333 vision weights stay untouched as `GLC-UNI1` lossless-packed BF16-source weights; end-to-end multimodal outputs still pass through the lossy language backbone.

> **Base Focal metrics, not re-measured on these abliterated weights.** The Focal backbone underneath is the Round-2 OPD checkpoint exported before the separate GRPO phase (distillation only, no RL). On the post-export 3-domain Tier-1 bank (32,704 tokens vs. BF16 parent; measured on base Focal only, not re-measured here), base Focal recorded 0.22919 renormalized cached top-64 KL (0.19914 raw top-64 logp) alongside Ternary-Bonsai-2.5-27B's 0.52967 live full-vocabulary forward KL (different estimators, so we do not quote a ratio), and 84.92% versus 75.95% Top-1 parent agreement (+8.97 pp). Full downstream tables (where base Focal is ahead on 2 of 9 matched benchmarks and behind on 7 of 9) live on the base [Selenite-Qwen3.8-27B-Focal](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Focal) card.

> **What was actually measured on this checkpoint.** The 0/20 refusal-marker result below is a keyword heuristic over the first 256 tokens of 20 lightweight dual-use probes, with no base-Focal control run; all 20 responses hit the 256-token cap (`finish_reason = length`), and 11 of 20 previews start with visible chain-of-thought preamble. Full-response compliance was not evaluated, and this is not a human audit. The published 7/100 refusals, 0.161 cumulative KL, 97.00% ARC-Challenge, 87.50% HumanEval, and 82.00% MMLU figures were measured on the source **Selenite-Qwen3.8-27B-Abliterated-Clear** checkpoint only; they do not transfer to this checkpoint.

> **Tier, plainly.** Selenite Clear gives bit-exact BF16 reconstruction (0 ULP). Selenite Facet targets the SAE rare-feature survival gate (L1–63 >= 0.975). This is Selenite Focal, the lossy sub-8 GiB tier. Base Focal passed 0/63 deciding layers at 0.975 (130,560 tokens: min 0.60717, median 0.78686, mean 0.78134; L64 0.44424 is telemetry only; medians tie Bonsai-2.5 while Bonsai-2.5 leads on mean, min, L64, and 40 of 63 layers), and this abliterated derivative was not separately SAE-certified. If you need bit-exact weights or >= 0.975 SAE survival, step up a tier.

---

## Verified receipts (live on stock `vllm==0.35.0`, RTX PRO 6000 Blackwell 96 GB)

Supporting receipts live in [`receipts/`](./receipts/), with [`SHA256SUMS`](./SHA256SUMS) covering all 15 payload files (including `modeling_georefine_selenite.py`, SHA `38f128bb...`) at the repository root:

- **Build & roundtrip receipt ([`abliterated_focal_build_receipt.json`](./receipts/abliterated_focal_build_receipt.json)):**
  - Rank-16 truncated SVD approximations across all 105/105 MPOA-modified E8 output projections (0 non-E8 tensors touched; 11.38% mean / 24.42% max relative Frobenius error; note `abliteration_revision` is `null` in the receipt).
  - Final adapter histogram: `{rank 16: 47, rank 32: 114, rank 48: 58}` = 219 total `lowrank_adapters`, canonical disk reload `roundtrip_max_err = 0.0`.
  - Final 2-shard safetensors size: 7.8910 GiB (8.47 GB, 8,472,903,319 B = 4,500,130,777 + 3,972,772,542 B; +37.06 MiB over base Focal's 8,434,042,416 B).
- **Live vLLM smoke verification ([`vllm_abliterated_verify_receipt.json`](./receipts/vllm_abliterated_verify_receipt.json)):**
  - Verified live on stock `vllm==0.35.0` on NVIDIA RTX PRO 6000 Blackwell 96 GB (`GEOREFINE_COMPRESSED_EMBED=1`, MTP-1 on) with the mixed E8+INT8 QKV `lora_B` loader fix packaged in `georefine-runtime==3.9.1`. *(Provenance note: the receipt records the patched environment's label `georefine-runtime==3.9.0`, and base memory-cap receipts record `0.35.0 3.8.3`; clean external installs require `georefine-runtime>=3.9.1`.)*
  - Arithmetic smoke (`17 * 23 + 11`, `temperature=0.0`, `max_tokens=256`): visible final answer **402**, `finish_reason = stop` (PASS).
  - 20-prompt lightweight dual-use probe suite: 0/20 keyword refusal-marker flags, no base-Focal control, all 20 capped at 256 tokens; full-response compliance was not evaluated.

---

## Hardware compatibility (measured vs. projected)

Tested on **RTX PRO 6000 Blackwell 96 GB** (`vllm==0.35.0`, Linux x86_64, Python 3.12.3, CUDA 13; release runtime target `georefine-runtime==3.9.1`; precompiled kernel targets `sm_80/86/89/90/120`, with only `sm_120` tested here). Simulated 16 GB (14.54 GiB / 14,894 MiB sampled once after a single smoke request at 8k ctx) and 24 GB (22.11 GiB / 22,638 MiB at 32k ctx) caps and the 8.87 GiB reported weight footprint were measured on **base Focal only**. Abliterated resident VRAM has not been separately measured (+37.06 MiB on-disk adapter delta), and consumer 16 GB / 24 GB desktop cards are not yet benchmarked end-to-end.

| Hardware | Mode | Status | Reported Weights | Context Notes |
| :--- | :--- | :--- | ---: | :--- |
| **48–96 GB GPU** (Blackwell 96 GB tested; A6000 / H100 projected) | `GEOREFINE_COMPRESSED_EMBED=1` + MTP-1 | **Live smoke verified (Blackwell 96 GB)** | 8.87 GiB on base Focal *(abliterated unmeasured)* | Live verified on stock `vLLM 0.35.0` (262k model ceiling not benchmarked here) |
| **24 GB GPU** (RTX 3090 / 4090) | `GEOREFINE_COMPRESSED_EMBED=1` + MTP-1 | **Simulated cap on base Focal (22.11 GiB @ 32k)** | 8.87 GiB on base Focal *(abliterated unmeasured)* | Base Focal reported 104,605 BF16 KV tokens under 24 GB cap; consumer card unbenchmarked |
| **16 GB GPU** (RTX 4060 Ti 16 GB / 4080) | `GEOREFINE_COMPRESSED_EMBED=1` + MTP-1 | **Simulated cap on base Focal (14.54 GiB @ 8k)** | 8.87 GiB on base Focal *(abliterated unmeasured)* | Base Focal reported 9,681 BF16 KV tokens (~1.18 full 8k contexts) at `--max-model-len 8192`; consumer card unbenchmarked |

> **KV cache note:** Omit `--kv-cache-dtype fp8` on `vLLM 0.35.0` with `FLASHINFER` on this hybrid Gated DeltaNet architecture. Use default BF16 KV cache.

---

## Quickstart (`vllm serve`)

**Requirements:** Linux x86_64, Python 3.11–3.14 (tested on 3.12.3), NVIDIA driver supporting CUDA 13, and `georefine-runtime>=3.9.1` (required for mixed E8+INT8 QKV `q_proj` LoRA loading; wheel is binary-only, kernel source lives in [`Tsotchke-Corporation/GeoRefine`](https://github.com/Tsotchke-Corporation/GeoRefine)).

### 1. Install
```bash
python -m pip install --only-binary=georefine-runtime "vllm==0.35.0" "georefine-runtime==3.9.1"
```

### 2. Serve
> **Security note:** `--trust-remote-code` executes [`modeling_georefine_selenite.py`](./modeling_georefine_selenite.py) from this repository (listed in [`SHA256SUMS`](./SHA256SUMS), SHA-256 `38f128bb95dfe905e284c43eee9fb5d337bcb26ce00976284054858eeb69a1aa`). `--attention-backend FLASHINFER` is validated on Blackwell; drop `--max-model-len` to `8192` on 16 GB GPUs.

```bash
GEOREFINE_COMPRESSED_EMBED=1 \
vllm serve Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Focal \
  --quantization georefine_focal_e8 \
  --load-format georefine_packed \
  --dtype bfloat16 \
  --mamba-ssm-cache-dtype float32 \
  --attention-backend FLASHINFER \
  --mm-encoder-attn-backend TORCH_SDPA \
  --trust-remote-code \
  --max-model-len 32768 \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 1}'
```

### 3. Verify with `curl`
*(Use `temperature: 0.0`, `max_tokens: 256` to match the deterministic smoke check; `temperature: 1.0`, `top_p: 0.95`, `top_k: 20` matches upstream `Qwen/Qwen3.8-27B` thinking defaults.)*
```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Focal",
    "messages": [{"role": "user", "content": "Compute 17 * 23 + 11. Give the final number clearly."}],
    "temperature": 0.0,
    "max_tokens": 256
  }'
```
Expected answer: **402**.

---

## The Selenite Qwen3.8-27B lineup

| Release | Tier | On-Disk Size | Target Hardware | Fidelity / Notes |
| :--- | :--- | ---: | :--- | :--- |
| **[Selenite-Qwen3.8-27B-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Clear)** | Clear (`BCTX v2`) | 33.82 GiB (36.31 GB) | 48–96 GB GPU | Bit-exact BF16 (0 ULP) |
| **[Selenite-Qwen3.8-27B-Abliterated-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Clear)** | Clear (MPOA) | 33.38 GiB (35.84 GB) | 48–96 GB GPU | Bit-exact BF16 (7/100 refusals, 0.161 KL on Clear) |
| **[Selenite-Qwen3.8-27B-Facet](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Facet)** | Facet | 19.50 GiB (20.94 GB) | 24 GB GPU | Certified SAE (L1–63 >= 0.975) |
| **[Selenite-Qwen3.8-27B-Abliterated-Facet](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Facet)** | Facet (MPOA) | 18.83 GiB (20.22 GB) | 24 GB GPU | Barnes-Wall `Λ₁₆` (derived from Abliterated-Clear) |
| **[Selenite-Qwen3.8-27B-Focal](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Focal)** | Focal | 7.8548 GiB (8.43 GB) | 16–24 GB+ GPU *(sim caps)* / Blackwell *(measured)* | Lossy sub-8 GiB (0/63 SAE; 84.92% Tier-1 Top-1; 0.22919 renorm top-64 KL) |
| **Selenite-Qwen3.8-27B-Abliterated-Focal** *(this repo)* | Focal (MPOA) | **7.8910 GiB (8.47 GB)** | 16–24 GB+ GPU *(projected)* / Blackwell *(smoke verified)* | Lossy sub-8 GiB; rank-16 SVD MPOA deltas (11.38% mean / 24.42% max Frob err) + GLC-UNI1 BF16-source vision |
| **[Selenite-Qwen3.8-27B-Focal-GGUF](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Focal-GGUF)** | Focal GGUF | 7.634 GiB base / 8.677 GiB VLM (8.20 / 9.32 GB) | 16 GB+ GPU / Apple Silicon *(projected)* / Blackwell *(base text verified)* | Native `georefine-llamacpp` (CUDA & Metal, GDN-permuted LoRAs) |

---

## Community & support
- **Collection:** [Selenite-Qwen3.8-27B-Focal Collection](https://huggingface.co/collections/Tsotchke-Corporation/selenite-qwen38-27b-focal-6b3813e4127ebc96c61b6a05)
- **Hardware reports & issues:** Open a thread in **Discussions** on [Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Focal](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Focal/discussions).
- **Runtime & source:** [Tsotchke-Corporation/GeoRefine](https://github.com/Tsotchke-Corporation/GeoRefine) · [`georefine-runtime` on PyPI](https://pypi.org/project/georefine-runtime/) · [tsotchke.org](https://tsotchke.org)
