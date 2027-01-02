---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: gguf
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
  - gguf
  - llama.cpp
  - multimodal
  - vision-language
  - qwen3.8
  - qwen3.8-27b
  - 27b
  - metal
  - cuda
  - reasoning
---

# Selenite-Qwen3.8-27B-Focal (Research Preview) — GGUF (7.634 GiB Base / 8.677 GiB VLM on disk)

> **You need our fork. Stock `llama.cpp` will misread this file.** The GGUF header sets file type `Q4_K_M` and architecture `qwen35` for compatibility with `llama.cpp`'s hybrid Gated DeltaNet loader, while the weights use custom GeoRefine Focal-E8 GGML tensor types (`GEOREFINE_E8_13B = 144`, `GEOREFINE_E8_14B = 145`, `GEOREFINE_E8_12B_2S = 146`; upstreaming custom tensor types is planned). Upstream `llama.cpp` does not know those types. Build [Tsotchke-Corporation/georefine-llamacpp](https://github.com/Tsotchke-Corporation/georefine-llamacpp) (CUDA, Apple Metal, or CPU) before trying to load this file. For NVIDIA serving with MTP-1 speculative decoding, use the 2-shard safetensors release [Selenite-Qwen3.8-27B-Focal](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Focal) (7.8548 GiB on disk) on stock `vllm serve` (`vllm==0.35.0`, `georefine-runtime==3.9.1`).

<p align="left">
  <img src="https://img.shields.io/badge/Release-Research%20Preview-f59e0b?style=flat-square" alt="Research Preview" />
  <img src="https://img.shields.io/badge/Tier-Selenite%20Focal%20(GGUF)-38bdf8?style=flat-square" alt="Tier: Selenite Focal (GGUF)" />
  <img src="https://img.shields.io/badge/Base%20GGUF-7.634%20GiB%20(8.20%20GB)-10b981?style=flat-square" alt="Base GGUF: 7.634 GiB" />
  <img src="https://img.shields.io/badge/VLM%20Bundle-8.677%20GiB%20(9.32%20GB)-6366f1?style=flat-square" alt="VLM Bundle: 8.677 GiB" />
  <img src="https://img.shields.io/badge/Runtime-georefine--llamacpp%20(CUDA%20%7C%20Metal%20%7C%20CPU)-f59e0b?style=flat-square" alt="Runtime: georefine-llamacpp" />
  <img src="https://img.shields.io/badge/License-Apache%202.0-64748b?style=flat-square" alt="License: Apache 2.0" />
</p>

This is the native GGUF export of [Selenite-Qwen3.8-27B-Focal](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Focal) (`Qwen/Qwen3.8-27B`, 27.36B base / 27.78B total elements including vision and MTP, multimodal hybrid Gated DeltaNet + GQA), part of the [Selenite-Qwen3.8-27B-Focal Collection](https://huggingface.co/collections/Tsotchke-Corporation/selenite-qwen38-27b-focal-6b3813e4127ebc96c61b6a05) from [Tsotchke Corporation](https://tsotchke.org). The base language model is 7.634 GiB (8.20 GB, 8,196,592,064 B) of custom GeoRefine Focal-E8 tensor types. The vision encoder and projector ship as a separate 882.95 MiB (925,837,184 B) BF16-source file with mixed BF16/F32 storage. The distilled low-rank residual adapter is 185.02 MiB (194,010,368 B), and the combined 5-stage MPOA abliteration plus residual adapter is 237.28 MiB (248,804,960 B). **Load one adapter at a time:** the abliterated LoRA already includes the standard residual adapters, so stacking both double-applies them.

The complete VLM download is **8.677 GiB** (9.32 GB, 9,316,439,616 B) with the standard adapter, or **8.728 GiB** (9.37 GB, 9,371,234,208 B) with the abliterated adapter. The sub-8 GiB VLM footprint on the safetensors card (7.8548 GiB) does not apply to this GGUF bundle, because GGUF ships the vision projector as a separate 882.95 MiB file rather than `GLC-UNI1` lossless-packed inside the two safetensors shards. If disk or VRAM is tight on an NVIDIA box, the safetensors release is the smaller VLM.

> **Fidelity numbers come from the safetensors checkpoint, not this GGUF export.** The Focal backbone is the Round-2 OPD checkpoint exported before the separate GRPO phase (distillation only, no RL). On post-export evaluation of the packed 2-shard safetensors checkpoint (32,704 tokens; not re-measured directly through this GGUF export), base Focal recorded 0.22919 renormalized cached top-64 KL (0.19914 raw top-64 logp) alongside Ternary-Bonsai-2.5-27B's 0.52967 live full-vocabulary forward KL (different estimators, so we do not quote a ratio), 84.92% versus 75.95% Top-1 parent agreement (+8.97 pp), and 0/63 deciding layers passing the 0.975 SAE rare-feature gate (130,560 tokens: min 0.60717, median 0.78686, mean 0.78134; L64 0.44424 is telemetry only; medians tie Bonsai-2.5 while Bonsai-2.5 leads on mean, min, L64, and 40 of 63 layers; this GGUF export was not separately SAE-certified). Full benchmark tables and receipts live on [Selenite-Qwen3.8-27B-Focal](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Focal).

---

## Files included

Every file size, tensor count, and SHA-256 below is recorded in [`receipts/gguf_inventory_receipt.json`](./receipts/gguf_inventory_receipt.json) and [`SHA256SUMS`](./SHA256SUMS). The `mmproj` file stores 334 tensors (111 BF16 + 223 upcast to F32 across the vision-language projector interface; the safetensors pack stores 333 vision weights inside `GLC-UNI1`). The standard LoRA ships 172 rank-32 adapter pairs (344 F16 tensors, `alpha = 32.0`) with all 72/72 Gated DeltaNet projections permuted for `llama.cpp`'s 3:1 V-head layout. The abliterated LoRA ships 219 adapter pairs (438 F16 tensors across ranks 16/32/48, `alpha = 32.0`) with all 93/93 GDN projections permuted. Running base-only without `--lora` drops the distilled residual adapters; passing `--lora` restores them, though numerical equivalence between the GGUF and safetensors paths has not been established.

| File | Exact Size | Tensors | SHA-256 (Prefix) | Purpose |
| :--- | :--- | ---: | :--- | :--- |
| `Selenite-Qwen3.8-27B-Focal.gguf` | **7.634 GiB** (8.20 GB, 8,196,592,064 B) | 866 | `eac211eb12562ece` | Language backbone (Focal-E8 13b/14b/12b_2s + Kronecker Hadamard rotations). Includes MTP tensors; MTP speculative drafting is off by default below. |
| `mmproj-Selenite-Qwen3.8-27B-Focal-BF16.gguf` | **882.95 MiB** (925,837,184 B) | 334 | `f301584a2bc87e67` | BF16-source vision encoder & projector (111 BF16 + 223 F32). Multimodal outputs still pass through the lossy Focal-E8 language backbone. |
| `selenite-focal-lora.gguf` | **185.02 MiB** (194,010,368 B) | 344 | `d5d498f7c46a54af` | Distilled residual LoRA (172 rank-32 pairs, 72/72 GDN-permuted, `alpha=32.0`). Pass via `--lora` to include the distilled adapters. |
| `selenite-focal-abliterated-lora.gguf` | **237.28 MiB** (248,804,960 B) | 438 | `0210c6c7869df31b` | Combined 5-stage MPOA abliteration + residual LoRA (219 pairs across ranks 16/32/48, 93/93 GDN-permuted, `alpha=32.0`). Replaces the standard adapter. |
| `SHA256SUMS` | 410 B | — | — | SHA-256 checksums for the four GGUF files above. |

---

## Verified Blackwell CUDA measurements & projections

All Blackwell CUDA logs live in [`receipts/`](./receipts/):

| Hardware | Backend / Build | `pp512` (Prompt) | `tg128` (Decode, Base GGUF) | Parity & Text-Only Smoke Logs |
| :--- | :--- | :---: | :---: | :--- |
| **NVIDIA RTX PRO 6000 Blackwell** (`sm_120`) | CUDA (`b13368-7b923e60a` with GeoRefine Focal-E8 mods; `-ngl 99 -fa 1`; `llama-bench` displays `qwen35`, `7.62 GiB`, `27.32 B`) | **2,635.96 ± 34.90 tok/s** | **75.26 ± 0.61 tok/s** *(base only)* | 12/12 synthetic E8 CUDA parity cases PASS (`max rel_l2 = 4.32e-3` at N=1,4,8; `8.68e-4` at N=32; note shared harness prints legacy "METAL" footer). Text-only `llama-cli` runs (`modalities: text`, no `mmproj`) invoked with `--lora` on each adapter returned **402** at 61.6 tok/s (`llamacpp_cuda_blackwell_lora_gen.log`) and 60.3 tok/s (`llamacpp_cuda_blackwell_ablit_lora_gen.log`); note `llama-cli` stdout does not print the loaded `--lora` filename banner, and image inference via `mmproj` was not benchmarked in these logs. |

*Prior unverified Apple Silicon reference (not verified on this release):* On a separate earlier arm64 export (differs by 1–2 ULPs in `ssm_a`), Apple M2 Ultra (192 GB) Metal measured 148.39 ± 4.58 tok/s `pp512` / 7.52 ± 0.28 tok/s `tg128` baseline (`7b923e60a`, 12/12 Metal vs CPU parity `rel_l2 < 1e-3`) and 160.77 ± 1.95 tok/s `pp512` / 10.62 ± 0.35 tok/s `tg128` with Metal FWHT + tuned `mul_mv` (`62451f993`). An updated Metal bench on these exact files is pending.

*Consumer GPU / Apple Silicon memory fits (unbenchmarked projections):* On a 12 GiB GPU, the 7.634 GiB base GGUF plus 185.02 MiB standard LoRA (8,390,602,432 B = **7.814 GiB**) leaves ~4.19 GiB before runtime and KV overhead (or ~3.32 GiB with the 8.677 GiB VLM bundle), which is projected to require quantized KV cache (`-ctk q8_0 -ctv q8_0`) and tight context limits. On 16 GiB+ GPUs or 16 GB+ Apple Silicon unified memory, longer contexts with vision are projected to fit, though neither 12 GB nor 16 GB consumer hardware has been independently benchmarked yet.

---

## Quickstart (`georefine-llamacpp`)

**Prerequisites:**
1. Build [Tsotchke-Corporation/georefine-llamacpp](https://github.com/Tsotchke-Corporation/georefine-llamacpp) from source (`./build-cuda/bin/llama-server` on NVIDIA CUDA or `./build-metal/bin/llama-server` on Apple Silicon).
2. Install the Hugging Face CLI (`hf`).

### 1. Download exact 3-file VLM bundle
```bash
D=./Selenite-Qwen3.8-27B-Focal-GGUF
M=Selenite-Qwen3.8-27B-Focal
# Pick one adapter (abliterated already includes the standard residual LoRAs):
ADAPTER=selenite-focal-lora.gguf
# ADAPTER=selenite-focal-abliterated-lora.gguf

hf download Tsotchke-Corporation/Selenite-Qwen3.8-27B-Focal-GGUF \
  "$M.gguf" "mmproj-$M-BF16.gguf" "$ADAPTER" \
  --local-dir "$D"
```

### 2. Run OpenAI-compatible server (`llama-server`)
```bash
# NVIDIA CUDA (on Apple Silicon, substitute ./build-metal/bin/llama-server)
# -c 8192 is a conservative smoke-test starting context; raise on 24 GB+ GPUs.
./build-cuda/bin/llama-server \
  -m "$D/$M.gguf" \
  --mmproj "$D/mmproj-$M-BF16.gguf" \
  --lora "$D/$ADAPTER" \
  --alias "$M" \
  -ngl 99 -fa on -c 8192 --jinja \
  --host 127.0.0.1 --port 8080
```

#### Optional: alternative adapter (5-stage MPOA abliteration)
Set `ADAPTER=selenite-focal-abliterated-lora.gguf` (237.28 MiB) before downloading and launch with a distinct alias:
```bash
./build-cuda/bin/llama-server \
  -m "$D/$M.gguf" \
  --mmproj "$D/mmproj-$M-BF16.gguf" \
  --lora "$D/selenite-focal-abliterated-lora.gguf" \
  --alias "$M-Abliterated" \
  -ngl 99 -fa on -c 8192 --jinja \
  --host 127.0.0.1 --port 8080
```

### 3. Smoke-test with `curl` (separate terminal)
*(Set `"model"` to `"Selenite-Qwen3.8-27B-Focal"` for the standard adapter or `"Selenite-Qwen3.8-27B-Focal-Abliterated"` when running the abliterated server above.)*
```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Selenite-Qwen3.8-27B-Focal",
    "messages": [{"role": "user", "content": "Compute 17 * 23 + 11. Give the final number clearly."}],
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "max_tokens": 512
  }'
```
Expected answer: **402** *(interactive smoke check, not a deterministic accuracy benchmark)*.

---

## The Selenite Qwen3.8-27B lineup

| Release | Tier | Format | On-Disk Size | Target Hardware | Fidelity / Notes |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **[Selenite-Qwen3.8-27B-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Clear)** | Clear | `BCTX v2` | 33.82 GiB (36.31 GB) | 48–96 GB GPU | Bit-exact BF16 (0 ULP) |
| **[Selenite-Qwen3.8-27B-Facet](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Facet)** | Facet | `.glcu` (`BW16`) | 19.50 GiB (20.94 GB) | 24 GB GPU | Certified SAE (L1–63 >= 0.975, min 0.9787) |
| **[Selenite-Qwen3.8-27B-Focal](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Focal)** | Focal | 2-Shard Safetensors | 7.8548 GiB (8.43 GB) | 16–24 GB GPU *(sim caps)* / Blackwell *(measured)* | Lossy base (0/63 SAE; 84.92% Tier-1 Top-1; 0.22919 renorm top-64 KL) |
| **[Selenite-Qwen3.8-27B-Abliterated-Focal](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Focal)** | Focal MPOA | 2-Shard Safetensors | 7.8910 GiB (8.47 GB) | 16–24 GB GPU *(projected)* / Blackwell *(smoke verified)* | Rank-16 SVD MPOA deltas (11.38% mean / 24.42% max Frob err) + GLC-UNI1 vision |
| **Selenite-Qwen3.8-27B-Focal-GGUF** *(this repo)* | Focal GGUF | GGUF + BF16-source `mmproj` | 7.634 GiB base / 8.677 GiB std VLM (8.20 / 9.32 GB) | 16 GB+ GPU / Apple Silicon *(projected)* / Blackwell *(base text verified)* | Lossy Focal-E8 GGUF + BF16-source `mmproj` + GDN-permuted LoRAs |

---

## Community & support
- **Collection:** [Selenite-Qwen3.8-27B-Focal Collection](https://huggingface.co/collections/Tsotchke-Corporation/selenite-qwen38-27b-focal-6b3813e4127ebc96c61b6a05)
- **Hardware reports & issues:** Open a thread in **Discussions** on [Tsotchke-Corporation/Selenite-Qwen3.8-27B-Focal-GGUF](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Focal-GGUF/discussions).
- **Runtime & source:** [Tsotchke-Corporation/georefine-llamacpp](https://github.com/Tsotchke-Corporation/georefine-llamacpp) · [Tsotchke-Corporation/GeoRefine](https://github.com/Tsotchke-Corporation/GeoRefine) · [`georefine-runtime` on PyPI](https://pypi.org/project/georefine-runtime/) · [tsotchke.org](https://tsotchke.org)
