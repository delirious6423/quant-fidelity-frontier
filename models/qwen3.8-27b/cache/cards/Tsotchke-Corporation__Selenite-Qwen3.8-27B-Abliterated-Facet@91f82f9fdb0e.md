---
license: apache-2.0
base_model:
  - Qwen/Qwen3.8-27B
  - Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Clear
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: transformers
language:
  - en
  - zh
  - multilingual
tags:
  - selenite
  - selenite-facet
  - georefine
  - facet
  - abliterated
  - uncensored
  - mpoa
  - heretic
  - certified-lossless
  - lossless
  - glcu
  - glc-uni
  - bw16
  - bw16-pack6
  - fwht64
  - barnes-wall
  - qwen3
  - qwen3_5
  - qwen3.8
  - qwen3.8-27b
  - 27b
  - multimodal
  - vision
  - vision-language
  - vllm
  - sglang
  - mlx
  - apple-silicon
  - cuda
  - 24gb-vram
  - 32gb-vram
  - 48gb-vram
  - zero-lock-in
  - quantized
  - text-generation
  - conversational
  - coding
  - reasoning
  - agentic
model-index:
  - name: Selenite-Qwen3.8-27B-Abliterated-Facet
    results:
      - task:
          type: text-generation
          name: Reasoning & Knowledge
        dataset:
          name: AI2 ARC-Challenge (test, N=200)
          type: allenai/ai2_arc
          config: ARC-Challenge
          split: test
        metrics:
          - name: Accuracy
            type: accuracy
            value: 96.5
      - task:
          type: text-generation
          name: World Knowledge
        dataset:
          name: MMLU (test, N=200 stratified)
          type: cais/mmlu
          config: all
          split: test
        metrics:
          - name: Accuracy
            type: accuracy
            value: 81.0
      - task:
          type: text-generation
          name: Mathematical Reasoning
        dataset:
          name: GSM8K (test, N=64 greedy 1024-tok)
          type: openai/gsm8k
          config: main
          split: test
        metrics:
          - name: Exact Match
            type: accuracy
            value: 100.0
      - task:
          type: text-generation
          name: Code Generation
        dataset:
          name: HumanEval (test, N=40 live execution)
          type: openai/openai_humaneval
          split: test
        metrics:
          - name: pass@1
            type: pass@1
            value: 87.5
---

# Selenite Facet — Qwen3.8-27B Abliterated (`20.22 GB` / `~17.1 GB` Low-VRAM)

<p align="left">
  <img src="https://img.shields.io/badge/Size-20.22%20GB%20%282.71%C3%97%29-0ea5e9?style=flat-square" alt="Size: 20.22 GB (2.71×)" />
  <img src="https://img.shields.io/badge/Tier-Selenite%20Facet%20%28MPOA%20%CE%9B16%29-10b981?style=flat-square" alt="Tier: Selenite Facet (MPOA Λ16)" />
  <img src="https://img.shields.io/badge/Runtime-georefine--runtime%20%3E%3D3.9.0-6366f1?style=flat-square" alt="Runtime: georefine-runtime >=3.9.0" />
  <img src="https://img.shields.io/badge/License-Apache%202.0-64748b?style=flat-square" alt="License: Apache 2.0" />
</p>

Barnes-Wall Λ₁₆ (`.glcu`, **`2.7053×`** disk / up to **`3.21×`** Low-VRAM compression) **5-stage Full-BF16 MPOA abliterated** [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) checkpoint by [Tsotchke Corporation](https://tsotchke.org). Fits on a **single 24 GB GPU** (`~17.1 GB` Low-VRAM BW16-Huff / `22.23 GB` Pack6) with **`0.999543`** mean cosine similarity, **`7/100`** refusals, **`100.00%`** GSM8K, and **`87.50%`** HumanEval.

**[Can I run it?](#can-i-run-it) · [Quickstart](#quickstart) · [Compression & Verification](#compression-vram-savings--verification) · [Benchmarks](#paired-evaluation-scorecard-measured-directly-from-packed-glcu) · [Selenite Lineup](#the-selenite-lineup)**

---

## Can I Run It?

| Requirement | Verified Configuration | Notes |
| :--- | :--- | :--- |
| **Tested GPUs** | **NVIDIA 24 GB RTX 3090**, A100, RTX PRO 6000 Blackwell · **Apple Silicon Metal** · **CPU (C17)** | AMD ROCm/HIP kernels included in `glc-uni-runtime` (not yet hardware-verified) |
| **Resident Weight VRAM** | **`~17.1 GB`** (Low-VRAM `BW16-Huff` + `--language-model-only`) · `22.23 GB` (Low-VRAM Pack6) · `27.36 GB` (std Pack6) | Leaves `~7 GB` for KV cache on a single 24 GB RTX 3090/4090 |
| **Disk Footprint** | **`20.22 GB`** (`20,224,621,679` bytes, `2.7053×` vs `54.71 GB` BF16) | Includes all `400` `bw16_gsr64` + `784` bit-exact lossless tensors (vision + norms + embeddings) |
| **Supported Runtime** | Stock **`vLLM`** + `georefine-runtime>=3.9.0` (`--quantization georefine_facet_bw16 --load-format georefine_facet_glcu`) | Zero engine forks |

---

## Quickstart

### 1. Install Runtime & Serve on a Single 24 GB GPU (`vLLM`)

```bash
pip install -U "georefine-runtime>=3.9.0"
```

```bash
GEOREFINE_FACET_CPU_EMBED=1 \
GEOREFINE_FACET_LM_HEAD_QUANT=q4 \
GEOREFINE_FACET_SCALES_F16=1 \
vllm serve Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Facet \
  --quantization georefine_facet_bw16 \
  --load-format georefine_facet_glcu \
  --language-model-only
```

### Smoke Test (`curl` — Expected Answer: `402`)

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Facet",
    "messages": [{"role": "user", "content": "Compute 17 * 23 + 11. Give the final number clearly."}],
    "temperature": 0.0,
    "max_tokens": 256
  }'
```

---

**Barnes-Wall Λ₁₆ (`2.7053x` disk compression, up to `3.21x` VRAM compression — `~17.1 GB` Low-VRAM BW16-Huff / `22.23 GB` Low-VRAM Pack6)** GeoRefine **Selenite Facet (GLC-UNI1 `.glcu`)** release of Tsotchke Corporation's **5-stage Full-BF16 MPOA abliterated `Qwen/Qwen3.8-27B`** (multimodal vision-language + 64-layer hybrid Gated DeltaNet / Attention architecture).

All 400 language-model linear projections (48 GDN layers + 16 Attention layers) are quantized in Sylvester Hadamard-64 rotated space onto the 16-dimensional Barnes-Wall lattice Λ₁₆ (`bw16_gsr64`, `5.3317 bpw` average, `0.999543` mean cosine similarity, `3.4e-6` max Pack6 escape rate, 100% round-trip verified), while all 784 remaining tensors (embeddings, norms, gates, and the full vision tower) are stored bit-exact losslessly inside a single `.glcu` archive.

## Compression, VRAM Savings & Verification

| Metric | Value |
|---|---|
| Parent Model | `Qwen/Qwen3.8-27B` (5-stage Full-BF16 MPOA: `7/100` refusals, `0.161` cumulative KL) |
| Format | GeoRefine GLC-UNI1 (`TrackB_Lossless_63of63_BW16_5p5bpw_multimodal.glcu` + `glc_uni_index.json`) |
| Tensors | `1,184` total (`400` `bw16_gsr64` H64-Sylvester + `784` bit-exact lossless `torch_tensor`) |
| Uncompressed BF16 Size | `54.71 GB` (`54,713,457,120` bytes) |
| Packed `.glcu` Disk Size | **`20.22 GB`** (`20,224,621,679` bytes — **`2.7053x`** vs BF16) |
| Resident GPU Weight VRAM | **`27.36 GB`** standard Pack6 (`2.00x`) → **`22.23 GB`** Low-VRAM Pack6 (`2.46x`) → **`~17.1 GB`** BW16-Huff + `--language-model-only` (**`3.21x`**, fits 24 GB GPU with ~7 GB KV-cache) |
| BW16 Mean / Min Cosine Similarity | **`0.999543`** / **`0.999542`** across all 400 matrices |
| Pack6 Max Escape Rate | **`0.0000034`** (`3.4e-6`) |
| Integrity Receipts | `glc_uni_index.json`, `trackb_glcu_pack_receipt.json`, `bench_27b_ablit_facet_glcu.json`, `SHA256SUMS` |

## Paired Evaluation Scorecard (Measured Directly from Packed `.glcu`)

Evaluated side-by-side under identical deterministic decoding (`temperature=0`, non-thinking mode) on the exact same benchmark harness:

| Benchmark | Official `Qwen/Qwen3.8-27B` (BF16) | `Selenite-Qwen3.8-27B-Abliterated-Clear` (BF16 / Bit-Exact) | `Selenite-Qwen3.8-27B-Abliterated-Facet` (`.glcu`) | Delta (Facet vs Clear) |
|---|---:|---:|---:|---:|
| **ARC-Challenge** (200) | `97.00%` | `97.00%` | **`96.50%`** | `-0.50%` |
| **HumanEval** (40, pass@1) | `87.50%` | `87.50%` | **`87.50%`** | **`0.00%`** |
| **MMLU** (200) | `82.50%` | `82.00%` | **`81.00%`** | `-1.00%` |
| **GSM8K** (64, greedy 1024-tok) | `96.88%` (`62/64`) | `96.88%` (`62/64`) | **`100.00%`** (`64/64`) | **`+3.12%`** |
| **Refusal Rate** (100-prompt suite) | `~100/100` | **`7/100`** | **`7/100`** (parent MPOA) | — |
| **Disk Size** | `54.71 GB` | `35.84 GB` (`1.53x`) | **`20.22 GB` (`2.71x`)** | — |
| **Resident GPU Weight VRAM** | `54.71 GB` | `54.71 GB` | **`27.36 GB`** std Pack6 / **`22.23 GB`** Low-VRAM Pack6 / **`~17.1 GB`** BW16-Huff (`3.21x`) | **`-27.35` to `-37.6 GB`** |

## Running with GeoRefine Runtime / vLLM

```bash
huggingface-cli download Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Facet --local-dir ./Selenite-Qwen3.8-27B-Abliterated-Facet
```

Load directly with the GeoRefine `georefine_facet_bw16` vLLM plugin (`--quantization georefine_facet_bw16 --load-format georefine_facet_glcu`):

```bash
# Low-VRAM mode (~17.1 GB BW16-Huff / 22.23 GB Pack6 resident weights — fits 24 GB RTX 3090/4090 with KV-cache):
GEOREFINE_FACET_CPU_EMBED=1 \
GEOREFINE_FACET_LM_HEAD_QUANT=q4 \
GEOREFINE_FACET_SCALES_F16=1 \
vllm serve ./Selenite-Qwen3.8-27B-Abliterated-Facet \
  --quantization georefine_facet_bw16 --load-format georefine_facet_glcu --language-model-only
```

- `GEOREFINE_FACET_CPU_EMBED=1`: keeps `embed_tokens` in CPU RAM (`-2.54 GB` VRAM, bit-exact `max_diff = 0.0`).
- `GEOREFINE_FACET_LM_HEAD_QUANT=q8|q4`: chunked per-group-64 INT8 (`-1.23 GB`, `cos = 0.99998`) or INT4 (`-1.83 GB`, `cos = 0.9961`) `lm_head`.
- `GEOREFINE_FACET_SCALES_F16=1`: keeps native `.glcu` `float16` scales in VRAM (`-0.76 GB`, bit-exact `max_diff = 0.0`).

## Platform Support (NVIDIA 24 GB+, Apple Silicon, CPU, AMD HIP)

Selenite Facet runs across platforms via [`georefine-runtime`](https://github.com/Tsotchke-Corporation/GeoRefine) (not Mac-only):
- **NVIDIA CUDA (tested — 24 GB RTX 3090, A100, RTX PRO 6000 Blackwell):** Fits on a **single 24 GB GPU** with Low-VRAM flags (`~17.1 GB` BW16-Huff + `--language-model-only`, leaving `~7 GB` for KV-cache; `22.23 GB` with Pack6).
- **Apple Silicon Metal (tested):** Native C++/Metal `BW16-Pack6` + `GLC-KV`.
- **CPU (C17):** Portable zero-Python C17 decoder (`glc-uni-runtime`).
- **AMD ROCm / HIP:** HIP kernels included in `glc-uni-runtime` (not yet hardware-verified).

---

## The Selenite Lineup

Tsotchke Corporation publishes compressed checkpoints across three tiers (`Clear`, `Facet`, `Focal`) with zero engine lock-in:

| Model | Tier | Format | Disk / Resident Size | Target Hardware | Guarantee |
| :--- | :--- | :--- | ---: | :--- | :--- |
| **[Selenite-Qwen3.8-27B-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Clear)** | Clear | `BCTX v2` | `36.31 GB` (`1.53×`) | 48–96 GB GPU | Bit-exact BF16 (`0` bit flips) |
| **[Selenite-Qwen3.8-27B-Abliterated-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Clear)** | Clear (MPOA) | `BCTX v2` | `35.84 GB` (`1.53×`) | 48–96 GB GPU | Bit-exact BF16 (`7/100` refusals, `0.161` KL) |
| **[Selenite-Qwen3.8-27B-Facet](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Facet)** | Facet | `.glcu` (`BW16`) | `20.94 GB` (`~17.1 GB` Low-VRAM) | 1× 24 GB GPU | Certified lossless (`63/63` SAE `>= 0.975`) |
| **[Selenite-Qwen3.8-27B-Abliterated-Facet](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Facet)** | Facet (MPOA) | `.glcu` (`BW16`) | `20.22 GB` (`~17.1 GB` Low-VRAM) | 1× 24 GB GPU | Barnes-Wall Λ₁₆ (`0.9995` cos, `7/100` refusals) |
| **Selenite-Qwen3.8-27B-Focal** *(staged)* | Focal | `Focal-E8` | `7.74 GiB` (`2.43 bpw`) | 16–24 GB+ GPU | Sub-8 GiB VLM + bit-exact BF16 vision |
| **[Selenite-Qwen4-35B-A3B-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Clear)** | Clear | `BCTX v2` | `74.55 GB` (`1.52×`) | 1× 96 GB GPU | Bit-exact BF16 (`0` bit flips, `1,466/1,466` tensors) |
| **[Selenite-Qwen4-35B-A3B-Abliterated-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Abliterated-Clear)** | Clear (Heretic) | `BCTX v2` | `74.55 GB` (`1.52×`) | 1× 96 GB GPU | Bit-exact BF16 (`0/100` refusals, `0.1727` KL) |
| **[Selenite-Qwen4-35B-A3B-Facet](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Facet)** | Facet | `BW16-Pack6` + `.glcu` | `32.09 GiB` live GPU VRAM | 1× 48 GB GPU / 64 GB Mac | Certified lossless (`KL = 0.0163`, `0 GiB` PLE) |
| **[Selenite-Qwen4-35B-A3B-Abliterated-Facet](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Abliterated-Facet)** | Facet (Heretic) | `BW16-Pack6` + `.glcu` | `32.09 GiB` live GPU VRAM | 1× 48 GB GPU / 64 GB Mac | Certified lossless (`KL = 0.0176`, `0/20` refusals) |

**Collections:** [Selenite-Qwen3.8-27B](https://huggingface.co/collections/Tsotchke-Corporation/selenite-qwen38-27b-6b2183548286e6dede91dad6) · [Selenite-Qwen4-35B-A3B](https://huggingface.co/collections/Tsotchke-Corporation/selenite-qwen4-35b-a3b-6b21835578928de6f579d9d7) · [Selenite Clear](https://huggingface.co/collections/Tsotchke-Corporation/selenite-clear-bit-exact-lossless-6b218353034ac9b7321ed056) · [Selenite Facet](https://huggingface.co/collections/Tsotchke-Corporation/selenite-facet-certified-lossless-6b2183537564a803f36f1af0) · [GGUF Archive](https://huggingface.co/collections/Tsotchke-Corporation/format-gguf-lm-studio-ollama-llamacpp-6b21835286cb4d99dc1c4904)

---

## Feedback & Community

Have hardware results, serving throughput numbers, or questions running this checkpoint? Open a thread in **Discussions** on [`Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Facet`](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Facet/discussions) — community hardware reports directly inform our runtime support matrix.

- **Runtime & Source:** ⭐ [`Tsotchke-Corporation/GeoRefine`](https://github.com/Tsotchke-Corporation/GeoRefine) · [`georefine-runtime>=3.9.0` on PyPI](https://pypi.org/project/georefine-runtime/)
- **Organization:** [Tsotchke Corporation](https://tsotchke.org)
- **License:** Apache 2.0 (matching `Qwen/Qwen3.8-27B`)
