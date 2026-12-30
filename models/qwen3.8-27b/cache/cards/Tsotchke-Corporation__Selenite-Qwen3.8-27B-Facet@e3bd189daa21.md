---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
pipeline_tag: image-text-to-text
tags:
- transformers
- selenite
- georefine
- glc-uni
- multimodal
- lossless
- bw16
- qwen3_5
- text-generation
- conversational
- reasoning
- coding
- agentic
- qwen3
- qwen3.8
- qwen3.8-27b
- facet
- certified-lossless
- quantized
- vision
- vllm
- mtp
- cuda
- 24gb-vram
library_name: transformers
language:
- en
- zh
- multilingual
base_model_relation: quantized
model-index:
  - name: Selenite-Qwen3.8-27B-Facet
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
            value: 79.5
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
            value: 95.0
---

# Selenite Facet — Qwen3.8-27B Certified Lossless (`20.94 GB` / `~17.1 GB` Low-VRAM)

<p align="left">
  <img src="https://img.shields.io/badge/Size-20.94%20GB%20%282.61%C3%97%29-0ea5e9?style=flat-square" alt="Size: 20.94 GB (2.61×)" />
  <img src="https://img.shields.io/badge/Tier-Selenite%20Facet%20%28Certified%20Lossless%29-10b981?style=flat-square" alt="Tier: Selenite Facet (Certified Lossless)" />
  <img src="https://img.shields.io/badge/Runtime-georefine--runtime%20%3E%3D3.9.0-6366f1?style=flat-square" alt="Runtime: georefine-runtime >=3.9.0" />
  <img src="https://img.shields.io/badge/License-Apache%202.0-64748b?style=flat-square" alt="License: Apache 2.0" />
</p>

SAE-certified behaviorally lossless (**`63/63`** layers `>= 0.975`, min `0.9787`, **`2.6124×`** disk / up to **`3.21×`** Low-VRAM compression) multimodal [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) checkpoint in unified `.glcu` (`GLC-UNI1`, Barnes-Wall Λ₁₆ `BW16`) format by [Tsotchke Corporation](https://tsotchke.org). Fits on a **single 24 GB GPU** (`~17.1 GB` Low-VRAM BW16-Huff) with `100.00%` GSM8K and `95.00%` HumanEval live on an RTX 3090.

**[Can I run it?](#can-i-run-it) · [Quickstart](#quickstart) · [VRAM & Context Budget](#vram-savings-and-context-budget) · [Quality & Kernel Perf](#measured-quality-and-kernel-performance) · [Benchmarks](#live-gpu-benchmark-scorecard-vllm-georefine_facet_bw16-on-single-24-gb-rtx-3090)**

---

## Can I Run It?

| Requirement | Verified Configuration | Notes |
| :--- | :--- | :--- |
| **Tested GPUs** | **NVIDIA 24 GB RTX 3090**, A100, RTX PRO 6000 Blackwell · **Apple Silicon Metal** · **CPU (C17)** | AMD ROCm/HIP kernels included in `glc-uni-runtime` (not yet hardware-verified) |
| **Resident Weight VRAM** | **`~17.1 GB`** (Low-VRAM `BW16-Huff` + `--language-model-only`) · `20.944 GB` (full multimodal `.glcu`) | Leaves `~7 GB` for KV cache on a single 24 GB RTX 3090/4090 |
| **Recommended VRAM** | **24 GB+ GPU** (Low-VRAM / 32K context) · **32–48 GB GPU** (262K context) | Down from `54.713 GB` BF16 weights (`61.7%` to `68.8%` reduction) |
| **Supported Runtime** | Stock **`vLLM`** + `georefine-runtime>=3.9.0` (`--quantization georefine_facet_bw16 --load-format georefine_facet_glcu`) | Zero engine forks; native C17/CUDA/HIP/Metal decoder in [`GeoRefine`](https://github.com/Tsotchke-Corporation/GeoRefine) |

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
vllm serve Tsotchke-Corporation/Selenite-Qwen3.8-27B-Facet \
  --quantization georefine_facet_bw16 \
  --load-format georefine_facet_glcu \
  --language-model-only
```

*(On 32 GB+ GPUs or to keep vision active, omit `--language-model-only` and the Low-VRAM env vars.)*

### Smoke Test (`curl` — Expected Answer: `402`)

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Tsotchke-Corporation/Selenite-Qwen3.8-27B-Facet",
    "messages": [{"role": "user", "content": "Compute 17 * 23 + 11. Give the final number clearly."}],
    "temperature": 0.0,
    "max_tokens": 256
  }'
```

---

`Selenite-Qwen3.8-27B-Facet` is a compressed multimodal checkpoint derived from `Qwen/Qwen3.8-27B` (revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`) using the GeoRefine compression pipeline from Tsotchke Corporation. The weights are stored in the self-describing unified GLC container format (`.glcu`, header `GLC-UNI1`), reducing weight storage from `54,713,457,120 bytes` (`54.713 GB`) in BF16 to `20,943,842,243 bytes` (`20.944 GB`). That reduction saves `33.770 GB` of weight memory (`61.7%` less than BF16, a `2.6124x` reduction at `5.4726 bits per weight` average across all `1,184` tensors).

Because the open-source [`glc-uni-runtime`](https://github.com/Tsotchke-Corporation/GeoRefine/tree/release/v1.1.1/glc-uni-runtime) CUDA kernels decode block-width 16 (`BW16`) weights directly during matrix-vector multiplication without materializing dense BF16 matrices in GPU memory, resident weight VRAM remains at the `20.944 GB` compressed footprint. Roundtrip verification confirmed bit-exact reconstruction for `1,184 of 1,184` tensors in `640.24 seconds`, preserving full text, image, and video capability across `400` `BW16` language weight matrices (`L00` through `L63`), `451` uncompressed language norms, embeddings, and adapters, and `333` uncompressed `model.visual.*` vision-tower tensors.

## VRAM Savings and Context Budget

Weight figures below are measured from `trackb_glcu_pack_receipt.json`. Key-value (KV) cache figures are exact analytical budgets for the `Qwen3.8-27B` grouped-query attention (GQA) layout (`16` full-attention layers, `4` KV heads, head dimension `256`) comparing uncompressed BF16 (`64 KiB` per token) against the `glc_kv_cache` group-32 `K4/V4` codec (`3.56x` smaller, verified at `0.99175` cosine similarity against FP32 attention and `3.58e-7` maximum fused error). Activation scratch and CUDA context overhead are excluded from both columns.

| Configuration | BF16 Parent + BF16 KV | Selenite-Qwen3.8-27B-Facet + GLC K4/V4 KV | VRAM Saved | Reduction |
|---|---:|---:|---:|---:|
| Weights only | `54.713 GB` | `20.944 GB` | `33.770 GB` | `61.7%` (`2.6124x`) |
| Weights + `32K` context KV (`32,768` tokens) | `56.860 GB` | `21.548 GB` | `35.312 GB` | `62.1%` (`2.64x`) |
| Weights + `128K` context KV (`131,072` tokens) | `63.303 GB` | `23.360 GB` | `39.943 GB` | `63.1%` (`2.71x`) |
| Weights + `262K` context KV (`262,144` tokens) | `71.893 GB` | `25.776 GB` | `46.117 GB` | `64.1%` (`2.79x`) |

At `32K` context, the `21.548 GB` combined weight and KV footprint fits on a single `24 GB` GPU, whereas the BF16 parent requires an `80 GB` GPU or two `48 GB` GPUs. At `262K` context, the `25.776 GB` combined footprint fits on a single `32 GB` or `48 GB` GPU, saving `46.117 GB` relative to BF16.

## Measured Quality and Kernel Performance

All sparse autoencoder (SAE) rare-feature survival metrics are measured in FP32 (`tf32_enabled: false`) over `131,070` probe tokens (`probe_chunks_sha256: 22230d2e50a7b74b7ef75a320f751f6cceeb038d9e80a5323da7ff4d4ebbdc03`) and recorded in `trackb_lossless_5p5bpw_sae64_receipt.json`.

| Metric | Measured Value | Scope and Reference |
|---|---|---|
| SAE deciding layers passed | `63 of 63` (`0` failing layers) | Pre-registered threshold `>= 0.975` across `L1` through `L63` |
| Minimum deciding SAE survival | `0.9787` (`+0.0037` above gate) | Layer `L1`, `131,070` tokens, FP32 (`tf32_enabled: false`) |
| Median deciding SAE survival | `0.9881` | Layers `L1` through `L63`, `131,070` tokens, FP32 |
| Mean deciding SAE survival | `0.9889` | Layers `L1` through `L63`, `131,070` tokens, FP32 |
| Layer `L64` SAE survival | `0.9458` | Recorded as non-deciding telemetry |
| Roundtrip bit-exactness | `1,184 of 1,184` tensors (`640.24 s`) | `400` BW16 language, `451` uncompressed language, `333` vision tensors |
| CUDA `BW16` decode kernel | `0.1034 ms` (`1.37x` faster than cuBLAS BF16) | `bw16_gsr64` four-warp vectorized GEMV on NVIDIA A100 GPU |
| CUDA `GLC-KV` fused GQA kernel | `0.99175` cosine similarity, `3.58e-7` max error | `K4/V4` group-32 on `Qwen3.8-27B` GQA geometry (`3.56x` KV reduction) |

## Native Decode Runtime

The Apache-2.0 C17, CUDA, HIP, and Eshkol v1.4.0 decode runtime for `.glcu` archives and compressed KV caches is published in [`Tsotchke-Corporation/GeoRefine`](https://github.com/Tsotchke-Corporation/GeoRefine/tree/release/v1.1.1/glc-uni-runtime).

```bash
git clone https://github.com/Tsotchke-Corporation/GeoRefine.git
cmake -S GeoRefine/glc-uni-runtime -B build-glc-uni-cuda \
  -DGLC_UNI_BUILD_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="80;86;89;90;120"
cmake --build build-glc-uni-cuda -j
```

## Cryptographic Verification

Every file in this repository is recorded with its SHA-256 digest in `SHA256SUMS` and `trackb_glcu_pack_receipt.json`.

- Bundle SHA-256: `d0f82755b126a09cb42d15780c842bfd4ed8bd58a9ba90c165509a6edbaa8052`
- Container (`TrackB_Lossless_63of63_BW16_5p5bpw_multimodal.glcu`) SHA-256: `b9395c288199fc6c24624fe2c7238b2cc99f54f07fc6c1ba06ce9c3f818eeb85`
- Index (`glc_uni_index.json`) SHA-256: `4fab1c0e2eecb721e96323687989fedd2be40f77eabe25f0845b3cb0d2511272`

Run the following command to verify all repository files locally before loading the archive.

```bash
sha256sum -c SHA256SUMS
```

## Live GPU Benchmark Scorecard (vLLM `georefine_facet_bw16` on Single 24 GB RTX 3090)

| Benchmark | `Selenite-Qwen3.8-27B-Facet` (`.glcu` live vLLM) |
|---|---:|
| **ARC-Challenge** (`N=200`) | **`96.50%`** (`193/200`) |
| **MMLU** (`N=200` stratified) | **`79.50%`** (`159/200`) |
| **GSM8K** (`N=64`, greedy 1024-tok) | **`100.00%`** (`64/64`) |
| **HumanEval** (`N=40`, live execution) | **`95.00%`** (`38/40`) |

## Low-VRAM Serving (`~17.1 GB` BW16-Huff / `22.23 GB` Pack6 — Fits 24 GB GPUs)

With `georefine-runtime`'s Low-VRAM Facet loader flags (`vllm_facet_bw16_plugin.py`):

```bash
GEOREFINE_FACET_CPU_EMBED=1 \
GEOREFINE_FACET_LM_HEAD_QUANT=q4 \
GEOREFINE_FACET_SCALES_F16=1 \
vllm serve ./Selenite-Qwen3.8-27B-Facet \
  --quantization georefine_facet_bw16 --load-format georefine_facet_glcu --language-model-only
```

- `GEOREFINE_FACET_CPU_EMBED=1`: keeps `embed_tokens` in CPU RAM (`-2.54 GB` VRAM, bit-exact `max_diff = 0.0`).
- `GEOREFINE_FACET_LM_HEAD_QUANT=q8|q4`: chunked per-group-64 INT8 (`-1.23 GB`, `cos = 0.99998`) or INT4 (`-1.83 GB`, `cos = 0.9961`) `lm_head`.
- `GEOREFINE_FACET_SCALES_F16=1`: keeps native `.glcu` `float16` scales in VRAM (`-0.76 GB`, bit-exact `max_diff = 0.0`).
- Combined with `--language-model-only` (`-1.00 GB` vision offload) and `BW16-Huff`, resident 27B weights drop from `54.71 GB` BF16 to **`~17.1 GB` (`3.21x` VRAM compression)**, leaving ~7 GB free for KV-cache on a single 24 GB RTX 3090/4090.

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

Have hardware results, serving throughput numbers, or questions running this checkpoint? Open a thread in **Discussions** on [`Tsotchke-Corporation/Selenite-Qwen3.8-27B-Facet`](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Facet/discussions) — community hardware reports directly inform our runtime support matrix.

- **Runtime & Source:** ⭐ [`Tsotchke-Corporation/GeoRefine`](https://github.com/Tsotchke-Corporation/GeoRefine) · [`georefine-runtime>=3.9.0` on PyPI](https://pypi.org/project/georefine-runtime/)
- **Organization:** [Tsotchke Corporation](https://tsotchke.org)
- **License:** Apache 2.0 (inherited from `Qwen/Qwen3.8-27B`)
