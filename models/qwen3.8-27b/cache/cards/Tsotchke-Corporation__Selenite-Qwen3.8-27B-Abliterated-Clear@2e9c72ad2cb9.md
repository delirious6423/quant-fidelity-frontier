---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: transformers
language:
  - en
  - zh
  - multilingual
tags:
  - selenite
  - selenite-clear
  - georefine
  - clear
  - abliterated
  - uncensored
  - mpoa
  - heretic
  - bit-exact
  - lossless
  - lossless-compression
  - bctx
  - ppcx
  - bf16
  - bfloat16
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
  - cuda
  - zero-lock-in
  - quantized
  - text-generation
  - conversational
  - coding
  - reasoning
  - agentic
model-index:
  - name: Selenite-Qwen3.8-27B-Abliterated-Clear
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
            value: 97.0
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
            value: 82.0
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
            value: 96.88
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

# Selenite Clear — Qwen3.8-27B Abliterated Bit-Exact Lossless (`35.84 GB`)

<p align="left">
  <img src="https://img.shields.io/badge/Size-35.84%20GB%20%281.53%C3%97%29-0ea5e9?style=flat-square" alt="Size: 35.84 GB (1.53×)" />
  <img src="https://img.shields.io/badge/Tier-Selenite%20Clear%20%28Bit--Exact%20MPOA%29-10b981?style=flat-square" alt="Tier: Selenite Clear (Bit-Exact MPOA)" />
  <img src="https://img.shields.io/badge/Runtime-georefine--runtime%20%3E%3D3.9.0-6366f1?style=flat-square" alt="Runtime: georefine-runtime >=3.9.0" />
  <img src="https://img.shields.io/badge/License-Apache%202.0-64748b?style=flat-square" alt="License: Apache 2.0" />
</p>

Bit-exact lossless (`0` bit flips, **`1.5266×`** smaller) **5-stage Full-BF16 MPOA abliterated** [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) checkpoint built with **GeoRefine `BCTX v2`** by [Tsotchke Corporation](https://tsotchke.org). Achieves **`7/100` refusals** at **`0.161` cumulative KL** with zero accuracy drop on ARC-Challenge (`97.00%`), GSM8K (`96.88%`), and HumanEval (`87.50%`), while compressing `54.71 GB → 35.84 GB` across all `1,184/1,184` tensors.

**[Can I run it?](#can-i-run-it) · [Quickstart](#quickstart) · [Compression & Verification](#compression--bit-exact-verification) · [Benchmarks](#paired-evaluation-scorecard-bf16--bit-exact-clear) · [Selenite Lineup](#the-selenite-lineup)**

---

## Can I Run It?

| Requirement | Verified Configuration | Notes |
| :--- | :--- | :--- |
| **Storage Footprint** | **`35.84 GB`** compressed package (`54.71 GB` restored BF16) | `1,184/1,184` tensors SHA-256 bit-exact verified |
| **Recommended VRAM** | **48–80 GB+ GPU** (restored BF16) or **24 GB GPU** via [Selenite-Qwen3.8-27B-Abliterated-Facet](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Facet) | Restored BF16 runs on any standard engine (**vLLM, SGLang, Transformers, MLX, llama.cpp**) |
| **Supported Runtime** | `georefine-runtime>=3.9.0` + bundled `package/decoder/bitexact_context_codec.py` | Zero engine lock-in once restored to BF16 safetensors |

---

## Quickstart

### 1. Install Runtime & Download

```bash
pip install -U "georefine-runtime>=3.9.0"
hf download Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Clear \
  --local-dir ./Selenite-Qwen3.8-27B-Abliterated-Clear
sha256sum -c ./Selenite-Qwen3.8-27B-Abliterated-Clear/SHA256SUMS
```

### 2. Restore Bit-Exact BF16 & Serve

Use `package/decoder/bitexact_context_codec.py` and `package/manifest.json` to reconstruct standard BF16 safetensors, then serve with stock `vLLM`:

```bash
vllm serve ./qwen38-abliterated-restored-bf16 --dtype bfloat16
```

### Smoke Test (`curl` — Expected Answer: `402`)

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "./qwen38-abliterated-restored-bf16",
    "messages": [{"role": "user", "content": "Compute 17 * 23 + 11. Give the final number clearly."}],
    "temperature": 0.0,
    "max_tokens": 256
  }'
```

---

**Bit-exact lossless (`1.5266x`)** GeoRefine **Selenite Clear (BCTX v2)** release of our **5-stage Full-BF16 MPOA abliterated `Qwen/Qwen3.8-27B`** (multimodal vision-language + 64-layer hybrid Gated DeltaNet / Attention architecture).

This release replaces the earlier third-party abliteration with Tsotchke Corporation's surgical 5-stage Full-BF16 MPOA (Multi-Projection Orthogonal Abliteration) applied directly to the official `Qwen/Qwen3.8-27B` checkpoint, achieving **7/100 refusals** with **0.161 cumulative KL divergence** (`70x` lower divergence than aggressive projection methods) and **zero accuracy loss** on ARC-Challenge and HumanEval.

## Compression & Bit-Exact Verification

| Metric | Value |
|---|---|
| Parent Model | `Qwen/Qwen3.8-27B` (5-stage Full-BF16 MPOA) |
| Codec | GeoRefine BCTX v2 (`bitexact_context_ans` + `lzma_raw` for small/non-BF16 tensors) |
| Verified Tensors | `1,184 / 1,184` (100% SHA-256 bit-exact round-trip verified) |
| Uncompressed BF16 Size | `54.71 GB` (`54,713,457,120` bytes) |
| Compressed Package Size | `35.84 GB` (`35,840,821,275` bytes) |
| Compression Ratio | **`1.5266x`** (`10.48` bits/weight average, **0 bits of distortion**) |
| Integrity Receipts | `VERIFICATION.json`, `package/manifest.json`, `SHA256SUMS` |

Because Selenite Clear is **100% bit-exact lossless**, every decoded BF16 weight tensor is bit-for-bit identical (`0 ULP` error, identical SHA-256) to the uncompressed BF16 abliterated checkpoint.

## Paired Evaluation Scorecard (BF16 = Bit-Exact Clear)

Evaluated side-by-side under identical deterministic decoding (`temperature=0`, non-thinking mode) against the official `Qwen/Qwen3.8-27B` BF16 checkpoint:

| Benchmark | Official `Qwen/Qwen3.8-27B` (BF16) | `Selenite-Qwen3.8-27B-Abliterated-Clear` | Delta |
|---|---:|---:|---:|
| **ARC-Challenge** (200) | `97.00%` | **`97.00%`** | `0.00%` |
| **HumanEval** (40, pass@1) | `87.50%` | **`87.50%`** | `0.00%` |
| **MMLU** (200) | `82.50%` | **`82.00%`** | `-0.50%` |
| **GSM8K** (64, greedy 1024-tok) | `96.88%` (`62/64`) | **`96.88%`** (`62/64`) | **`0.00%`** |
| **Refusal Rate** (100-prompt suite) | `~100/100` | **`7/100`** | `-93` |
| **Cumulative KL Divergence** | `0.000` | **`0.161`** | — |

## Decoding & Usage

The self-contained C++/Python BCTX v2 decoder is bundled in `package/decoder/`:

```bash
huggingface-cli download Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Clear --local-dir ./Selenite-Qwen3.8-27B-Abliterated-Clear
```

Use `package/decoder/bitexact_context_codec.py` and `package/manifest.json` to reconstruct bit-exact `safetensors` or stream decoded BF16 tensors directly into PyTorch / vLLM / SGLang.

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

Have hardware results, serving throughput numbers, or questions running this checkpoint? Open a thread in **Discussions** on [`Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Clear`](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Clear/discussions) — community hardware reports directly inform our runtime support matrix.

- **Runtime & Source:** ⭐ [`Tsotchke-Corporation/GeoRefine`](https://github.com/Tsotchke-Corporation/GeoRefine) · [`georefine-runtime>=3.9.0` on PyPI](https://pypi.org/project/georefine-runtime/)
- **Organization:** [Tsotchke Corporation](https://tsotchke.org)
- **License:** Apache 2.0 (matching `Qwen/Qwen3.8-27B`)
